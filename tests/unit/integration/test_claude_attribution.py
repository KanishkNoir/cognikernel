"""Claude hook capture boundaries with disposable, synthetic host histories."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cognikernel.config import Config
from cognikernel.integration import capture_scope, hooks
from cognikernel.integration.session import init_project
from cognikernel.storage.connection import get_connection, get_db_path, resolve_project_id
from cognikernel.storage.evidence import load_full_transcript


@pytest.fixture
def child(tmp_path, monkeypatch):
    project = tmp_path / "granted"
    (project / ".cognikernel").mkdir(parents=True)
    (project / ".cognikernel/config.toml").write_text("capture_subagents = true\n", encoding="utf-8")
    home = tmp_path / "claude"
    parent = home / "projects" / "bucket" / "lead.jsonl"
    path = parent.parent / "lead" / "subagents" / "agent-worker.jsonl"
    path.parent.mkdir(parents=True)
    row = {"type": "assistant", "sessionId": "lead", "cwd": str(project),
           "message": {"content": "synthetic-private-text"}}
    parent.write_text(json.dumps(row), encoding="utf-8")
    path.write_text(json.dumps(dict(row, agentId="worker", isSidechain=True)), encoding="utf-8")
    payload = dict(cwd=str(project), session_id="lead", agent_id="worker",
                   agent_transcript_path=str(path), transcript_path=str(parent))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home))
    monkeypatch.setenv("COGNIKERNEL_PROJECT_PATH", str(project))
    monkeypatch.setattr(hooks, "_read_payload", lambda: payload)
    return payload


def _db(child):
    cfg = Config.load(project_path=child["cwd"])
    return get_db_path(cfg, resolve_project_id(child["cwd"], cfg), create_parent=False)


def test_documented_child_and_parent_stay_separate_on_retry(child):
    hooks.subagent_stop_main()
    hooks.subagent_stop_main()
    parent_payload = {k: child[k] for k in ("cwd", "session_id", "transcript_path")}
    result = subprocess.run(
        [sys.executable, "-m", "cognikernel", "hook-stop"],
        input=json.dumps(parent_payload), text=True, capture_output=True, timeout=40,
    )
    assert result.returncode == 0 and not result.stdout
    assert "synthetic-private-text" not in result.stderr
    with get_connection(_db(child)) as conn:
        evidence = conn.execute("SELECT * FROM raw_evidence WHERE source_type='jsonl_transcript'").fetchall()
        assert sorted(row["session_id"] for row in evidence) == ["lead", "worker"]
        for row in evidence:
            worker = row["session_id"] == "worker"
            source = child["agent_transcript_path" if worker else "transcript_path"]
            assert Path(row["source_path"]) == Path(source)
            assert load_full_transcript(conn, row["id"]) == Path(source).read_bytes()
            assert json.loads(row["metadata"]).get("swarm_parent") == ("lead" if worker else None)


def test_reject_ambiguous_actor_or_project_before_storage(child, tmp_path, caplog):
    db = _db(child)
    renamed = tmp_path / "renamed.jsonl"
    Path(child["transcript_path"]).rename(renamed)
    child["transcript_path"] = str(renamed)
    other = tmp_path / "sibling"
    other.mkdir()
    outside = other / "worker.jsonl"
    outside.write_text(renamed.read_text(), encoding="utf-8")
    original = dict(child)
    for changes in (
        {"agent_transcript_path": None}, {"agent_id": ""}, {"agent_id": "lead"},
        {"session_id": None}, {"session_id": "../private"}, {"agent_id": "mismatch"},
        {"cwd": ""}, {"cwd": str(other)}, {"agent_transcript_path": str(outside)},
        {"transcript_path": child["agent_transcript_path"]}, {"hook_event_name": "Stop"},
    ):
        child.update(original, **changes)
        caplog.clear()
        hooks.subagent_stop_main()
        assert "capture.rejected" in caplog.text, changes
        assert "synthetic-private-text" not in caplog.text and str(tmp_path) not in caplog.text
    child.pop("agent_transcript_path")
    hooks.subagent_stop_main()
    assert not db.exists()


def test_reject_parent_hard_link_disguised_as_child(child, caplog):
    link = Path(child["cwd"]) / "worker.jsonl"
    try:
        os.link(child["transcript_path"], link)
    except PermissionError:
        pytest.skip("Temporary directory denies hard links")
    child["agent_transcript_path"] = str(link)
    hooks.subagent_stop_main()
    assert "capture.rejected" in caplog.text
    assert not _db(child).exists()


def test_check_all_records_before_queuing(child, tmp_path, monkeypatch, caplog):
    path = Path(child["agent_transcript_path"])
    first = path.read_text()
    for invalid in ({"agentId": "another"}, {"sessionId": "another"}, {"isSidechain": False},
                    {"cwd": str(tmp_path)}, {"cwd": None}, ["synthetic-private-text"]):
        path.write_text(first + "\n" + json.dumps(invalid), encoding="utf-8")
        caplog.clear()
        hooks.subagent_stop_main()
        assert "capture.rejected" in caplog.text and "synthetic-private-text" not in caplog.text
    monkeypatch.setattr(capture_scope, "MAX_TRANSCRIPT_BYTES", 12)
    path.write_text(first, encoding="utf-8")
    hooks.subagent_stop_main()
    assert not _db(child).exists()


def test_disabled_child_capture_never_reads_transcript(child, monkeypatch):
    (Path(child["cwd"]) / ".cognikernel/config.toml").write_text("capture_subagents = false\n")
    monkeypatch.setattr(hooks, "_claude_transcript", lambda *args: pytest.fail("read despite opt-out"))
    hooks.subagent_stop_main()
    assert not _db(child).exists()


def test_stop_never_searches_other_profiles_or_accepts_worker_payload(child, monkeypatch, tmp_path):
    monkeypatch.setattr(hooks.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected subprocess"))
    hooks.stop_main()
    child.pop("agent_id")
    child.pop("agent_transcript_path")
    path = Path(child.pop("transcript_path"))
    hooks.stop_main()  # Matching filename exists under the profile, but there is no explicit grant.
    foreign = path.parent.parent / "other-bucket" / path.name
    foreign.parent.mkdir()
    foreign.write_text(json.dumps(dict(json.loads(path.read_text()), cwd=str(tmp_path))), encoding="utf-8")
    child["transcript_path"] = str(foreign)
    hooks.stop_main()
    assert not _db(child).exists()


def test_session_start_rejects_foreign_checkout_before_sync(child, monkeypatch, tmp_path, caplog):
    child.update(source="startup", cwd=str(tmp_path))
    monkeypatch.setattr("cognikernel.integration.codex_sync.sync_codex_rollouts",
                        lambda *args: pytest.fail("unexpected sync"))
    monkeypatch.setattr("cognikernel.integration.session_start.handle_session_start",
                        lambda *a, **kw: pytest.fail("unexpected render"))
    hooks.session_start_main()
    assert "invalid_project" in caplog.text


def test_bound_worker_from_subdirectory_uses_root_grant_and_store(child, caplog):
    root = Path(child["cwd"])
    (root / ".git").mkdir()
    subdirectory = root / "src"
    subdirectory.mkdir()
    init_project(root)
    db = _db(child)
    child["cwd"] = str(subdirectory)
    transcript = Path(child["agent_transcript_path"])
    row = json.loads(transcript.read_text(encoding="utf-8"))
    row["cwd"] = str(subdirectory)
    transcript.write_text(json.dumps(row), encoding="utf-8")

    hooks.subagent_stop_main()
    (subdirectory / ".cognikernel").mkdir()
    (subdirectory / ".cognikernel" / "config.toml").write_text("capture_subagents = true\n", encoding="utf-8")
    hooks.subagent_stop_main()

    with get_connection(db) as conn:
        row, = conn.execute("SELECT session_id, metadata FROM raw_evidence").fetchall()
        assert row["session_id"] == "worker"
        assert Path(json.loads(row["metadata"])["swarm_cwd"]) == subdirectory
    assert "invalid_project" in caplog.text
