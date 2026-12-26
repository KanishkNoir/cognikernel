"""codex_sync ingest — cwd matching, fail-open, idempotency (Sprint L / L2)."""
from __future__ import annotations

import json
import os
from dataclasses import replace
from io import StringIO
from pathlib import Path

import pytest

from cognikernel.config import Config
from cognikernel.integration.codex_sync import codex_sessions_root, sync_codex_rollouts
from cognikernel.storage.connection import get_connection, get_db_path, hash_project_path


def _rollout(cwd: str, sid: str, user: str, assistant: str) -> str:
    lines = [
        {"type": "session_meta", "payload": {"id": sid, "cwd": cwd}},
        {"type": "response_item", "payload": {"type": "message", "role": "user",
                                              "content": [{"type": "input_text", "text": user}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant",
                                              "content": [{"type": "output_text", "text": assistant}]}},
    ]
    return "\n".join(json.dumps(o) for o in lines)


def _write_rollout(sessions_root: Path, name: str, body: str) -> None:
    d = sessions_root / "2026" / "06" / "21"
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(body, encoding="utf-8")


@pytest.fixture
def codex_env(tmp_path, monkeypatch):
    monkeypatch.setenv("COGNIKERNEL_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("COGNIKERNEL_DISABLE_AUTO_WARM", "1")
    codex_home = tmp_path / "codex"
    (codex_home / "sessions").mkdir(parents=True)
    project = tmp_path / "proj"
    project.mkdir()
    cfg = Config.load(project_path=str(project))
    cfg = replace(cfg, codex_home=codex_home, codex_sync_enabled=True)
    return project, codex_home / "sessions", cfg


class TestCodexSync:
    def test_root_resolution_prefers_config(self, codex_env):
        _, sessions, cfg = codex_env
        assert codex_sessions_root(cfg) == sessions

    def test_header_probe_stops_at_session_metadata_and_keeps_its_bounds(self):
        from cognikernel.integration.codex_sync import _HEADER_PREFIX_CHARS, _read_session_meta

        prefix = 'null\n{"type":"session_meta","payload":{"cwd":"/workspace"}}\n'
        body = "unneeded rollout body\n" * 10000
        stream = StringIO(prefix + body)
        assert _read_session_meta(stream) == {"cwd": "/workspace"}
        assert stream.tell() == len(prefix)

        for padding, consumed in [
            ("null\n" * 5, 25),
            ("x" * (_HEADER_PREFIX_CHARS + 1) + "\n", _HEADER_PREFIX_CHARS),
        ]:
            stream = StringIO(padding + prefix)
            assert _read_session_meta(stream) is None
            assert stream.tell() == consumed

    def test_matching_cwd_is_captured(self, codex_env):
        project, sessions, cfg = codex_env
        _write_rollout(sessions, "rollout-a.jsonl",
                       _rollout(str(project), "sid-a", "Use Redis for caching.", "Agreed, Redis it is."))
        stats = sync_codex_rollouts(str(project), cfg)
        assert stats["matched"] == 1 and stats["captured"] == 1

        # evidence landed with the codex source_type
        db = get_db_path(cfg, hash_project_path(str(project)))
        with get_connection(db) as conn:
            n = conn.execute(
                "SELECT COUNT(*) FROM raw_evidence WHERE source_type='codex_rollout'"
            ).fetchone()[0]
        assert n == 1

    def test_foreign_cwd_is_ignored(self, codex_env):
        project, sessions, cfg = codex_env
        _write_rollout(sessions, "rollout-x.jsonl",
                       _rollout("/some/other/project", "sid-x", "unrelated", "noted"))
        stats = sync_codex_rollouts(str(project), cfg)
        assert stats["scanned"] == 1 and stats["matched"] == 0 and stats["captured"] == 0

    def test_repo_rollouts_include_owned_subdirs_and_exclude_independent_projects(self, codex_env):
        from cognikernel.integration.session import init_project

        root, sessions, cfg = codex_env
        (root / ".git").mkdir()
        owned = root / "app" / "src"
        owned.mkdir(parents=True)
        independent = root / "tools" / "independent"
        (independent / "src").mkdir(parents=True)
        independent_id = init_project(independent, cfg)
        root_id = init_project(root, cfg)
        nested = root / "vendor" / "nested"
        (nested / "src").mkdir(parents=True)
        (nested / ".git").write_text("gitdir: elsewhere", encoding="utf-8")

        for name, cwd in [
            ("root", root), ("owned", owned), ("independent", independent / "src"),
            ("nested", nested / "src"),
        ]:
            _write_rollout(sessions, f"rollout-{name}.jsonl", _rollout(str(cwd), name, "Use Redis.", "OK"))

        assert sync_codex_rollouts(root, cfg)["captured"] == 2
        assert sync_codex_rollouts(independent, cfg)["captured"] == 1
        assert root_id != independent_id
        with get_connection(get_db_path(cfg, root_id)) as conn:
            assert {row[0] for row in conn.execute("SELECT session_id FROM raw_evidence")} == {"root", "owned"}
        with get_connection(get_db_path(cfg, independent_id)) as conn:
            assert {row[0] for row in conn.execute("SELECT session_id FROM raw_evidence")} == {"independent"}

    def test_new_nested_git_boundary_is_seen_on_the_next_scan(self, codex_env):
        from cognikernel.integration.session import init_project

        root, sessions, cfg = codex_env
        child = root / "child"
        cwd = child / "src"
        cwd.mkdir(parents=True)
        (root / ".git").mkdir()
        init_project(root, cfg)
        _write_rollout(sessions, "rollout-before.jsonl", _rollout(str(cwd), "before", "Use Redis.", "OK"))
        assert sync_codex_rollouts(root, cfg)["matched"] == 1

        (child / ".git").mkdir()
        _write_rollout(sessions, "rollout-after.jsonl", _rollout(str(cwd), "after", "Use SQLite.", "OK"))
        assert sync_codex_rollouts(root, cfg)["matched"] == 0

    def test_matching_project_identity_is_captured_across_checkout_paths(self, codex_env):
        project, sessions, cfg = codex_env
        cfg = replace(cfg, project_identity="shared-project")
        other_checkout = project.parent / "other-checkout"
        (other_checkout / ".cognikernel").mkdir(parents=True)
        (other_checkout / ".git").mkdir()
        (other_checkout / "src").mkdir()
        (other_checkout / ".cognikernel" / "config.toml").write_text(
            'project_identity = "shared-project"\ncodex_sync_enabled = true\n',
            encoding="utf-8",
        )

        _write_rollout(sessions, "rollout-shared.jsonl",
                       _rollout(str(other_checkout / "src"), "sid-shared", "Use SQLite.", "ok"))
        stats = sync_codex_rollouts(str(project), cfg)
        assert stats["matched"] == 1 and stats["captured"] == 1

    @pytest.mark.skipif(os.name != "nt", reason="uses a local Windows checkout with a WSL path spelling")
    def test_wsl_alias_initializes_the_native_store_and_matches_its_subdirs(self, codex_env):
        from cognikernel.integration.session import init_project
        from cognikernel.storage.connection import resolve_project

        project, sessions, cfg = codex_env
        (project / ".git").mkdir()
        (project / "src").mkdir()
        alias = f"/mnt/{project.drive[0].lower()}/{project.as_posix()[3:]}"
        project_id = init_project(alias, cfg)
        assert project_id == hash_project_path(project)
        assert resolve_project(alias + "/src", cfg) == resolve_project(project, cfg)

        _write_rollout(sessions, "rollout-wsl.jsonl", _rollout(alias + "/src", "wsl", "Use Redis.", "OK"))
        assert sync_codex_rollouts(project, cfg)["captured"] == 1
        with get_connection(get_db_path(cfg, project_id)) as conn:
            assert conn.execute("SELECT session_id FROM raw_evidence").fetchone()[0] == "wsl"

    def test_missing_sessions_dir_is_failopen(self, codex_env, tmp_path):
        project, _, cfg = codex_env
        cfg = replace(cfg, codex_home=tmp_path / "nonexistent")
        stats = sync_codex_rollouts(str(project), cfg)
        assert stats == {"scanned": 0, "matched": 0, "captured": 0, "jobs": 0, "enabled": True}

    def test_disabled_is_noop(self, codex_env):
        project, sessions, cfg = codex_env
        cfg = replace(cfg, codex_sync_enabled=False)
        _write_rollout(sessions, "rollout-a.jsonl",
                       _rollout(str(project), "sid-a", "Use Redis.", "ok"))
        stats = sync_codex_rollouts(str(project), cfg)
        assert stats["enabled"] is False and stats["captured"] == 0

    def test_resync_is_idempotent(self, codex_env):
        from cognikernel.integration.session import process_jobs

        project, sessions, cfg = codex_env
        _write_rollout(sessions, "rollout-a.jsonl",
                       _rollout(str(project), "sid-a", "Use Redis for caching.", "Agreed."))
        first = sync_codex_rollouts(str(project), cfg)
        process_jobs(str(project), config=cfg)   # worker extracts + advances the cursor
        second = sync_codex_rollouts(str(project), cfg)
        assert first["captured"] == 1
        # cursor advanced past the rollout -> the unchanged file yields no new content
        assert second["captured"] == 0
        # durable dedup: exactly one evidence row regardless of sync count
        db = get_db_path(cfg, hash_project_path(str(project)))
        with get_connection(db) as conn:
            n = conn.execute(
                "SELECT COUNT(*) FROM raw_evidence WHERE source_type='codex_rollout'"
            ).fetchone()[0]
        assert n == 1

    def test_malformed_rollout_does_not_raise(self, codex_env):
        project, sessions, cfg = codex_env
        _write_rollout(sessions, "rollout-bad.jsonl", "not json at all\n{partial")
        stats = sync_codex_rollouts(str(project), cfg)  # must not raise
        assert stats["captured"] == 0


def _header(project, **meta):
    return json.dumps({"type": "session_meta", "payload": {"cwd": str(project), **meta}}) + "\n"


def _spawn(parent):
    return {"subagent": {"thread_spawn": {"parent_thread_id": parent}}}


def test_ambiguous_or_internal_threads_never_gain_main_session_authority(codex_env, caplog):
    project, sessions, cfg = codex_env
    cfg = replace(cfg, capture_subagents=True)
    ambiguous = [
        {}, {"id": " "}, {"id": "worker", "thread_source": "guardian_review"},
        {"id": "worker", "source": {"subagent": {"other": "review"}}},
        {"id": "worker", "thread_source": "subagent", "session_id": "unverified"},
        {"id": "worker", "agent_path": "/root/worker"},
        {"source": _spawn("parent")}, {"id": "worker", "source": _spawn(None)},
        {"id": "worker", "source": _spawn("worker")},
        {"id": "worker", "source": _spawn("parent"), "parent_thread_id": "different"},
        {"id": "worker", "source": _spawn("parent"), "git": {"commit_hash": []}},
    ]
    for i, meta in enumerate(ambiguous):
        _write_rollout(sessions, f"rollout-secret-path-{i}.jsonl",
                       _header(project, **meta) + '{"type":"response_item","payload":"secret-content"}')
    assert sync_codex_rollouts(project, cfg)["captured"] == 0
    assert not (cfg.projects_dir / f"{hash_project_path(project)}.db").exists()
    assert "capture.rejected" in caplog.text
    assert "secret-path" not in caplog.text and "secret-content" not in caplog.text


def test_worker_opt_in_is_checked_on_both_named_checkouts(codex_env):
    project, sessions, cfg = codex_env
    cfg = replace(cfg, project_identity="shared", capture_subagents=True)
    other = project.parent / "other"
    (other / ".cognikernel").mkdir(parents=True)
    settings = other / ".cognikernel" / "config.toml"
    _write_rollout(sessions, "rollout-child.jsonl", _header(
        other, id="worker", source=_spawn("parent"), git={"commit_hash": "abc"},
    ))
    for scan, workers in [("false", "true"), ("true", "false"), ("true", "true")]:
        settings.write_text(
            f'project_identity = "shared"\ncodex_sync_enabled = {scan}\ncapture_subagents = {workers}\n',
            encoding="utf-8",
        )
        if scan == workers == "true":
            assert sync_codex_rollouts(project, replace(cfg, capture_subagents=False))["jobs"] == 0
            break
        assert sync_codex_rollouts(project, cfg)["jobs"] == 0
    assert sync_codex_rollouts(project, cfg)["jobs"] == 1
    db, = cfg.projects_dir.glob("*.db")
    with get_connection(db) as conn:
        worker, metadata = conn.execute("SELECT session_id, metadata FROM raw_evidence").fetchone()
    assert worker == "worker"
    assert json.loads(metadata)["swarm_parent"] == "parent"
    assert json.loads(metadata)["swarm_cwd"] == str(other.resolve())
    assert json.loads(metadata)["head_sha"] == "abc"


def test_scan_rejects_mixed_or_oversize_transcripts_and_continues(codex_env, monkeypatch):
    project, sessions, cfg = codex_env
    monkeypatch.setattr("cognikernel.integration.codex_sync.MAX_TRANSCRIPT_BYTES", 4096)
    header = _header(project, id="own")
    _write_rollout(sessions, "rollout-repeat.jsonl", header + header)
    _write_rollout(sessions, "rollout-joined.jsonl", header + _header(project.parent, id="foreign"))
    _write_rollout(sessions, "rollout-mixed.jsonl", header + json.dumps({
        "type": "turn_context", "payload": {"cwd": str(project.parent)},
    }))
    _write_rollout(sessions, "rollout-huge.jsonl", header + "x" * 4096)
    _write_rollout(sessions, "rollout-valid.jsonl", _header(project, id="valid"))
    assert sync_codex_rollouts(project, cfg)["captured"] == 1
    with get_connection(get_db_path(cfg, hash_project_path(project))) as conn:
        assert [r[0] for r in conn.execute("SELECT session_id FROM raw_evidence")] == ["valid"]
