"""Capture real CogniKernel output for the README product walkthrough."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from argparse import Namespace
from pathlib import Path

from swarm_capture import FRESH_TEST, REPO, UPGRADE_TEST, claim_for, copy_checkout, pytest_environment

from cognikernel.config import Config
from cognikernel.integration.as_of import explain_as_of, render_as_of
from cognikernel.integration.cli import _cmd_why
from cognikernel.integration.query import surface_prohibitions_for_edit
from cognikernel.integration.session import init_project, process_jobs, render_state, session_capture
from cognikernel.integration.session_start import handle_session_start
from cognikernel.storage.connection import get_db_path, get_readonly_connection


def record(kind: str, **payload) -> dict:
    return {"type": "response_item", "payload": {"type": kind, **payload}}


def utterance(text: str, role: str = "user") -> dict:
    return record("message", role=role, content=text)


def capture(project: Path, config: Config, actor: str, *rows: dict, **scope) -> None:
    raw = "".join(json.dumps(row) + "\n" for row in rows)
    result = session_capture(
        project, actor, raw, config, evidence_source_type="codex_rollout", **scope,
    )
    assert result["job_id"] is not None, result


def process(project: Path, config: Config, count: int = 1) -> None:
    result = process_jobs(project, config=config)
    assert result["processed"] == count and result["failed"] == 0, result


def why(project: Path, subject: str) -> dict:
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        _cmd_why(Namespace(project_path=str(project), subject=subject, limit=5, as_json=True))
    return json.loads(text.getvalue())


def memory(root: Path, config: Config) -> dict:
    project = root / "migration-pr"
    project.mkdir()
    shutil.copyfile(REPO / "src/cognikernel/storage/migrations.py", project / "migrations.py")
    pid = init_project(project, config)
    capture(project, config, "first-session", utterance(
        "We decided to use an empty database for the migration test. "
        "Never discard existing evidence during a database upgrade. "
        "We abandoned rebuilding the database because it erased the data we need to check."
    ))
    process(project, config)
    session_start = handle_session_start(str(project), config, session_id="next-session")
    assert all(term in session_start for term in ("empty database", "discard existing evidence", "run_migrations", "rebuilding")), session_start
    edit = "return create_empty_store()  # discard existing evidence during a database upgrade"
    advisory = surface_prohibitions_for_edit(str(project), edit, config=config)
    assert "Never discard existing evidence" in advisory, advisory

    historical_at = time.time_ns() // 1_000_000
    capture(project, config, "correction", utterance(
        "We decided to use a populated database for the migration test instead of an empty database."
    ))
    pending = render_state(project, config)
    assert pending.startswith("[CogniKernel handoff incomplete]") and "empty database" in pending
    assert "We decided to use a populated database" not in pending
    process(project, config)
    ready = render_state(project, config)
    assert "We decided to use a populated database" in ready and "[CogniKernel handoff incomplete]" not in ready
    with get_readonly_connection(get_db_path(config, pid)) as conn:
        history = render_as_of(explain_as_of(conn, pid, historical_at, "before the correction"))
    assert "empty database" in history and "We decided to use a populated database" not in history
    audit = why(project, "migration test")
    assert audit["handoff"]["status"] == "ready"
    assert any("We decided to use a populated database" in row["description"] for row in audit["claims"])
    return {
        "session_start": session_start, "proposed_edit": edit, "edit_advisory": advisory,
        "pending": pending, "ready": ready, "as_of": history, "why": audit,
    }


def conflict(root: Path, config: Config) -> dict:
    project = root / "worker-review"
    project.mkdir()
    init_project(project, config)
    for value in ("an empty database", "a populated database"):
        capture(project, config, value.lower().replace(" ", "-"), utterance(
            f"We decided to use {value} for the migration test.", role="assistant",
        ), swarm_parent="review")
    process(project, config, count=2)
    state = render_state(project, config)
    audit = why(project, "migration test")
    assert "Conflicting worker proposals withheld" in state
    assert len(audit["claims"]) == 2 and {row["worker_delivery"]["status"] for row in audit["claims"]} == {"conflict"}
    return {"state": state, "why": audit}


def revision(root: Path, config: Config) -> dict:
    project = root / "revision-check"
    project.mkdir()
    env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-c", "user.name=Demo", "-c", "user.email=demo@example.invalid", *args],
            cwd=project, env=env, capture_output=True, encoding="utf-8", check=True, timeout=15,
        ).stdout.strip()

    def observed_test(target: str, expected: int) -> tuple[dict, dict]:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", target],
            cwd=project, env=pytest_environment(project), capture_output=True, encoding="utf-8", timeout=45,
        )
        assert result.returncode == expected, result.stdout + result.stderr
        return (
            record("function_call", name="exec_command", call_id=target,
                   arguments=json.dumps({"cmd": f"python -m pytest -q {target}"})),
            record("function_call_output", call_id=target,
                   output=json.dumps({"output": result.stdout + result.stderr, "exit_code": result.returncode})),
        )

    git("init", "-b", "base")
    copy_checkout(project)
    git("add", "src", "tests")
    git("commit", "-m", "Preserve saved evidence during migration")
    old_sha = git("rev-parse", "HEAD")
    old_pass = observed_test(UPGRADE_TEST, expected=0)
    observed_test(FRESH_TEST, expected=0)
    git("switch", "-c", "migration-regression")
    fixture = project / "src/cognikernel/storage/migrations/023_evidence_occurrences.sql"
    fixed = fixture.read_text(encoding="utf-8")
    regression = fixed.replace("FROM raw_evidence;", "FROM raw_evidence WHERE 0;")
    assert regression != fixed
    fixture.write_text(regression, encoding="utf-8")
    git("commit", "-am", "Simulate skipping existing rows during upgrade")
    current_sha = git("rev-parse", "HEAD")
    current_fail = observed_test(UPGRADE_TEST, expected=1)
    observed_test(FRESH_TEST, expected=0)
    init_project(project, config)
    claim = utterance(claim_for("upgrade"), role="assistant")
    capture(project, config, "current-check", *current_fail, claim, swarm_parent="review", head_sha=current_sha)
    process(project, config)
    capture(project, config, "late-old-check", *old_pass, claim, swarm_parent="review", head_sha=old_sha)
    process(project, config)
    assert not (worktree_changes := git("status", "--porcelain")), worktree_changes
    audit = why(project, UPGRADE_TEST)
    claims = {row["commit"]: row for row in audit["claims"]}
    assert claims[current_sha]["verification"]["status"] == "disputed", audit
    assert claims[current_sha]["worker_delivery"]["verification_current"], audit
    assert claims[old_sha]["verification"]["status"] == "checked", audit
    assert not claims[old_sha]["worker_delivery"]["verification_current"], audit
    return {"current_revision": current_sha, "previous_revision": old_sha, "why": audit}


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="ck-product-video-") as scratch:
        root = Path(scratch)
        os.environ["COGNIKERNEL_DIR"] = str(root / "store")
        os.environ["HF_HUB_OFFLINE"] = "1"
        config = Config(
            cognikernel_dir=root / "store", capture_subagents=True, codex_sync_enabled=True, embedding_enabled=False,
        )
        payload = {
            "source": "CogniKernel development build run against disposable fixtures",
            "memory": memory(root, config),
            "conflict": conflict(root, config),
            "revision": revision(root, config),
        }
        Path(sys.argv[1]).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
