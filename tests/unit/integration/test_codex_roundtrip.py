"""End-to-end cross-platform round-trip (Sprint L / L6).

A decision made in a Codex session must reach the Claude SessionStart block:
  rollout (cwd=project) -> codex-sync -> worker extract -> handle_session_start.
The reverse direction (Codex reading Claude memory) already works via the shared
DB + the get_session_state MCP tool, so this gates the half L1-L4 added.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from cognikernel.config import Config


@pytest.fixture
def initialized(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("COGNIKERNEL_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("COGNIKERNEL_DISABLE_AUTO_WARM", "1")
    from cognikernel.integration.session import init_project

    proj = tmp_path / "proj"
    proj.mkdir()
    init_project(str(proj))
    codex_home = tmp_path / "codex"
    cfg = dataclasses.replace(Config.load(project_path=str(proj)), codex_sync_enabled=True, codex_home=codex_home)
    return proj, codex_home, cfg


def _write_rollout(codex_home: Path, cwd: str, sid: str, text: str) -> None:
    d = codex_home / "sessions" / "2026" / "06" / "21"
    d.mkdir(parents=True, exist_ok=True)
    recs = [
        None,
        {"type": "session_meta", "payload": {"id": sid, "cwd": cwd}},
        {"type": "response_item", "payload": {"type": "message", "role": "user",
                                              "content": [{"type": "input_text", "text": text}]}},
    ]
    (d / f"rollout-{sid}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in recs), encoding="utf-8"
    )


def test_codex_decision_reaches_claude_block(initialized) -> None:
    from cognikernel.integration.codex_sync import sync_codex_rollouts
    from cognikernel.integration.session import process_jobs
    from cognikernel.integration.session_start import handle_session_start

    proj, codex_home, cfg = initialized
    _write_rollout(codex_home, str(proj), "sid-pg",
                   "We decided to use Postgres for the primary datastore")

    # Codex -> store
    assert sync_codex_rollouts(str(proj), cfg)["captured"] == 1
    assert process_jobs(str(proj), config=cfg)["failed"] == 0

    # store -> Claude SessionStart block (handle_session_start does NOT re-sync,
    # so the temp codex_home is not needed here; the decision is already persisted)
    block = handle_session_start(str(proj), config=cfg)
    assert "Postgres" in block, f"Codex decision missing from the block:\n{block}"


@pytest.mark.parametrize("source_type, flag", [("codex_rollout", "codex"), ("jsonl_transcript", "jsonl")])
def test_cli_extract_matches_worker_for_mixed_jsonl(initialized, source_type, flag, tmp_path) -> None:
    from argparse import Namespace

    from cognikernel.integration.cli import _cmd_extract
    from cognikernel.integration.session import process_jobs, session_capture
    from cognikernel.storage.connection import get_connection, get_db_path, resolve_project_id

    proj, _, cfg = initialized
    decision = "We decided to use Postgres for the primary datastore."
    if source_type == "codex_rollout":
        record = {"type": "response_item", "payload": {"type": "message", "role": "user", "content": decision}}
    else:
        record = {"type": "user", "message": {"content": decision}}
    raw = "null\n[]\n42\n" + json.dumps(record)
    transcript_file = tmp_path / "transcript.jsonl"
    transcript_file.write_text(raw, encoding="utf-8")
    head = "a" * 40
    _cmd_extract(Namespace(
        project_path=proj, session_id="inline", transcript_file=str(transcript_file),
        head_sha=head, **{flag: True},
    ))

    worker_proj = tmp_path / "worker"
    worker_proj.mkdir()
    session_capture(worker_proj, "queued", raw, config=cfg, evidence_source_type=source_type, head_sha=head)
    assert process_jobs(worker_proj, config=cfg)["processed"] == 1

    def claims(path):
        with get_connection(get_db_path(cfg, resolve_project_id(path, cfg))) as conn:
            return conn.execute(
                "SELECT event_type, content_hash, payload, captured_at_sha FROM events"
                " ORDER BY event_type, content_hash"
            ).fetchall()

    inline = claims(proj)
    assert inline and all(row["captured_at_sha"] == head for row in inline)
    assert inline == claims(worker_proj)
