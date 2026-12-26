"""Verify a stopped schema-22 writer handoff using the installed CogniKernel."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

_LEGACY_SCHEMA = 22
_DATASTORE = "We decided to use PostgreSQL as the application datastore."
_EXPORTS = "We decided to use Parquet for billing exports."
_REPORTS = "We decided to use cron for report scheduling."
_NOTIFICATIONS = "We decided to use WebSockets for the notification stream."
_RECALL_PROBES = {
    "application datastore": "PostgreSQL",
    "billing exports": "Parquet",
    "report scheduling": "cron",
    "notification stream": "WebSockets",
}


def _claude_capture(text: str) -> str:
    return json.dumps({"type": "user", "message": {"content": text}}) + "\n"


def _write_codex_rollout(codex_home: Path, project: Path) -> None:
    today = date.today()
    directory = codex_home / "sessions" / f"{today:%Y/%m/%d}"
    directory.mkdir(parents=True)
    messages = [
        {"type": "session_meta", "payload": {"id": "codex-new", "cwd": str(project)}},
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": _NOTIFICATIONS}],
            },
        },
    ]
    (directory / "rollout-codex-new.jsonl").write_text(
        "\n".join(map(json.dumps, messages)) + "\n", encoding="utf-8",
    )


def _rows(conn: sqlite3.Connection, query: str) -> list[tuple]:
    return [tuple(row) for row in conn.execute(query)]


def _evidence(conn: sqlite3.Connection) -> list[tuple]:
    return _rows(conn, "SELECT * FROM raw_evidence ORDER BY id")


def _claims(conn: sqlite3.Connection) -> list[tuple]:
    return _rows(conn, """
        SELECT id, evidence_id, content_hash, payload, mention_count, superseded_by, archived
        FROM events ORDER BY id
    """)


def _check_integrity(conn: sqlite3.Connection) -> None:
    assert _rows(conn, "PRAGMA integrity_check") == [("ok",)], "SQLite integrity check failed"
    assert not _rows(conn, "PRAGMA foreign_key_check"), "A stored foreign key is invalid"


def _seed_legacy(project: Path) -> None:
    # This function runs in a child whose Python path points to the old source.
    from cognikernel.config import EXPECTED_SCHEMA_VERSION
    from cognikernel.integration.session import init_project, process_jobs, session_capture

    assert EXPECTED_SCHEMA_VERSION == _LEGACY_SCHEMA, "Wrong runtime for the upgrade fixture"
    init_project(project)
    session_capture(project, "claude-committed", _claude_capture(_DATASTORE))
    first = process_jobs(project)
    assert first["processed"] == 1 and first["failed"] == 0, first
    session_capture(project, "claude-queued", _claude_capture(_EXPORTS))


def _verify_upgrade(project: Path, codex_home: Path) -> None:
    from cognikernel.config import EXPECTED_SCHEMA_VERSION, Config
    from cognikernel.integration.codex_sync import sync_codex_rollouts
    from cognikernel.integration.mcp_server import get_session_state, recall
    from cognikernel.integration.session import (
        init_project, process_jobs, rebuild_from_raw, session_capture,
    )
    from cognikernel.integration.session_start import handle_session_start
    from cognikernel.storage.connection import get_db_path, get_readonly_connection

    config = replace(Config.load(project_path=project), codex_home=codex_home, codex_sync_enabled=True)
    legacy_db, = config.projects_dir.glob("*.db")
    with get_readonly_connection(legacy_db) as conn:
        version_query = "SELECT value FROM meta WHERE key='schema_version'"
        assert _rows(conn, version_query) == [(str(_LEGACY_SCHEMA),)]
        legacy_evidence = _evidence(conn)
        legacy_claims = _claims(conn)
        assert len(legacy_evidence) == 2 and legacy_claims, "Legacy fixture is incomplete"
        assert _rows(conn, "SELECT session_id, state FROM extraction_jobs ORDER BY id") == [
            ("claude-committed", "completed"), ("claude-queued", "queued"),
        ], "The upgrade fixture must contain pending and committed work"

    assert EXPECTED_SCHEMA_VERSION > _LEGACY_SCHEMA, "Expected an installed newer runtime"
    project_id = init_project(project, config=config)
    db = get_db_path(config, project_id)
    assert db == legacy_db, "Upgrade selected a different project store"
    with get_readonly_connection(db) as conn:
        assert _rows(conn, version_query) == [(str(EXPECTED_SCHEMA_VERSION),)]
        assert _evidence(conn) == legacy_evidence, "Upgrade changed existing evidence"
        assert _claims(conn) == legacy_claims, "Upgrade changed existing claims"

    claude_sessions = ("claude-new-a", "claude-new-b")
    for session in claude_sessions:
        session_capture(project, session, _claude_capture(_REPORTS), config=config)
    _write_codex_rollout(codex_home, project)
    assert sync_codex_rollouts(project, config)["captured"] == 1, "Codex rollout was not captured"
    drain = process_jobs(project, config=config)
    assert drain["processed"] == 4 and drain["failed"] == 0, drain

    ownership_query = """
        SELECT j.session_id, e.session_id, e.source_type, j.state
        FROM extraction_jobs j JOIN raw_evidence e ON e.id = j.evidence_id
        ORDER BY j.session_id
    """
    receipt_query = "SELECT evidence_id FROM evidence_merge_receipts ORDER BY evidence_id"
    provenance_query = """
        SELECT event_id, raw_evidence_id FROM event_provenance ORDER BY event_id, raw_evidence_id
    """
    with get_readonly_connection(db) as conn:
        expected_owners = [
            (session, session, "jsonl_transcript", "completed")
            for session in ("claude-committed", "claude-queued", *claude_sessions)
        ] + [("codex-new", "codex-new", "codex_rollout", "completed")]
        assert _rows(conn, ownership_query) == sorted(expected_owners), "Job evidence ownership changed"
        assert _rows(conn, """
            SELECT COUNT(*), COUNT(DISTINCT content_sha256) FROM raw_evidence
            WHERE session_id IN ('claude-new-a', 'claude-new-b')
        """) == [(2, 1)], "Identical Claude captures lost their separate evidence IDs"
        assert _rows(conn, """
            SELECT COUNT(DISTINCT p.event_id), COUNT(DISTINCT p.raw_evidence_id)
            FROM event_provenance p JOIN raw_evidence e ON e.id = p.raw_evidence_id
            WHERE e.session_id IN ('claude-new-a', 'claude-new-b')
        """) == [(1, 2)], "The repeated claim must retain both evidence links"
        assert _rows(conn, receipt_query) == _rows(conn, "SELECT id FROM raw_evidence ORDER BY id")
        evidence = _evidence(conn)
        claims = _claims(conn)
        provenance = _rows(conn, provenance_query)
        _check_integrity(conn)

    for session in claude_sessions:
        session_capture(project, session, _claude_capture(_REPORTS), config=config)
    assert sync_codex_rollouts(project, config)["captured"] == 0
    retry = process_jobs(project, config=config)
    assert retry["processed"] == retry["failed"] == 0, retry
    with get_readonly_connection(db) as conn:
        assert _evidence(conn) == evidence and _claims(conn) == claims
        assert _rows(conn, provenance_query) == provenance
        assert _rows(conn, receipt_query) == _rows(conn, "SELECT id FROM raw_evidence ORDER BY id")

    claude_state = handle_session_start(str(project), config=config)
    mcp_state = get_session_state(str(project))
    for question, value in _RECALL_PROBES.items():
        assert value in claude_state and value in mcp_state, f"{value} is missing from project state"
        assert value in recall(str(project), question), f"Recall failed for {question!r}"

    source_bytes = db.read_bytes()
    wal = db.with_name(db.name + "-wal")
    wal_bytes = wal.read_bytes() if wal.exists() else b""
    rebuilt = rebuild_from_raw(project, config=config)
    assert rebuilt["errors"] == 0 and rebuilt["evidence_count"] == len(evidence), rebuilt
    assert db.read_bytes() == source_bytes, "Rebuild modified its source database"
    assert (wal.read_bytes() if wal.exists() else b"") == wal_bytes, "Rebuild modified source WAL contents"
    with get_readonly_connection(Path(rebuilt["sidecar_path"])) as conn:
        assert _evidence(conn) == evidence, "Rebuild changed evidence content or identity"
        _check_integrity(conn)
        rebuilt_text = "\n".join(row[0] for row in conn.execute("""
            SELECT json_extract(payload, '$.description') FROM events
            WHERE archived=0 AND superseded_by IS NULL
        """))
    assert all(value in rebuilt_text for value in _RECALL_PROBES.values()), "Rebuild lost a decision"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--legacy-src", type=Path, help="Path to the schema-22 checkout's src directory")
    phase.add_argument("--seed-legacy", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.seed_legacy:
        _seed_legacy(args.seed_legacy)
        return

    legacy_src = args.legacy_src.resolve()
    if not (legacy_src / "cognikernel" / "__init__.py").is_file():
        parser.error("--legacy-src must contain the schema-22 cognikernel package")
    with TemporaryDirectory(prefix="ck-upgrade-") as temp_dir:
        root = Path(temp_dir)
        project = root / "project"
        project.mkdir()
        codex_home = root / "codex"
        os.environ.update(
            COGNIKERNEL_DIR=str(root / "data"),
            COGNIKERNEL_PROJECT_PATH=str(project),
            COGNIKERNEL_DISABLE_AUTO_WARM="1",
            COGNIKERNEL_EXTRACTOR="legacy",
            CLAUDE_CONFIG_DIR=str(root / "claude"),
            CODEX_HOME=str(codex_home),
        )
        # Wait for the old writer to exit before the installed runtime opens the store.
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--seed-legacy", str(project)],
            env={**os.environ, "PYTHONPATH": str(legacy_src)},
            cwd=root,
            check=True,
            timeout=120,
        )
        _verify_upgrade(project, codex_home)
    print("Packaged upgrade, Claude and Codex recovery, recall, and sidecar rebuild passed")


if __name__ == "__main__":
    main()
