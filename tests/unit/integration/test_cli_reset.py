from __future__ import annotations

import sys

import pytest

from cognikernel.config import Config
from cognikernel.delta.merge import execute_merge
from cognikernel.integration.cli import main
from cognikernel.integration.session import init_project
from cognikernel.model import Event
from cognikernel.storage import fts
from cognikernel.storage.connection import get_connection, get_db_path
from cognikernel.storage.events import insert_event
from cognikernel.storage.evidence import store_evidence


@pytest.mark.parametrize("with_fts", [True, False])
def test_reset_clears_project_state_and_keeps_the_store_usable(
    tmp_path, monkeypatch, with_fts
) -> None:
    if not with_fts:
        monkeypatch.setattr(fts, "fts_available", lambda conn: False)
    project = tmp_path / "project"
    project.mkdir()
    config = Config.load(project_path=project)
    project_id = init_project(project, config)
    db_path = get_db_path(config, project_id)

    with get_connection(db_path) as conn:
        if with_fts and not fts.fts_enabled(conn):
            pytest.skip("SQLite lacks FTS5")
        event = Event(project_id, "s", "DECISION", {"description": "Keep old claim"}, "old")
        event_id = insert_event(conn, event)
        # Simulate an index row left by a previous version of reset.
        conn.execute("DELETE FROM events WHERE id = ?", (event_id,))
        live = Event(project_id, "s", "DECISION", {"description": "Keep current claim"}, "live")
        live_id = insert_event(conn, live)
        if with_fts:
            assert conn.execute("SELECT count(*) FROM events_fts").fetchone()[0] == 2
        conn.execute(
            "INSERT INTO render_ledger (project_id, session_id, event_id, channel, rendered_at) "
            "VALUES (?, 's', ?, 'block', 1)", (project_id, live_id),
        )
        conn.execute(
            "INSERT INTO write_session_cache VALUES (?, 's', 'fixture.py', 1, 1, 1, 'Write')",
            (project_id,),
        )
        conn.execute("INSERT INTO quality_telemetry VALUES (?, 's', 'D2', 1, 1)", (project_id,))
        evidence_id = store_evidence(conn, project_id, "s", "transcript", b"fixture")
        execute_merge(conn, "s", [], evidence_id=evidence_id)
        conn.execute(
            "INSERT INTO claim_reports VALUES (?, 'run', 'origin', 'check', 'support', 1, ?, 'pytest')",
            (live_id, evidence_id),
        )
        conn.execute(
            "INSERT INTO swarm_observations VALUES ('scope', 'node', 'origin', ?, 1, 0, 'pytest')",
            (evidence_id,),
        )
        conn.execute("INSERT INTO session_decay_receipts VALUES (?, 's')", (project_id,))
        conn.commit()

    monkeypatch.setattr(sys, "argv", ["cognikernel", "reset", str(project), "--yes"])
    main()

    with get_connection(db_path) as conn:
        tables = [
            "events", "render_ledger", "write_session_cache", "quality_telemetry",
            "evidence_merge_receipts", "session_decay_receipts", "claim_reports", "swarm_observations",
        ]
        if with_fts:
            tables.append("events_fts")
        for table in tables:
            assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0, table
        stored_path = conn.execute("SELECT value FROM meta WHERE key='project_path'").fetchone()[0]
        assert stored_path == str(project)
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []

        new_event = Event(project_id, "s", "DECISION", {"description": "Store new claim"}, "new")
        new_id = insert_event(conn, new_event)
        if with_fts:
            assert fts.bm25_search(conn, project_id, "new")[0]["id"] == new_id
