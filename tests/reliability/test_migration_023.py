import sqlite3
from pathlib import Path

import pytest

from cognikernel.config import EXPECTED_SCHEMA_VERSION

from cognikernel.model import Event
from cognikernel.storage import migrations
from cognikernel.storage.connection import get_connection
from cognikernel.storage.cursors import get_cursor, save_cursor
from cognikernel.storage.events import insert_event
from cognikernel.storage.evidence import load_full_transcript, store_evidence
from cognikernel.storage.jobs import ack_stage, enqueue_extraction


def test_v22_upgrade_preserves_evidence_references_and_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    migrations_dir = migrations._MIGRATIONS_DIR
    fixture_migrations = tmp_path / "migrations"
    fixture_migrations.mkdir()
    for path in migrations_dir.glob("*.sql"):
        if int(path.stem.split("_", 1)[0]) <= 22:
            (fixture_migrations / path.name).write_bytes(path.read_bytes())

    db_path = tmp_path / "legacy.db"
    with get_connection(db_path) as conn:
        with monkeypatch.context() as patch:
            patch.setattr(migrations, "_MIGRATIONS_DIR", fixture_migrations)
            migrations.run_migrations(conn)
        # Schema 22's project-wide deduplication could reuse an identical
        # prefix captured by a different session or source. Its successor
        # then referred to that shared prefix, as this fixture models.
        root = store_evidence(conn, "p", "earlier-session", "jsonl_transcript", b"root\n")
        tail = store_evidence(
            conn, "p", "s", "transcript", b"tail\n", prev_evidence_id=root,
            metadata={"head_sha": "a" * 40},
        )
        deleted = store_evidence(conn, "p", "s", "transcript", b"removed\n")
        conn.execute("DELETE FROM raw_evidence WHERE id=?", (deleted,))
        conn.execute("UPDATE raw_evidence SET llm_extractor_version='old' WHERE id=?", (tail,))
        insert_event(
            conn, Event("p", "s", "DECISION", {"description": "Keep history"}, "h", evidence_id=tail)
        )
        job_id = enqueue_extraction(conn, "p", "s", tail, "extract.transcript")
        ack_stage(conn, job_id, "CLASSIFIED", output_ref="events:1")
        save_cursor(conn, "p", "s", 2, "anchor", last_evidence_id=tail)
        conn.execute(
            """
            INSERT INTO enrichment_jobs
                (project_id, evidence_id, enrichment_kind, extractor_version, queued_at)
            VALUES ('p', ?, 'llm_decision_extraction', 'old', 1)
            """,
            (root,),
        )
        conn.commit()
        tables = (
            "raw_evidence", "events", "event_provenance", "extraction_jobs",
            "extraction_job_acks", "enrichment_jobs", "ingest_cursors",
        )
        before = {table: conn.execute(f"SELECT * FROM {table}").fetchall() for table in tables}
        migration = migrations_dir / "023_evidence_occurrences.sql"
        (fixture_migrations / migration.name).write_text(
            migration.read_text(encoding="utf-8") + "\nINSERT INTO missing_table VALUES (1);\n",
            encoding="utf-8",
        )

        with monkeypatch.context() as patch:
            patch.setattr(migrations, "_MIGRATIONS_DIR", fixture_migrations)
            with pytest.raises(sqlite3.OperationalError, match="missing_table"):
                migrations.run_migrations(conn)
        assert conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "22"
        for table in tables:
            assert conn.execute(f"SELECT * FROM {table}").fetchall() == before[table]

        migrations.run_migrations(conn)
        assert int(conn.execute(
            "SELECT value FROM meta WHERE key='schema_version'"
        ).fetchone()[0]) == EXPECTED_SCHEMA_VERSION
        for table in tables:
            assert conn.execute(f"SELECT * FROM {table}").fetchall() == before[table]
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert get_cursor(conn, "p", "s", source_type="transcript").last_evidence_id == tail
        assert load_full_transcript(conn, tail) == b"root\ntail\n"
        assert store_evidence(
            conn, "p", "s", "transcript", b"tail\n", prev_evidence_id=root
        ) == tail
        assert store_evidence(conn, "p", "other-session", "transcript", b"tail\n") > deleted
