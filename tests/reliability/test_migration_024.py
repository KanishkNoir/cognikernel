from pathlib import Path

from cognikernel.model import Event
from cognikernel.storage import migrations
from cognikernel.storage.connection import get_connection
from cognikernel.storage.events import insert_event
from cognikernel.storage.evidence import store_evidence
from cognikernel.storage.jobs import ack_stage, enqueue_extraction
from cognikernel.storage.provenance import claim_provenance


def test_upgrade_backfills_only_evidence_with_a_legacy_merge_marker(tmp_path: Path, monkeypatch):
    versions = tmp_path / "v23"
    versions.mkdir()
    for migration in migrations._MIGRATIONS_DIR.glob("*.sql"):
        if int(migration.stem.split("_", 1)[0]) <= 23:
            (versions / migration.name).write_bytes(migration.read_bytes())

    with get_connection(tmp_path / "v23.db") as conn:
        with monkeypatch.context() as patch:
            patch.setattr(migrations, "_MIGRATIONS_DIR", versions)
            migrations.run_migrations(conn)
        assert conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "23"
        linked = store_evidence(conn, "p", "s", "transcript", b"event evidence")
        acknowledged = store_evidence(conn, "p", "s", "transcript", b"no candidates accepted")
        pending = store_evidence(conn, "p", "s", "transcript", b"never merged")
        event_id = insert_event(
            conn, Event("p", "s", "DECISION", {"description": "Keep evidence"}, "h", evidence_id=linked)
        )
        done = enqueue_extraction(conn, "p", "s", acknowledged, "extract.transcript")
        ack_stage(conn, done, "MERGED")
        waiting = enqueue_extraction(conn, "p", "s", pending, "extract.transcript")
        ack_stage(conn, waiting, "CLASSIFIED")
        conn.execute(
            """
            INSERT INTO state_projections
                (project_id, built_at, event_id_high_water, hard_constraints,
                 ranked_decisions, component_map, graveyard, active_threads, summary)
            VALUES ('p', 1, ?, '[]', '[]', '{}', '[]', '[]', '')
            """,
            (event_id,),
        )
        conn.commit()

        migrations.run_migrations(conn)
        migrations.run_migrations(conn)

        receipts = {r["evidence_id"] for r in conn.execute("SELECT evidence_id FROM evidence_merge_receipts")}
        assert receipts == {linked, acknowledged}
        assert conn.execute("SELECT COUNT(*) FROM state_projections").fetchone()[0] == 0
        assert claim_provenance(conn, event_id)[0]["policy"] is None
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
