"""Both schema histories must converge without losing evidence or inventing lineage."""
import sqlite3
from pathlib import Path

import pytest

from cognikernel.model import Event
from cognikernel.storage import migrations
from cognikernel.storage.connection import get_connection
from cognikernel.storage.events import insert_event
from cognikernel.storage.evidence import store_evidence
from cognikernel.storage.reports import verifications


def _seed(conn, tmp_path, monkeypatch, version, *, prototype):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    legacy = Path(__file__).parents[1] / "fixtures" / "swarm_prototype"
    for path in migrations._MIGRATIONS_DIR.glob("*.sql"):
        if int(path.name[:3]) <= (22 if prototype else version):
            (scripts / path.name).write_bytes(path.read_bytes())
    if prototype:
        for path in legacy.glob("*.sql"):
            if int(path.name[:3]) <= version:
                (scripts / path.name).write_bytes(path.read_bytes())
    with monkeypatch.context() as patch:
        patch.setattr(migrations, "_MIGRATIONS_DIR", scripts)
        migrations.run_migrations(conn)
    assert migrations.read_schema_version(conn) == version
    evidence = store_evidence(conn, "p", "s", "transcript", b"fixture")
    event = insert_event(conn, Event(
        "p", "s", "DECISION", {"description": "Use SQLite for storage"}, "h", evidence_id=evidence,
    ))
    if prototype:
        conn.execute(
            "INSERT INTO claim_reports (event_id,report_id,origin_id,kind,outcome,recorded_at) "
            "VALUES (?, 'report', 'origin', 'check', 'support', 42)", (event,),
        )
        if version >= 24:
            conn.execute("UPDATE claim_reports SET source_evidence_id=?", (evidence,))
            conn.execute(
                "INSERT INTO swarm_observations (scope,node,origin_id,source_evidence_id,passed,pythonpath_src) "
                "VALUES ('scope','node','origin',?,1,0)", (evidence,),
            )
        if version == 25:
            conn.execute("UPDATE claim_reports SET method_id='pytest'")
            conn.execute("UPDATE swarm_observations SET method_id='pytest'")
    elif version == 27:
        conn.execute("INSERT INTO evidence_merge_receipts VALUES (?, ?)", (evidence, '{"mode":"legacy"}'))
    conn.commit()
    return evidence, event


@pytest.mark.parametrize("version", [23, 24, 25, 26, 27])
def test_release_upgrade_preserves_receipts(tmp_path, monkeypatch, version):
    with get_connection(tmp_path / "release.db") as conn:
        evidence, _ = _seed(conn, tmp_path, monkeypatch, version, prototype=False)
        migrations.run_migrations(conn)
        assert not verifications(conn, "p")
        if version == 27:
            assert conn.execute("SELECT policy FROM evidence_merge_receipts WHERE evidence_id=?",
                                (evidence,)).fetchone()[0] == '{"mode":"legacy"}'
        assert migrations.read_schema_version(conn) == migrations.EXPECTED_SCHEMA_VERSION
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


@pytest.mark.parametrize("version", [23, 24, 25])
def test_swarm_prototype_converges_with_release(tmp_path, monkeypatch, version):
    with get_connection(tmp_path / "prototype.db") as conn:
        evidence, event = _seed(conn, tmp_path, monkeypatch, version, prototype=True)
        migrations.run_migrations(conn)
        migrations.run_migrations(conn)
        assert migrations.read_schema_version(conn) == migrations.EXPECTED_SCHEMA_VERSION
        method = "pytest" if version == 25 else None
        assert tuple(conn.execute("SELECT * FROM claim_reports").fetchone()) == (
            event, "report", "origin", "check", "support", 42, evidence if version >= 24 else None, method,
        )
        assert verifications(conn, "p")[event].credit == int(version == 25)
        observations = [tuple(row) for row in conn.execute("SELECT * FROM swarm_observations")]
        assert observations == ([("scope", "node", "origin", evidence, 1, 0, method)] if version >= 24 else [])
        assert conn.execute("SELECT policy FROM evidence_merge_receipts WHERE evidence_id=?",
                            (evidence,)).fetchone()[0] is None
        assert store_evidence(conn, "p", "other", "transcript", b"fixture") != evidence
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_prototype_conversion_rolls_back_and_retries(tmp_path, monkeypatch):
    db = tmp_path / "interrupted.db"
    with get_connection(db) as conn:
        _seed(conn, tmp_path, monkeypatch, 25, prototype=True)
        before = list(conn.iterdump())
        execute = migrations._execute_migration_sql

        def interrupt(db, sql):
            execute(db, sql)
            if "CREATE TABLE claim_reports" in sql:
                raise sqlite3.OperationalError("injected interruption")

        with monkeypatch.context() as patch:
            patch.setattr(migrations, "_execute_migration_sql", interrupt)
            with pytest.raises(sqlite3.OperationalError, match="interruption"):
                migrations.run_migrations(conn)
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    with get_connection(db) as conn:
        assert list(conn.iterdump()) == before
        migrations.run_migrations(conn)
        assert migrations.read_schema_version(conn) == migrations.EXPECTED_SCHEMA_VERSION


def test_unrecognized_mixed_schema_is_untouched(tmp_path, monkeypatch):
    with get_connection(tmp_path / "mixed.db") as conn:
        _seed(conn, tmp_path, monkeypatch, 25, prototype=True)
        conn.execute("ALTER TABLE claim_reports ADD COLUMN extra TEXT")
        before = list(conn.iterdump())
        with pytest.raises(RuntimeError, match="Unrecognized swarm schema"):
            migrations.run_migrations(conn)
        assert list(conn.iterdump()) == before
