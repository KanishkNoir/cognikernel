from pathlib import Path

import pytest

from cognikernel.delta.decay import DECAY_FACTOR, apply_decay_pass
from cognikernel.model import Event
from cognikernel.storage import migrations
from cognikernel.storage.connection import get_connection
from cognikernel.storage.events import insert_event


def test_decay_upgrade_keeps_only_the_sessions_proven_by_legacy_markers(tmp_path: Path, monkeypatch):
    versions = tmp_path / "v24"
    versions.mkdir()
    for migration in migrations._MIGRATIONS_DIR.glob("*.sql"):
        if int(migration.stem.split("_", 1)[0]) <= 24:
            (versions / migration.name).write_bytes(migration.read_bytes())

    with get_connection(tmp_path / "v24.db") as conn:
        with monkeypatch.context() as patch:
            patch.setattr(migrations, "_MIGRATIONS_DIR", versions)
            migrations.run_migrations(conn)
        assert conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "24"
        conn.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            [
                ("last_decay_session:p", "marked"),
                ("last_decay_session:other", "their-session"),
                ("last_decay_session_notes", "unrelated"),
            ],
        )
        existing = insert_event(conn, Event(
            "p", "unmarked", "DECISION", {"description": "Stored claim"}, "existing", weight=0.5,
        ))
        archived = insert_event(conn, Event(
            "p", "archived", "DECISION", {"description": "Old claim"}, "historical",
            weight=0.04,
        ))
        conn.execute("UPDATE events SET archived=1 WHERE id=?", (archived,))
        conn.commit()
        migrations.run_migrations(conn)
        migrations.run_migrations(conn)

        rows = conn.execute("SELECT project_id, session_id FROM session_decay_receipts").fetchall()
        assert {tuple(row) for row in rows} == {("p", "marked"), ("other", "their-session")}
        apply_decay_pass(conn, "p", "marked")
        assert conn.execute("SELECT weight FROM events WHERE id=?", (existing,)).fetchone()[0] == 0.5
        apply_decay_pass(conn, "p", "new")
        apply_decay_pass(conn, "p", "marked")
        assert conn.execute(
            "SELECT weight FROM events WHERE id=?", (existing,)
        ).fetchone()[0] == pytest.approx(0.5 * DECAY_FACTOR)
        historical = conn.execute(
            "SELECT archived, archived_at, weight FROM events WHERE id=?", (archived,)
        ).fetchone()
        assert tuple(historical) == (1, None, 0.04)
