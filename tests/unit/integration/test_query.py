"""CK-2 — agent-facing memory queries (recall / find_related backing)."""
from __future__ import annotations

import json
import sqlite3
import stat

import pytest

from cognikernel.integration.query import _lexical_recall, find_related_memory, recall_memory
from cognikernel.storage.migrations import run_migrations


@pytest.fixture
def conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    run_migrations(c)
    yield c
    c.close()


def _insert(conn, eid, desc, etype="DECISION", archived=0, superseded_by=None):
    conn.execute(
        """INSERT INTO events (id, project_id, session_id, created_at, event_type,
                               payload, content_hash, weight, mention_count, archived, superseded_by)
           VALUES (?, 'p1', 's', ?, ?, ?, ?, 1.0, 1, ?, ?)""",
        (eid, eid, etype, json.dumps({"description": desc}), f"h{eid}", archived, superseded_by),
    )
    conn.commit()


class TestLexicalRecall:
    def test_ranks_most_overlapping_first(self, conn: sqlite3.Connection) -> None:
        _insert(conn, 1, "Use PostgreSQL for the primary database")
        _insert(conn, 2, "Frontend uses React and TypeScript")
        hits = _lexical_recall(conn, "p1", "which database do we use", 8)
        assert hits and hits[0]["id"] == 1

    def test_stopword_only_query_returns_empty(self, conn: sqlite3.Connection) -> None:
        _insert(conn, 1, "anything at all")
        assert _lexical_recall(conn, "p1", "the a an of", 8) == []

    def test_excludes_archived_and_superseded(self, conn: sqlite3.Connection) -> None:
        _insert(conn, 1, "database postgresql primary", archived=1)
        _insert(conn, 2, "database postgresql replica", superseded_by=99)
        assert _lexical_recall(conn, "p1", "database postgresql", 8) == []

    def test_respects_limit(self, conn: sqlite3.Connection) -> None:
        for i in range(1, 6):
            _insert(conn, i, f"database decision number {i}")
        assert len(_lexical_recall(conn, "p1", "database decision", 2)) == 2


def test_recall_memory_missing_project_returns_message(tmp_path) -> None:
    msg = recall_memory(str(tmp_path / "no_such_project"), "anything")
    assert "No CogniKernel memory" in msg


def test_recall_memory_end_to_end_lexical(tmp_path, monkeypatch) -> None:
    """Full wrapper, forced down the deterministic lexical path (model-independent)."""
    monkeypatch.setenv("COGNIKERNEL_DIR", str(tmp_path))
    monkeypatch.setattr("cognikernel.embedding.model.is_ready", lambda: False)

    from cognikernel.config import Config
    from cognikernel.integration.session import init_project
    from cognikernel.storage.connection import get_connection, get_db_path, hash_project_path

    proj = str(tmp_path / "proj")
    (tmp_path / "proj").mkdir()
    init_project(proj)
    pid = hash_project_path(proj)
    db = get_db_path(Config.load(project_path=proj), pid)
    with get_connection(db) as c:
        c.execute(
            """INSERT INTO events (project_id, session_id, created_at, event_type,
                                   payload, content_hash, weight, mention_count)
               VALUES (?, 's', 1, 'DECISION', ?, 'h1', 1.0, 1)""",
            (pid, json.dumps({"description": "Use PostgreSQL for the primary database"})),
        )
        c.commit()

    out = recall_memory(proj, "which database")
    assert "PostgreSQL" in out


def _two_session_project(tmp_path, monkeypatch):
    """A project with one claim from each of two sessions, captured a day apart."""
    from datetime import datetime

    from cognikernel.config import Config
    from cognikernel.integration.session import init_project
    from cognikernel.storage.connection import get_connection, get_db_path, hash_project_path
    from cognikernel.storage.evidence import store_evidence

    monkeypatch.setenv("COGNIKERNEL_DIR", str(tmp_path))
    monkeypatch.setattr("cognikernel.embedding.model.is_ready", lambda: False)
    proj = str(tmp_path / "proj")
    (tmp_path / "proj").mkdir()
    init_project(proj)
    pid = hash_project_path(proj)
    first, second = "3f2a9c1e-first-session", "8b7d4e20-second-session"
    ids = {}
    with get_connection(get_db_path(Config.load(project_path=proj), pid)) as c:
        for sid, day, key, desc in (
            (first, 11, "primary", "Use PostgreSQL for the primary database"),
            (first, 11, "weekly", "Back up the PostgreSQL database weekly"),
            (second, 12, "nightly", "Back up the PostgreSQL database nightly"),
        ):
            at = int(datetime(2026, 9, day, 10, 0).timestamp() * 1000)
            if key != "weekly":
                store_evidence(c, pid, sid, "transcript", desc.encode(), captured_at=at)
            cur = c.execute(
                """INSERT INTO events (project_id, session_id, created_at, event_type,
                                       payload, content_hash, weight, mention_count)
                   VALUES (?, ?, ?, 'DECISION', ?, ?, 1.0, 1)""",
                (pid, sid, at, json.dumps({"description": desc}), f"h-{key}"),
            )
            ids[key] = cur.lastrowid
        # The nightly backup replaced the weekly one: its value changed over time.
        c.execute("UPDATE events SET superseded_by = ? WHERE id = ?", (ids["nightly"], ids["weekly"]))
        c.commit()
    return proj, first, second, ids


def test_recall_results_carry_no_session_labels(tmp_path, monkeypatch) -> None:
    """Labels on changed values were removed (research/benchmarking/micro/results_2026-09-13b.md)."""
    proj, first, second, _ = _two_session_project(tmp_path, monkeypatch)

    out = recall_memory(proj, "postgresql database")

    assert any("nightly" in line for line in out.splitlines())
    assert "S2 · 09-12" not in out and "S1 · 09-11" not in out
    assert first not in out and second not in out


@pytest.mark.parametrize("with_fts", [True, False])
def test_queries_use_read_only_store_with_lexical_or_structural_memory(tmp_path, monkeypatch, with_fts):
    from cognikernel.config import Config
    from cognikernel.storage.connection import get_connection, get_db_path, hash_project_path

    project, _, _, ids = _two_session_project(tmp_path, monkeypatch)
    db = get_db_path(Config.load(project_path=project), hash_project_path(project))
    with get_connection(db) as writer:
        with writer:
            writer.execute(
                "UPDATE events SET payload=json_set(payload, '$.affected_files', json_array('db.py')) "
                "WHERE id IN (?, ?)", (ids["primary"], ids["nightly"]),
            )
            if not with_fts:
                writer.execute("UPDATE meta SET value='0' WHERE key='fts_enabled'")
        writer.execute("PRAGMA journal_mode=DELETE")
    if not with_fts:
        monkeypatch.setattr("cognikernel.storage.fts.fts_available", lambda conn: False)

    connect = sqlite3.connect
    opens = []

    def readonly_only(database, *args, **kwargs):
        assert kwargs.get("uri") and "mode=ro" in database, "Query opened a writable connection"
        opens.append(database)
        return connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", readonly_only)
    before = db.read_bytes()
    original_mode = stat.S_IMODE(db.stat().st_mode)
    db.chmod(stat.S_IREAD)
    try:
        recalled = recall_memory(project, "primary database")
        related = find_related_memory(project, "primary database")
    finally:
        db.chmod(original_mode)
    assert "Use PostgreSQL for the primary database" in recalled
    assert "nightly" in related and "structural" in related
    assert len(opens) == 2
    assert db.read_bytes() == before


@pytest.mark.parametrize(("command", "options", "expected", "opens"), [
    ("doctor", ("--strict",), "status     : OK", 2),
    ("failures", (), "example extraction failure", 1),
    ("show", ("--as-of", "2026-09-11"), "Use PostgreSQL", 1),
    ("explain-recall", ("primary database", "--model-wait", "0"), "Use PostgreSQL", 1),
    ("why", ("primary database",), "Use PostgreSQL", 1),
])
def test_cli_inspection_opens_current_store_read_only(
    tmp_path, monkeypatch, capsys, command, options, expected, opens,
):
    import sys

    from cognikernel.config import Config
    from cognikernel.integration import health
    from cognikernel.integration.cli import main
    from cognikernel.storage.connection import get_connection, get_db_path, hash_project_path
    from cognikernel.storage.events import insert_extraction_failure

    project, session, _, _ = _two_session_project(tmp_path, monkeypatch)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setattr(health, "check_symbol_extraction", lambda: health.HealthCheck("symbols", True, "available"))
    project_id = hash_project_path(project)
    db = get_db_path(Config.load(project_path=project), project_id)
    with get_connection(db) as writer:
        insert_extraction_failure(writer, project_id, session, "extract", "example extraction failure", "")
        writer.execute("PRAGMA journal_mode=DELETE")

    connect = sqlite3.connect
    paths = []

    def connect_read_only(database, *args, **kwargs):
        assert kwargs.get("uri") and "mode=ro" in database
        paths.append(database)
        return connect(database, *args, **kwargs)

    before = db.read_bytes()
    monkeypatch.setattr(sqlite3, "connect", connect_read_only)
    monkeypatch.setattr(sys, "argv", ["cognikernel", command, project, *options])
    main()

    assert expected in capsys.readouterr().out
    # Doctor also inspects the on-disk project registration.
    assert paths == [db.resolve().as_uri() + "?mode=ro"] * opens
    assert db.read_bytes() == before


def test_recall_migrates_a_populated_older_store(tmp_path, monkeypatch):
    from shutil import copyfile

    from cognikernel.config import EXPECTED_SCHEMA_VERSION, Config
    from cognikernel.integration.session import init_project
    from cognikernel.model import Event
    from cognikernel.storage import migrations
    from cognikernel.storage.connection import get_connection, get_db_path, get_readonly_connection
    from cognikernel.storage.events import insert_event

    project = tmp_path / "project"
    project.mkdir()
    config = Config(cognikernel_dir=tmp_path / "data")
    old_migrations = tmp_path / "schema22"
    old_migrations.mkdir()
    for source in migrations._MIGRATIONS_DIR.glob("*.sql"):
        if int(source.name.split("_", 1)[0]) <= 22:
            copyfile(source, old_migrations / source.name)
    with monkeypatch.context() as seed:
        seed.setattr(migrations, "_MIGRATIONS_DIR", old_migrations)
        project_id = init_project(project, config=config)
    db = get_db_path(config, project_id)
    with get_connection(db) as conn:
        assert migrations.read_schema_version(conn) == 22
        insert_event(conn, Event(
            project_id, "old", "DECISION", {"description": "Use PostgreSQL for billing."}, "legacy-claim",
        ))

    assert "PostgreSQL" in recall_memory(str(project), "billing", config=config)
    with get_readonly_connection(db) as conn:
        assert migrations.read_schema_version(conn) == EXPECTED_SCHEMA_VERSION
        assert conn.execute("SELECT content_hash FROM events").fetchone()[0] == "legacy-claim"


def test_recall_repairs_fts_when_available_again(tmp_path, monkeypatch):
    from cognikernel.config import Config
    from cognikernel.storage.connection import (
        get_connection,
        get_db_path,
        get_readonly_connection,
        hash_project_path,
    )
    from cognikernel.storage.fts import fts_enabled

    project, _, _, _ = _two_session_project(tmp_path, monkeypatch)
    db = get_db_path(Config.load(project_path=project), hash_project_path(project))
    with get_connection(db) as writer, writer:
        writer.execute("DROP TABLE events_fts")
        writer.execute("UPDATE meta SET value='0' WHERE key='fts_enabled'")

    assert "PostgreSQL" in recall_memory(project, "primary database")
    with get_readonly_connection(db) as conn:
        assert fts_enabled(conn)
        assert conn.execute("SELECT COUNT(*) FROM events_fts").fetchone()[0] == 3


def test_queries_report_newer_schema_without_writing(tmp_path, monkeypatch):
    from cognikernel.config import EXPECTED_SCHEMA_VERSION, Config
    from cognikernel.storage.connection import get_connection, get_db_path, hash_project_path

    project, _, _, _ = _two_session_project(tmp_path, monkeypatch)
    db = get_db_path(Config.load(project_path=project), hash_project_path(project))
    newer = EXPECTED_SCHEMA_VERSION + 1
    with get_connection(db) as writer:
        with writer:
            writer.execute("UPDATE meta SET value=? WHERE key='schema_version'", (str(newer),))
        writer.execute("PRAGMA journal_mode=DELETE")
    before = db.read_bytes()

    for tool in (recall_memory, find_related_memory):
        assert f"schema v{newer} is newer than this runtime supports" in tool(project, "database")
    assert db.read_bytes() == before


def test_query_functions_never_raise(tmp_path, monkeypatch) -> None:
    """Both entrypoints return a string even when the underlying call blows up."""
    monkeypatch.setenv("COGNIKERNEL_DIR", str(tmp_path))
    # Missing project → safe message, not an exception.
    assert isinstance(recall_memory(str(tmp_path / "x"), "q"), str)
    assert isinstance(find_related_memory(str(tmp_path / "x"), "q"), str)
