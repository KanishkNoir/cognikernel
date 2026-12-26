from __future__ import annotations

import sqlite3
from pathlib import Path

from cognikernel.config import EXPECTED_PROJECTION_VERSION, EXPECTED_SCHEMA_VERSION

_MIGRATIONS_DIR = Path(__file__).parent / "migrations"


class NewerSchemaError(RuntimeError):
    """A store belongs to a newer runtime."""

    def __init__(self, version: int) -> None:
        super().__init__(
            f"Database schema v{version} is newer than this runtime supports "
            f"(v{EXPECTED_SCHEMA_VERSION}). Upgrade CogniKernel to use this store."
        )


def read_schema_version(conn: sqlite3.Connection) -> int | None:
    """Read the version from an existing store without bootstrapping it."""
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
    except sqlite3.OperationalError:
        # An empty database has no meta table. Other errors must reach the caller.
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'").fetchone() is None:
            return None
        raise
    return int(row[0]) if row else None


def require_supported_schema(version: int | None) -> None:
    if version is not None and version > EXPECTED_SCHEMA_VERSION:
        raise NewerSchemaError(version)


def needs_store_setup(conn: sqlite3.Connection) -> bool:
    """Check whether a query must initialize or migrate the store first."""
    version = read_schema_version(conn)
    require_supported_schema(version)
    if (
        version != EXPECTED_SCHEMA_VERSION
        or _read_projection_version(conn) != EXPECTED_PROJECTION_VERSION
    ):
        return True

    from cognikernel.storage.fts import fts_available, fts_enabled

    return not fts_enabled(conn) and fts_available(conn)


def run_migrations(conn: sqlite3.Connection) -> None:
    """Apply all pending schema migrations and validate the projection version.

    Safe to call on every startup — idempotent by design.
    """
    require_supported_schema(read_schema_version(conn))
    _bootstrap_meta(conn)
    _run_schema_migrations(conn)
    _check_projection_version(conn)
    # FTS5 lives outside the numbered chain: availability depends on the user's
    # SQLite build, and a missing extension must degrade (lexical axis absent),
    # never abort migrations. ensure_fts is one meta SELECT once established.
    try:
        from cognikernel.storage.fts import ensure_fts
        ensure_fts(conn)
    except Exception:
        pass


# ── internals ────────────────────────────────────────────────────────────────

def _bootstrap_meta(conn: sqlite3.Connection) -> None:
    """Ensure the meta table exists with seed rows before any migrations run.

    This is the chicken-and-egg bootstrap: we need meta to know which
    migrations to run, but meta is also created inside migration 001.

    Reads the sqlite_master catalog first (zero write cost) to detect the
    fully-bootstrapped case (meta table exists + both rows present). This
    makes `run_migrations` safe to call concurrently with the background
    process-jobs worker — doctor/show won't fight the worker for the write
    lock when nothing actually needs writing.
    """
    # Fast path: meta table and both seed rows already exist — no writes needed.
    try:
        meta_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'"
        ).fetchone()
        if meta_exists:
            rows = conn.execute(
                "SELECT key FROM meta WHERE key IN ('schema_version','projection_version')"
            ).fetchall()
            if len(rows) >= 2:
                return  # fully bootstrapped, skip all writes
    except Exception:
        pass  # if the read fails, fall through to the full bootstrap

    # Slow path: table or seed rows are missing — do the writes.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', '0')"
    )
    conn.execute(
        "INSERT OR IGNORE INTO meta (key, value) VALUES ('projection_version', ?)",
        (str(EXPECTED_PROJECTION_VERSION),),
    )
    conn.commit()


def _run_schema_migrations(conn: sqlite3.Connection) -> None:
    current = int(
        conn.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()[0]
    )

    require_supported_schema(current)
    # Fast path: already up-to-date — no writes, no file I/O, no lock contention.
    if current == EXPECTED_SCHEMA_VERSION:
        return

    # Migrations that rebuild a table with inbound foreign keys (e.g. widening a
    # CHECK on a parent like raw_evidence) must run with FK enforcement OFF — with
    # it ON, DROP TABLE on the parent performs an implicit cascading DELETE that
    # wipes child rows. PRAGMA foreign_keys is a no-op inside a transaction, so it
    # cannot live in the migration .sql; toggle it here, around the loop, while we
    # are in autocommit. Connections normally run FK ON (connection.py); restore it.
    fk_was_on = bool(conn.execute("PRAGMA foreign_keys").fetchone()[0])
    if fk_was_on:
        conn.execute("PRAGMA foreign_keys = OFF")
    try:
        if 23 <= current < 28:
            current = _reconcile_swarm_prototype(conn)
        _apply_pending(conn, current)
    finally:
        if fk_was_on:
            conn.execute("PRAGMA foreign_keys = ON")


def _reconcile_swarm_prototype(conn: sqlite3.Connection) -> int:
    """Prototype 23-25 branched from 22 and reused release migration numbers.

    Keep classification, table replacement, data copy and version change in
    one transaction. A failed conversion must leave the prototype usable.
    """
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        version = read_schema_version(conn)
        require_supported_schema(version)
        if version is None:
            raise RuntimeError("Missing schema version during upgrade")
        if version >= 28:  # Another writer completed the upgrade.
            return version
        objects = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
        if not objects.intersection({"claim_reports", "swarm_observations"}):
            return version

        # Only convert known prototypes. Never guess which parts of a mixed
        # schema have already been applied or discard unfamiliar columns.
        reports = ["event_id", "report_id", "origin_id", "kind", "outcome", "recorded_at"]
        observations = []
        if version >= 24:
            reports.append("source_evidence_id")
            observations = ["scope", "node", "origin_id", "source_evidence_id", "passed", "pythonpath_src"]
        if version == 25:
            reports.append("method_id")
            observations.append("method_id")
        if (version not in (23, 24, 25)
                or objects.intersection({"idx_raw_evidence_occurrence", "evidence_merge_receipts",
                                         "session_decay_receipts", "projection_events_insert"})
                or [r[1] for r in conn.execute("PRAGMA table_info(claim_reports)")] != reports
                or [r[1] for r in conn.execute("PRAGMA table_info(swarm_observations)")] != observations):
            raise RuntimeError("Unrecognized swarm schema. Restore a pre-upgrade backup before retrying.")

        conn.execute("ALTER TABLE claim_reports RENAME TO prototype_reports")
        if observations:
            conn.execute("ALTER TABLE swarm_observations RENAME TO prototype_observations")
            conn.execute("DROP INDEX idx_report_source")
            conn.execute("DROP INDEX idx_swarm_source")
        for number in range(23, 29):
            path, = _MIGRATIONS_DIR.glob(f"{number:03d}_*.sql")
            _execute_migration_sql(conn, path.read_text(encoding="utf-8"))

        # Columns come only from the fixed lists above. Unrecorded methods
        # and source references stay NULL and cannot gain verification credit.
        fields = ", ".join(reports)
        conn.execute(f"INSERT INTO claim_reports ({fields}) SELECT {fields} FROM prototype_reports")
        conn.execute("DROP TABLE prototype_reports")
        if observations:
            fields = ", ".join(observations)
            conn.execute(f"INSERT INTO swarm_observations ({fields}) SELECT {fields} FROM prototype_observations")
            conn.execute("DROP TABLE prototype_observations")
        if conn.execute("PRAGMA foreign_key_check").fetchone():
            raise RuntimeError("Swarm upgrade failed foreign key validation")
        conn.execute("UPDATE meta SET value = '28' WHERE key = 'schema_version'")
        return 28


def _apply_pending(conn: sqlite3.Connection, current: int) -> None:
    for migration_file in sorted(_MIGRATIONS_DIR.glob("*.sql")):
        version = int(migration_file.stem.split("_")[0])
        if version <= current:
            continue

        sql = migration_file.read_text(encoding="utf-8")
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            # A competing process may have upgraded the store since the
            # initial read. Recheck with the write lock held. Table rebuilds
            # can succeed when repeated, so a DDL error is no race detector.
            current = int(conn.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'"
            ).fetchone()[0])
            require_supported_schema(current)
            if version <= current:
                continue
            _execute_migration_sql(conn, sql)
            conn.execute(
                "UPDATE meta SET value = ? WHERE key = 'schema_version'",
                (str(version),),
            )


def _execute_migration_sql(conn: sqlite3.Connection, sql: str) -> None:
    """Execute statements inside the caller's transaction.

    executescript would commit the transaction before running the script.
    SQLite's statement parser handles quoted semicolons and trigger bodies.
    """
    fragments = sql.split(";")
    statement = ""
    for fragment in fragments[:-1]:
        statement += fragment + ";"
        if sqlite3.complete_statement(statement):
            conn.execute(statement)
            statement = ""
    statement += fragments[-1]
    if statement.strip():
        conn.execute(statement)


def _read_projection_version(conn: sqlite3.Connection) -> int | None:
    row = conn.execute("SELECT value FROM meta WHERE key = 'projection_version'").fetchone()
    return int(row[0]) if row else None


def _check_projection_version(conn: sqlite3.Connection) -> None:
    if _read_projection_version(conn) == EXPECTED_PROJECTION_VERSION:
        return

    # Projection schema changed — wipe cached projections and rebuild from events.
    _reset_all_projections(conn)
    conn.execute(
        "UPDATE meta SET value = ? WHERE key = 'projection_version'",
        (str(EXPECTED_PROJECTION_VERSION),),
    )
    conn.commit()


def _reset_all_projections(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM state_projections")
    conn.commit()
