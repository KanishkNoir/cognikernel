from __future__ import annotations

import sqlite3
import time
import uuid
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass


VALID_FAILURE_CLASSES = frozenset({
    "TRANSIENT",
    "POISON_INPUT",
    "SCHEMA_MISMATCH",
    "EXTRACTOR_BUG",
    "IO_MISSING",
    "TIMEOUT",
})

NON_RETRYABLE_FAILURE_CLASSES = frozenset({
    "POISON_INPUT",
    "SCHEMA_MISMATCH",
})

WORKER_STALE_AFTER_MS = 10 * 60 * 1000
# Only process_jobs uses this prefix, while holding the project's drain lock.
DRAIN_CLAIMANT_PREFIX = "drain-"

# States from which no further transition is legal except via the explicit
# replay_dead_letter() escape hatch. Plan §6.2 invariant: "State transitions
# are monotone (no `dead_lettered → running`)."
TERMINAL_STATES = frozenset({
    "completed",
    "dead_lettered",
    "skipped_policy",
    "superseded_job",
})


@dataclass(frozen=True)
class ExtractionJob:
    id: int
    project_id: str
    session_id: str
    evidence_id: int
    trace_id: str
    job_category: str
    stage: str
    state: str
    failure_class: str | None
    last_error: str | None
    claimed_by: str | None
    claimed_at: int | None
    attempts: int
    max_attempts: int
    soft_timeout_ms: int
    hard_timeout_ms: int
    created_at: int
    updated_at: int


def enqueue_extraction(
    conn: sqlite3.Connection,
    project_id: str,
    session_id: str,
    evidence_id: int,
    job_category: str,
    trace_id: str | None = None,
    max_attempts: int = 3,
    soft_timeout_ms: int = 60_000,
    hard_timeout_ms: int = 120_000,
    *,
    commit: bool = True,
) -> int:
    """Enqueue once per job key. Pass commit=False to commit with its evidence."""
    now = _now_ms()
    trace = trace_id or str(uuid.uuid7() if hasattr(uuid, "uuid7") else uuid.uuid4())
    conn.execute(
        """
        INSERT OR IGNORE INTO extraction_jobs
            (project_id, session_id, evidence_id, trace_id, job_category,
             stage, state, attempts, max_attempts, soft_timeout_ms,
             hard_timeout_ms, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, 'OBSERVED', 'queued', 0, ?, ?, ?, ?, ?)
        """,
        (
            project_id,
            session_id,
            evidence_id,
            trace,
            job_category,
            max_attempts,
            soft_timeout_ms,
            hard_timeout_ms,
            now,
            now,
        ),
    )
    row = conn.execute(
        """
        SELECT id FROM extraction_jobs
        WHERE project_id=? AND session_id=? AND evidence_id=? AND job_category=?
        """,
        (project_id, session_id, evidence_id, job_category),
    ).fetchone()
    if commit:
        conn.commit()
    return row["id"]


def claim_next_job(
    conn: sqlite3.Connection,
    job_category: str,
    claimant: str,
    now_ms: int | None = None,
    *,
    project_id: str | None = None,
) -> ExtractionJob | None:
    """Claim the oldest queued job for `job_category`. Returns None if none available.

    Uses optimistic concurrency: the UPDATE includes `AND state IN (...)` so that
    if two workers race on the same row, only the first commit succeeds (rowcount=1)
    and the second sees rowcount=0 and retries. Safe under concurrent SQLite writers.
    """
    now = now_ms if now_ms is not None else _now_ms()
    with conn:
        row = conn.execute(
            """
            SELECT * FROM extraction_jobs
            WHERE job_category = ?
              AND state IN ('queued', 'retryable_failure')
              AND (? IS NULL OR project_id=?)
            ORDER BY updated_at ASC, id ASC
            LIMIT 1
            """,
            (job_category, project_id, project_id),
        ).fetchone()
        if row is None:
            return None
        result = conn.execute(
            """
            UPDATE extraction_jobs
            SET state='claimed', claimed_by=?, claimed_at=?, updated_at=?
            WHERE id=? AND state IN ('queued', 'retryable_failure')
            """,
            (claimant, now, now, row["id"]),
        )
        if result.rowcount == 0:
            # Another worker claimed it between our SELECT and UPDATE — skip.
            return None
    return get_job(conn, row["id"])


def ack_stage(
    conn: sqlite3.Connection,
    job_id: int,
    stage: str,
    output_ref: str | None = None,
    now_ms: int | None = None,
    *,
    claimant: str | None = None,
    commit: bool = True,
) -> None:
    now = now_ms if now_ms is not None else _now_ms()
    state = "completed" if stage == "COMPLETED" else "running"
    with conn if commit else nullcontext():
        row = conn.execute(
            "SELECT state FROM extraction_jobs WHERE id=?",
            (job_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown extraction job {job_id}")
        if row["state"] in TERMINAL_STATES:
            raise ValueError(
                f"Cannot ack stage {stage!r} on extraction job {job_id} "
                f"in terminal state {row['state']!r} — use replay_dead_letter "
                f"to revive a dead-lettered job."
            )
        conn.execute(
            """
            INSERT OR IGNORE INTO extraction_job_acks
                (job_id, stage, completed_at, output_ref)
            VALUES (?, ?, ?, ?)
            """,
            (job_id, stage, now, output_ref),
        )
        conn.execute(
            """
            UPDATE extraction_jobs
            SET stage=?, state=?, updated_at=?,
                claimed_by=COALESCE(?, claimed_by),
                claimed_at=CASE WHEN ? IS NULL THEN claimed_at ELSE ? END
            WHERE id=?
            """,
            (stage, state, now, claimant, claimant, now, job_id),
        )


def fail_job(
    conn: sqlite3.Connection,
    job_id: int,
    failure_class: str,
    error_message: str,
    now_ms: int | None = None,
) -> None:
    if failure_class not in VALID_FAILURE_CLASSES:
        raise ValueError(f"Unknown failure_class {failure_class!r}")
    now = now_ms if now_ms is not None else _now_ms()
    row = conn.execute(
        "SELECT attempts, max_attempts, state FROM extraction_jobs WHERE id=?",
        (job_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"Unknown extraction job {job_id}")
    if row["state"] in TERMINAL_STATES:
        raise ValueError(
            f"Cannot fail extraction job {job_id} in terminal state "
            f"{row['state']!r}."
        )
    attempts = int(row["attempts"]) + 1
    state = (
        "dead_lettered"
        if failure_class in NON_RETRYABLE_FAILURE_CLASSES or attempts >= row["max_attempts"]
        else "retryable_failure"
    )
    conn.execute(
        """
        UPDATE extraction_jobs
        SET state=?, failure_class=?, last_error=?, attempts=?,
            claimed_by=NULL, claimed_at=NULL, updated_at=?
        WHERE id=?
        """,
        (state, failure_class, error_message, attempts, now, job_id),
    )
    conn.commit()


def job_recovery_state(
    row: sqlite3.Row,
    pid_alive: Callable[[int], bool] | None,
    cutoff: int | None,
    *,
    owns_drain: bool = False,
) -> str | None:
    """Choose the recovery state based on the evidence of ownership."""
    state = row["state"]
    if state not in ("claimed", "running"):
        return None
    claimant = row["claimed_by"] or ""
    if claimant.startswith(DRAIN_CLAIMANT_PREFIX):
        # Holding the drain lock proves every existing drain claim is abandoned.
        return "queued" if owns_drain else None

    prefix, _, pid_text = claimant.partition("-")
    if prefix in ("worker", "inline"):
        try:
            pid = int(pid_text)
        except ValueError:
            pid = 0
        if 0 < pid <= 0x7FFFFFFF:
            return "queued" if pid_alive is not None and not pid_alive(pid) else None

    updated = row["claimed_at"] if state == "claimed" else row["updated_at"]
    if cutoff is None or updated is None or updated >= cutoff:
        return None
    return "queued" if state == "claimed" else "dead_lettered"


def _recover_jobs(
    conn: sqlite3.Connection,
    rows: list[sqlite3.Row],
    now: int,
    cutoff: int | None,
    pid_alive: Callable[[int], bool] | None = None,
    *,
    owns_drain: bool = False,
) -> int:
    updates = []
    for row in rows:
        state = job_recovery_state(row, pid_alive, cutoff, owns_drain=owns_drain)
        if state is not None:
            updates.append((
                state, now, state, state, row["id"], row["state"],
                row["claimed_by"], row["claimed_at"], row["updated_at"],
            ))
    if not updates:
        return 0
    with conn:
        result = conn.executemany(
            """
            UPDATE extraction_jobs
            SET state=?, claimed_by=NULL, claimed_at=NULL, updated_at=?,
                failure_class=CASE WHEN ?='dead_lettered' THEN 'TIMEOUT' ELSE failure_class END,
                last_error=CASE WHEN ?='dead_lettered'
                           THEN 'running job exceeded the recovery grace period without a known owner'
                           ELSE last_error END
            WHERE id=? AND state=? AND claimed_by IS ? AND claimed_at IS ? AND updated_at=?
            """,
            updates,
        )
    return result.rowcount


def reclaim_stale_jobs(
    conn: sqlite3.Connection,
    stale_after_ms: int,
    now_ms: int | None = None,
) -> int:
    """Requeue old claims whose owner cannot be identified."""
    now = now_ms if now_ms is not None else _now_ms()
    cutoff = now - stale_after_ms
    rows = conn.execute(
        """
        SELECT id, state, claimed_by, claimed_at, updated_at
        FROM extraction_jobs WHERE state='claimed' AND claimed_at < ?
        """,
        (cutoff,),
    ).fetchall()
    return _recover_jobs(conn, rows, now, cutoff)


def recover_orphaned_jobs(
    conn: sqlite3.Connection,
    pid_alive: Callable[[int], bool],
    *,
    project_id: str | None = None,
    owns_drain: bool = False,
    stale_after_ms: int | None = None,
) -> int:
    """Recover abandoned jobs. Only the lock holder can recover drain claims.

    Legacy worker claims and inline extractions use process liveness. If a
    grace period is supplied, unidentified older claims also become eligible.
    """
    if owns_drain and project_id is None:
        raise ValueError("Drain recovery requires a project ID")
    now = _now_ms()
    cutoff = now - stale_after_ms if stale_after_ms is not None else None
    sql = """
        SELECT id, state, claimed_by, claimed_at, updated_at FROM extraction_jobs
        WHERE state IN ('claimed','running')
    """
    if project_id is not None:
        rows = conn.execute(sql + " AND project_id=?", (project_id,)).fetchall()
    else:
        rows = conn.execute(sql).fetchall()
    return _recover_jobs(conn, rows, now, cutoff, pid_alive, owns_drain=owns_drain)


def recover_stuck_running_jobs(
    conn: sqlite3.Connection,
    stale_after_ms: int = 5 * 60 * 1000,
    now_ms: int | None = None,
) -> int:
    """Dead-letter old running jobs whose owner cannot be identified."""
    now = now_ms if now_ms is not None else _now_ms()
    cutoff = now - stale_after_ms
    rows = conn.execute(
        """
        SELECT id, state, claimed_by, claimed_at, updated_at
        FROM extraction_jobs WHERE state='running' AND updated_at < ?
        """,
        (cutoff,),
    ).fetchall()
    return _recover_jobs(conn, rows, now, cutoff)


def replay_dead_letter(conn: sqlite3.Connection, job_id: int, *, commit: bool = True) -> int:
    conn.execute(
        """
        UPDATE extraction_jobs
        SET state='queued', failure_class=NULL, last_error=NULL, attempts=0,
            claimed_by=NULL, claimed_at=NULL, updated_at=?
        WHERE id=? AND state='dead_lettered'
        """,
        (_now_ms(), job_id),
    )
    if commit:
        conn.commit()
    return job_id


def get_job(conn: sqlite3.Connection, job_id: int) -> ExtractionJob:
    row = conn.execute("SELECT * FROM extraction_jobs WHERE id=?", (job_id,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown extraction job {job_id}")
    return _row_to_job(row)


def list_jobs(
    conn: sqlite3.Connection,
    project_id: str,
    state: str | None = None,
    limit: int = 20,
) -> list[ExtractionJob]:
    if state is None:
        rows = conn.execute(
            """
            SELECT * FROM extraction_jobs
            WHERE project_id=?
            ORDER BY updated_at DESC, id DESC
            LIMIT ?
            """,
            (project_id, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT * FROM extraction_jobs
            WHERE project_id=? AND state=?
            ORDER BY updated_at DESC, id DESC
            LIMIT ?
            """,
            (project_id, state, limit),
        ).fetchall()
    return [_row_to_job(row) for row in rows]


def _row_to_job(row: sqlite3.Row) -> ExtractionJob:
    return ExtractionJob(
        id=row["id"],
        project_id=row["project_id"],
        session_id=row["session_id"],
        evidence_id=row["evidence_id"],
        trace_id=row["trace_id"],
        job_category=row["job_category"],
        stage=row["stage"],
        state=row["state"],
        failure_class=row["failure_class"],
        last_error=row["last_error"],
        claimed_by=row["claimed_by"],
        claimed_at=row["claimed_at"],
        attempts=row["attempts"],
        max_attempts=row["max_attempts"],
        soft_timeout_ms=row["soft_timeout_ms"],
        hard_timeout_ms=row["hard_timeout_ms"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _now_ms() -> int:
    return int(time.time() * 1000)
