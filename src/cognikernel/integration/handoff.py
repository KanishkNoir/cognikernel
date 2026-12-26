"""Readiness of recorded project captures at the time memory is read."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from cognikernel.config import Config

HANDOFF_INCOMPLETE = "[CogniKernel handoff incomplete]"

_BLOCKERS = {
    "failed": "capture(s) failed",
    "committed_unacknowledged": "capture(s) merged and await final acknowledgement",
    "pending": "capture(s) await processing",
    "excluded": "capture(s) were excluded by policy",
    "missing_coverage": "capture(s) lack a complete processing record",
}


@dataclass(frozen=True)
class HandoffStatus:
    counts: dict[str, int]
    projection: str
    excluded_sources: tuple[str, ...]

    @property
    def status(self) -> str:
        for state in _BLOCKERS:
            if self.counts.get(state):
                return state
        if not self.counts:
            return "missing_coverage"
        if self.projection in ("missing", "stale"):
            return "projection_incomplete"
        return "ready"

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "counts": self.counts,
            "projection": self.projection,
            "excluded_sources": list(self.excluded_sources),
        }

    def notice(self) -> str:
        reasons = [f"{self.counts[state]} {label}" for state, label in _BLOCKERS.items() if self.counts.get(state)]
        if not self.counts:
            reasons.append("no transcript captures are recorded for this project")
        if self.projection in ("missing", "stale"):
            reasons.append(f"the saved projection is {self.projection}")
        if not reasons:
            return ""
        return f"{HANDOFF_INCOMPLETE} {', '.join(reasons)}. Prior memory may be stale or incomplete."


def read_handoff(
    conn: sqlite3.Connection, project_id: str, config: Config, *, check_projection: bool = True,
) -> HandoffStatus:
    """Check each recorded transcript. Call inside the memory read transaction.

    One statement observes evidence, jobs, receipts, acks and projection together.
    Ready covers recorded captures only. This cannot observe events a host never
    dispatched, and opted-out capture routes are reported separately.
    """
    rows = conn.execute(
        """
        WITH captures AS (
            SELECT CASE
                       WHEN r.evidence_id IS NOT NULL AND j.state = 'completed'
                            AND a.job_id IS NOT NULL THEN 'ready'
                       WHEN r.evidence_id IS NOT NULL THEN 'committed_unacknowledged'
                       WHEN j.state IN ('queued','claimed','running','partial','retryable_failure') THEN 'pending'
                       WHEN j.state = 'dead_lettered' THEN 'failed'
                       WHEN j.state = 'skipped_policy' THEN 'excluded'
                       ELSE 'missing_coverage'
                   END AS status
            FROM raw_evidence AS e
            LEFT JOIN evidence_merge_receipts AS r ON r.evidence_id = e.id
            LEFT JOIN extraction_jobs AS j
              ON j.project_id = e.project_id
             AND j.session_id = e.session_id
             AND j.evidence_id = e.id
             AND j.job_category = 'extract.transcript'
            LEFT JOIN extraction_job_acks AS a ON a.job_id = j.id AND a.stage = 'COMPLETED'
            WHERE e.project_id = :project
              AND e.source_type IN ('transcript','jsonl_transcript','codex_rollout')
        )
        SELECT status, COUNT(*) FROM captures GROUP BY status
        UNION ALL
        SELECT CASE
                   WHEN NOT :check_projection THEN 'not_used'
                   WHEN p.project_id IS NULL THEN 'missing'
                   WHEN p.event_id_high_water = (
                       SELECT COALESCE(MAX(id), 0) FROM events WHERE project_id = :project
                   ) THEN 'current'
                   ELSE 'stale'
               END, NULL
        FROM (SELECT 1) LEFT JOIN state_projections AS p ON p.project_id = :project
        """,
        {"project": project_id, "check_projection": check_projection},
    )
    counts = {}
    projection = "not_used"
    for state, count in rows:
        if count is None:
            projection = state
        else:
            counts[state] = count
    excluded_sources = tuple(
        name for name, enabled in (
            ("codex_rollout", config.codex_sync_enabled),
            ("subagent_transcripts", config.capture_subagents),
        ) if not enabled
    )
    return HandoffStatus(counts, projection, excluded_sources)
