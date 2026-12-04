"""Storage-side weight decay and archival.

Distinct from compression-time hyperbolic recency (Stage 3):
  - Compression recency: computed on read, never writes to DB, used for ranking
  - Storage decay: writes weight × 0.92 to DB each session-end, enables archive

CONSTRAINT_HARD and APPROACH_ABANDONED_DO_NOT_RETRY are never archived —
they represent permanent architectural commitments.

A durable receipt records each session that has applied decay for the project.
"""
from __future__ import annotations

import sqlite3
import time

# Single source of truth for the archive floor is storage.events; re-exported
# here for the existing `from cognikernel.delta.decay import ARCHIVE_THRESHOLD`
# callers.
from cognikernel.storage.events import ARCHIVE_THRESHOLD  # noqa: F401  (re-export)

DECAY_FACTOR: float = 0.92

_PROTECTED_FROM_ARCHIVE: frozenset[str] = frozenset({
    "CONSTRAINT_HARD",
    "APPROACH_ABANDONED_DO_NOT_RETRY",
})

def apply_decay_pass(
    conn: sqlite3.Connection,
    project_id: str,
    current_session_id: str,
) -> int:
    """Record the receipt, decay weights and archive in the caller's transaction."""
    receipt = conn.execute(
        """
        INSERT INTO session_decay_receipts (project_id, session_id) VALUES (?, ?)
        ON CONFLICT (project_id, session_id) DO NOTHING
        """,
        (project_id, current_session_id),
    )
    if receipt.rowcount == 0:
        return 0

    conn.execute(
        """
        UPDATE events
        SET weight = MAX(0.0, weight * ?)
        WHERE project_id = ?
          AND session_id != ?
          AND archived   = 0
        """,
        (DECAY_FACTOR, project_id, current_session_id),
    )

    # Archive only non-protected types that fell below threshold
    protected_placeholders = ",".join("?" * len(_PROTECTED_FROM_ARCHIVE))
    result = conn.execute(
        f"""
        UPDATE events
        SET archived = 1, archived_at = ?
        WHERE project_id = ?
          AND archived   = 0
          AND weight     < ?
          AND event_type NOT IN ({protected_placeholders})
        """,
        (int(time.time() * 1000), project_id, ARCHIVE_THRESHOLD, *_PROTECTED_FROM_ARCHIVE),
    )
    return result.rowcount
