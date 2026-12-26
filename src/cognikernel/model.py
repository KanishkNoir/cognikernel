"""Core domain model — the dependency-free event type shared by every layer.

`Event` is the central record every stage produces, ranks, merges, and renders.
It is a pure dataclass with no storage/DB coupling, so it lives in this base
module rather than in `storage.events` (where it used to). Keeping the model
below the layered packages lets compression/delta/extraction/injection type-hint
it without importing "up" into storage — the layering violation the architecture
audit surfaced. `storage.events` re-exports it for backward compatibility, so
existing `from cognikernel.storage.events import Event` call sites are unaffected.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

VALID_EVENT_TYPES: frozenset[str] = frozenset({
    "DECISION",
    "CONSTRAINT_HARD",
    "CONSTRAINT_SOFT",
    "COMPONENT_STATUS",
    "APPROACH_ABANDONED",
    "APPROACH_ABANDONED_DO_NOT_RETRY",
    "THREAD_OPEN",
    "THREAD_CLOSE",
})

CLAIM_TYPES = VALID_EVENT_TYPES - {"COMPONENT_STATUS", "THREAD_OPEN", "THREAD_CLOSE"}


def is_worker_proposal(payload: dict[str, Any]) -> bool:
    """Identify claims from delegated workers, including older test reports."""
    return bool(payload.get("swarm_scope")) or payload.get("provenance") == "worker_test"


@dataclass(frozen=True)
class Verification:
    """Host-reported evidence for one claim, separate from transcript mentions."""

    checks: int = 0  # distinct supporting observation origins
    repeats: int = 0
    unknown: int = 0
    disputes: int = 0
    methods: int = 0  # connected groups of known methods and their origins
    reproductions: int = 0  # additional distinct observations within those groups

    @property
    def unknown_methods(self) -> int:
        return self.checks - self.methods - self.reproductions

    @property
    def status(self) -> str:
        if self.disputes:
            return "disputed"
        if self.methods >= 2:
            return "verified"
        if self.reproductions:
            return "reproduced"
        if self.methods:
            return "checked"
        if self.checks or self.unknown:
            return "unknown"
        return "repeated" if self.repeats else "unknown"

    @property
    def credit(self) -> int:
        # Dissent is a review signal. A majority cannot resolve it.
        return 0 if self.disputes else self.methods

    def label(self) -> str:
        if self.disputes:
            return " [disputed]"
        if self.methods >= 2:
            return f" [verified by {self.methods} independent methods]"
        if self.reproductions:
            return f" [reproduced: {1 + self.reproductions} checks, 1 method]"
        if self.methods:
            return " [checked: 1 method]"
        if self.checks or self.unknown:
            return " [independence unknown]"
        if self.repeats:
            return " [repeated, no independent checks]"
        return ""


@dataclass
class Event:
    project_id: str
    session_id: str
    event_type: str
    payload: dict[str, Any]
    content_hash: str
    evidence_id: int | None = None
    weight: float = 1.0
    mention_count: int = 1
    created_at: int = field(default_factory=lambda: int(time.time() * 1000))
    id: int | None = None
    superseded_by: int | None = None
    archived: bool = False
    last_mentioned_session: int = 0
    # J2: normalized topic axis ("alias default"); None = not derived yet,
    # '' = derivation found no key. Computed at merge time (the single mint
    # choke point) and lazily backfilled for pre-016 rows.
    decision_key: str | None = None
    # T-103 (#13): the commit this claim was captured against, set once at
    # first INSERT from the Stop hook's `git rev-parse HEAD` (via raw_evidence
    # metadata -> session.py -> this field, never re-derived inside storage/
    # delta). None outside a git work tree, on a repo with no commits, or for
    # any pre-021 row -- never backfilled with a guess (021's own migration
    # note: a guessed sha would make future replay confidently wrong rather
    # than honestly bounded).
    captured_at_sha: str | None = None
    # Derived at read time, never accepted from extracted transcript text.
    verification: Verification = field(default_factory=Verification)

    def __post_init__(self) -> None:
        if self.event_type not in VALID_EVENT_TYPES:
            raise ValueError(
                f"Unknown event_type {self.event_type!r}. "
                f"Valid types: {sorted(VALID_EVENT_TYPES)}"
            )
