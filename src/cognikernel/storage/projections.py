from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from cognikernel.model import Verification, is_worker_proposal
from cognikernel.storage.reports import verifications
from cognikernel.storage.sections import (
    COMPONENT_TYPES as _COMPONENT_TYPES,
    DECISION_TYPES as _DECISION_TYPES,
    GRAVEYARD_TYPES as _GRAVEYARD_TYPES,
    HARD_TYPES as _HARD_TYPES,
    THREAD_TYPES as _THREAD_TYPES,
)
from cognikernel.utils.paths import canonicalize_path, is_bare_basename

_PROJECTION_FORMAT = "3"


@dataclass
class Projection:
    project_id: str
    built_at: int
    event_id_high_water: int
    hard_constraints: list[dict[str, Any]] = field(default_factory=list)
    ranked_decisions: list[dict[str, Any]] = field(default_factory=list)
    component_map: dict[str, Any] = field(default_factory=dict)
    graveyard: list[dict[str, Any]] = field(default_factory=list)
    active_threads: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    claim_review: str = ""  # derived for a checkout at delivery time


# ── reads ────────────────────────────────────────────────────────────────────

def load_projection(conn: sqlite3.Connection, project_id: str) -> Projection | None:
    row = conn.execute(
        "SELECT * FROM state_projections WHERE project_id = ?",
        (project_id,),
    ).fetchone()
    return _row_to_projection(row) if row else None


def needs_rebuild(conn: sqlite3.Connection, project_id: str) -> bool:
    """Return True when the project has no valid saved projection."""
    return _fresh_projection_row(conn, project_id) is None


def _fresh_projection_row(conn: sqlite3.Connection, project_id: str) -> sqlite3.Row | None:
    return conn.execute(
        """
        SELECT p.* FROM state_projections p
        WHERE p.project_id = ? AND EXISTS (
            SELECT 1 FROM meta WHERE key='projection_format:' || p.project_id AND value=?
        ) AND p.event_id_high_water = (
            SELECT COALESCE(MAX(id), 0) FROM events WHERE project_id = p.project_id
        )
        """,
        (project_id, _PROJECTION_FORMAT),
    ).fetchone()


# ── writes ───────────────────────────────────────────────────────────────────

def save_projection(conn: sqlite3.Connection, projection: Projection, *, commit: bool = True) -> None:
    conn.execute(
        """
        INSERT INTO state_projections
            (project_id, built_at, event_id_high_water,
             hard_constraints, ranked_decisions, component_map,
             graveyard, active_threads, summary)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(project_id) DO UPDATE SET
            built_at            = excluded.built_at,
            event_id_high_water = excluded.event_id_high_water,
            hard_constraints    = excluded.hard_constraints,
            ranked_decisions    = excluded.ranked_decisions,
            component_map       = excluded.component_map,
            graveyard           = excluded.graveyard,
            active_threads      = excluded.active_threads,
            summary             = excluded.summary
        """,
        (
            projection.project_id,
            projection.built_at,
            projection.event_id_high_water,
            json.dumps(projection.hard_constraints, sort_keys=True, separators=(",", ":")),
            json.dumps(projection.ranked_decisions, sort_keys=True, separators=(",", ":")),
            json.dumps(projection.component_map, sort_keys=True, separators=(",", ":")),
            json.dumps(projection.graveyard, sort_keys=True, separators=(",", ":")),
            json.dumps(projection.active_threads, sort_keys=True, separators=(",", ":")),
            projection.summary,
        ),
    )
    conn.execute(
        "INSERT INTO meta(key,value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (f"projection_format:{projection.project_id}", _PROJECTION_FORMAT),
    )
    if commit:
        conn.commit()


def invalidate_projection(conn: sqlite3.Connection, project_id: str) -> None:
    """Force a full rebuild on the next load by resetting the high-water mark.

    The sentinel also forces a rebuild when the event table is empty.
    """
    conn.execute(
        "UPDATE state_projections SET event_id_high_water = -1 WHERE project_id = ?",
        (project_id,),
    )
    conn.commit()


def rebuild_projection(conn: sqlite3.Connection, project_id: str) -> Projection:
    """Build a fresh Projection from all active events and persist it."""
    from cognikernel.extraction.decision_key import backfill_keys
    from cognikernel.storage.events import get_events_for_projection

    with conn:
        # Keep the inputs, watermark, and saved view in the same transaction.
        # A concurrent writer commits after this save and invalidates it.
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        try:
            backfill_keys(conn, project_id, commit=False)
        except Exception:
            if not conn.in_transaction:
                raise
        high_water = conn.execute(
            "SELECT COALESCE(MAX(id), 0) FROM events WHERE project_id = ?", (project_id,),
        ).fetchone()[0]
        events = get_events_for_projection(conn, project_id, after_id=0)
        projection = build_projection(conn, project_id, events)
        projection.event_id_high_water = high_water
        save_projection(conn, projection, commit=False)
    return projection


def build_projection(
    conn: sqlite3.Connection,
    project_id: str,
    events: list,
    built_at: int | None = None,
    *,
    explain_weights: bool = False,
) -> Projection:
    """Route, consolidate and weight `events` into a Projection. Writes nothing.

    rebuild_projection feeds it the live events and saves the result. The as-of
    view (S5 T-503) feeds it the claims live at a past time, and must neither
    overwrite the stored projection nor backfill decision keys — so both of
    those stay in rebuild_projection.

    `explain_weights` attaches each rec's weight factors and their inputs as
    rec["weight_factors"] for `cognikernel why`. Off by default, so a saved
    projection is unchanged.
    """
    hard_constraints: list[dict[str, Any]] = []
    ranked_decisions: list[dict[str, Any]] = []
    component_map: dict[str, dict[str, Any]] = {}
    graveyard: list[dict[str, Any]] = []
    active_threads: list[dict[str, Any]] = []
    worker_evidence = {
        row[0] for row in conn.execute(
            "SELECT id FROM raw_evidence WHERE project_id=? AND json_extract(metadata,'$.swarm_parent') IS NOT NULL",
            (project_id,),
        )
    }
    parent_events = []

    for event in events:
        rec: dict[str, Any] = {
            "id": event.id,
            "event_type": event.event_type,
            "weight": event.weight,
            "mention_count": event.mention_count,
            "session_id": event.session_id,
            "content_hash": event.content_hash,
            "payload": event.payload,
            "created_at": event.created_at,
            "decision_key": event.decision_key,
        }
        if is_worker_proposal(event.payload) or event.evidence_id in worker_evidence:
            rec["worker_proposal"] = True
            rec["captured_at_sha"] = event.captured_at_sha
        else:
            parent_events.append(event)
        if event.event_type in _HARD_TYPES:
            hard_constraints.append(rec)
        elif event.event_type in _GRAVEYARD_TYPES:
            graveyard.append(rec)
        elif event.event_type in _COMPONENT_TYPES:
            if rec.get("worker_proposal"):
                continue  # Delegated workers cannot replace the established component map.
            # C2: canonicalize and drop bare-basename noise. Two events with
            # different separator styles or trailing slashes now collapse to
            # one key; an event whose path is just `env.py` (no directory)
            # is dropped — `alembic/env.py` is the authoritative version.
            raw_path = event.payload.get("path", "")
            canonical = canonicalize_path(raw_path)
            if not canonical or is_bare_basename(canonical):
                continue
            # Mirror the canonical path into the rec payload so callers
            # downstream see the normalized form.
            rec["payload"] = {**rec["payload"], "path": canonical}
            # Lossless collapse. The latest event (highest id — events arrive
            # id-ASC) is the representative status for display, but two
            # quantities accumulate across every event folding into this path:
            #   - mention_count sums, so hot-file tallies match the historical
            #     raw-event aggregation render performed;
            #   - weight takes the max, so greedy's per-path selection (which
            #     historically kept the highest-weight event) is unchanged and
            #     no event gets dropped from the budget by the collapse.
            prior = component_map.get(canonical)
            if prior is not None:
                rec["mention_count"] = prior["mention_count"] + rec["mention_count"]
                rec["weight"] = max(prior["weight"], rec["weight"])
            component_map[canonical] = rec
        elif event.event_type in _DECISION_TYPES:
            ranked_decisions.append(rec)
        elif event.event_type in _THREAD_TYPES:
            active_threads.append(rec)

    # J2.3 + J3.1: golden-record consolidation across the choice family —
    # jointly over hard constraints and decisions (a newer DECISION can be the
    # current value of an older CONSTRAINT's axis), then re-bucketed by the
    # canonical's own type so each renders in its natural section.
    # Read-time only; keyless recs pass through untouched.
    from cognikernel.storage.consolidate import consolidate_by_key

    choices = hard_constraints + ranked_decisions
    choice = consolidate_by_key([r for r in choices if not r.get("worker_proposal")])
    choice.extend(r for r in choices if r.get("worker_proposal"))
    # Attach after consolidation. Checks for an older value of the same
    # decision key must never transfer to its replacement.
    by_id = verifications(conn, project_id, at_ms=built_at)
    for rec in choice + graveyard:
        if rec["id"] in by_id:
            rec["verification"] = asdict(by_id[rec["id"]])
    hard_constraints = [r for r in choice if r["event_type"] in _HARD_TYPES]
    ranked_decisions = [r for r in choice if r["event_type"] not in _HARD_TYPES]

    # Unit 3: recompute each rec's weight via the full composite model
    # (base × recency × repetition × centrality × activity × type) before
    # ranking. This is the single place the live ranking is computed.
    _apply_composite_weights(
        conn,
        project_id,
        parent_events,
        [hard_constraints, ranked_decisions, graveyard,
         active_threads, list(component_map.values())],
        explain=explain_weights,
    )

    ranked_decisions.sort(key=lambda r: r["weight"], reverse=True)

    high_water = max((e.id for e in events if e.id is not None), default=0)

    projection = Projection(
        project_id=project_id,
        built_at=built_at if built_at is not None else int(time.time() * 1000),
        event_id_high_water=high_water,
        hard_constraints=hard_constraints,
        ranked_decisions=ranked_decisions,
        component_map=component_map,
        graveyard=graveyard,
        active_threads=active_threads,
        summary="",
    )
    return projection


def load_or_rebuild(conn: sqlite3.Connection, project_id: str) -> Projection:
    """Return the current projection, rebuilding from events if stale or missing."""
    row = _fresh_projection_row(conn, project_id)
    if row is None:
        return rebuild_projection(conn, project_id)
    return _row_to_projection(row)


def projection_to_events(proj: Projection):
    """Flatten a Projection's buckets back into a list of active Event objects.

    The render path consumes the projection as its event source (so partition
    routing + component collapse live in exactly one place — rebuild_projection)
    but still runs greedy budget selection + render-time partitioning on a flat
    list. Events are returned id-ascending to match the historical
    `get_events_for_projection` ordering, preserving render byte-parity.

    Only active events are present in a Projection, so archived/superseded are
    left at their Event defaults (False / None).
    """
    from cognikernel.storage.events import Event

    out: list[Event] = []
    buckets = (
        proj.hard_constraints,
        proj.ranked_decisions,
        proj.graveyard,
        proj.active_threads,
        list(proj.component_map.values()),
    )
    for bucket in buckets:
        for r in bucket:
            out.append(
                Event(
                    project_id=proj.project_id,
                    session_id=r.get("session_id", ""),
                    event_type=r["event_type"],
                    payload=r["payload"],
                    content_hash=r["content_hash"],
                    weight=r["weight"],
                    mention_count=r.get("mention_count", 1),
                    decision_key=r.get("decision_key"),
                    captured_at_sha=r.get("captured_at_sha"),
                    verification=Verification(**r.get("verification", {})),
                    id=r.get("id"),
                )
            )
    out.sort(key=lambda e: (e.id if e.id is not None else 0))
    return out


# ── internals ────────────────────────────────────────────────────────────────

def _apply_composite_weights(
    conn: sqlite3.Connection,
    project_id: str,
    events: list,
    bucket_lists: list[list[dict[str, Any]]],
    explain: bool = False,
) -> None:
    """Rewrite each rec's ``weight`` in place using the composite model.

    Revives ``compression.weights.compute_weight`` — the full
    base × recency × repetition × centrality × activity × type formula that
    until now was implemented and unit-tested but never called in production.

    Two signals are derived here rather than stored:
      - recency: a session ordinal (1..N by first-seen order in this rebuild).
        No schema change — `events` arrive id-ascending so first-seen order is
        a stable monotonic session index. `last_mentioned_session` is the
        ordinal of the event's session.
      - centrality: PageRank over the symbol import graph (local edges only).
    """
    from cognikernel.compression.centrality import compute_file_centrality
    from cognikernel.compression.weights import compute_weight, weight_factors
    from cognikernel.quality.detectors import quality_demotes
    from cognikernel.storage.events import Event

    # Session ordinals — 1..N by first appearance (events are id-ascending).
    # Caller excludes workers so they cannot advance the parent session clock.
    session_ord: dict[str, int] = {}
    for e in events:
        if e.session_id not in session_ord:
            session_ord[e.session_id] = len(session_ord) + 1
    current_session = len(session_ord)

    # PageRank centrality over the local import graph (lazy import avoids a
    # storage→symbols module-load cycle).
    import_graph: dict[str, list[str]] = {}
    try:
        from cognikernel.symbols.store import load_symbol_edges
        for edge in load_symbol_edges(conn, project_id):
            import_graph.setdefault(edge.from_path, []).append(edge.to_path)
    except Exception:
        import_graph = {}
    centrality_map = compute_file_centrality(import_graph) if import_graph else {}

    # Activity status per canonical component path (from the component recs).
    activity_map: dict[str, dict[str, Any]] = {}
    for bucket in bucket_lists:
        for rec in bucket:
            if rec["event_type"] == "COMPONENT_STATUS":
                path = rec["payload"].get("path", "")
                if path:
                    activity_map[path] = {"status": rec["payload"].get("status", "unknown")}

    for bucket in bucket_lists:
        for rec in bucket:
            payload = rec["payload"]
            if rec["event_type"] == "COMPONENT_STATUS":
                affected = [payload["path"]] if payload.get("path") else []
            else:
                affected = list(payload.get("affected_files", []))
            ev = Event(
                project_id=project_id,
                session_id=rec.get("session_id", ""),
                event_type=rec["event_type"],
                payload={**payload, "affected_files": affected},
                content_hash=rec["content_hash"],
                weight=rec["weight"],
                mention_count=rec.get("mention_count", 1),
                verification=Verification(**rec.get("verification", {})),
                last_mentioned_session=(current_session if rec.get("worker_proposal")
                                        else session_ord.get(rec.get("session_id", ""), 0)),
            )
            if explain:
                rec["weight_factors"] = {
                    "factors": weight_factors(ev, activity_map, centrality_map, current_session),
                    "quality_demotes": quality_demotes(ev.payload),
                    "sessions_ago": max(0, current_session - ev.last_mentioned_session),
                    "mention_count": ev.mention_count,
                    "affected_files": affected,
                }
            rec["weight"] = compute_weight(ev, activity_map, centrality_map, current_session)


def _row_to_projection(row: sqlite3.Row) -> Projection:
    return Projection(
        project_id=row["project_id"],
        built_at=row["built_at"],
        event_id_high_water=row["event_id_high_water"],
        hard_constraints=json.loads(row["hard_constraints"]),
        ranked_decisions=json.loads(row["ranked_decisions"]),
        component_map=json.loads(row["component_map"]),
        graveyard=json.loads(row["graveyard"]),
        active_threads=json.loads(row["active_threads"]),
        summary=row["summary"],
    )
