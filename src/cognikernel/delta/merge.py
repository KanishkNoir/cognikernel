"""Delta merge orchestrator — the session-end bookkeeping step.

Merge operations in one transaction:
  1. Hash-based deduplication (insert-or-update)
  2. Constraint supersession (overlap detection → mark superseded_by)
  3. Component dependency cascade (blocked/abandoned → needs_review)
  4. Weight decay (0.92× for non-current-session events)
  5. Archive (events below 0.05 threshold, excluding protected types)

Event writes invalidate cached projections through storage triggers.

The merge holds a SQLite write transaction through receipt insertion and
all merge effects. The connection context commits on success or rolls
back on exception.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING

from cognikernel.delta.cascade import cascade_component_status
from cognikernel.delta.decay import apply_decay_pass
from cognikernel.delta.merge_diagnostics import MergeTiming
from cognikernel.delta.supersede import (
    apply_supersession,
    find_superseded,
    prepare_cross_encoder_batch,
    supports_cross_encoder,
    supersedes,
)
from cognikernel.embedding.input import embedding_input
from cognikernel.model import CLAIM_TYPES, is_worker_proposal
from cognikernel.quality.gate import admit, apply_verdict
from cognikernel.storage.events import (
    MAX_EVENT_WEIGHT,
    WEIGHT_INCREMENT_ON_DEDUP,
    insert_extraction_failure,
    set_superseded_by,
)
from cognikernel.storage.quality_telemetry import record_verdict

if TYPE_CHECKING:
    from pathlib import Path

    from numpy import ndarray

    from cognikernel.delta.supersede import CrossEncoderBatch
    from cognikernel.storage.events import Event

_log = logging.getLogger("cognikernel.delta")

# Cross-type dedup: when the same concept appears under different event types,
# keep only the highest-priority one.
_DEDUP_GROUP: frozenset[str] = frozenset({
    "APPROACH_ABANDONED_DO_NOT_RETRY",
    "CONSTRAINT_HARD",
    "APPROACH_ABANDONED",
})
_DEDUP_PRIORITY: dict[str, int] = {
    "APPROACH_ABANDONED_DO_NOT_RETRY": 1,  # highest
    "CONSTRAINT_HARD": 2,
    "APPROACH_ABANDONED": 3,               # lowest
}


def _worker_evidence(conn: sqlite3.Connection, project_id: str, evidence_id: int | None):
    if evidence_id is None:
        return None
    return conn.execute(
        "SELECT metadata, source_type FROM raw_evidence WHERE project_id=? AND id=? "
        "AND json_extract(metadata,'$.swarm_parent') IS NOT NULL",
        (project_id, evidence_id),
    ).fetchone()


def _scoped_worker_hash(project_id: str, event_type: str, content_hash: str, evidence) -> tuple[str, str]:
    from cognikernel.storage.reports import swarm_scope
    from cognikernel.utils.hashing import compute_content_hash

    metadata = json.loads(evidence["metadata"])
    scope = swarm_scope(project_id, evidence["source_type"], metadata["swarm_parent"],
                        metadata.get("head_sha"), metadata.get("swarm_cwd"))
    digest = hashlib.sha256(json.dumps((scope, content_hash), ensure_ascii=True).encode()).hexdigest()[:32]
    return scope, compute_content_hash(event_type, digest)


def _legacy_worker_candidate(conn: sqlite3.Connection, event: Event) -> bool:
    if event.payload.get("swarm_scope"):
        return True
    evidence = _worker_evidence(conn, event.project_id, event.evidence_id)
    if evidence is None:
        return is_worker_proposal(event.payload)
    scope, scoped_hash = _scoped_worker_hash(event.project_id, event.event_type, event.content_hash, evidence)
    event.payload["swarm_scope"] = scope
    if event.payload.get("authority") == "user_stated":
        event.payload["authority"] = "assistant_decided"
    event.content_hash = scoped_hash
    return True


def _relocate_worker_retry(conn: sqlite3.Connection, event: Event, original_hash: str) -> None:
    if original_hash == event.content_hash:
        return
    legacy = conn.execute(
        "SELECT id, event_type, evidence_id, payload FROM events WHERE project_id=? AND content_hash=?",
        (event.project_id, original_hash),
    ).fetchone()
    if legacy and legacy["event_type"] == event.event_type and not json.loads(legacy["payload"]).get("swarm_scope"):
        source = _worker_evidence(conn, event.project_id, legacy["evidence_id"])
        if source is not None and _scoped_worker_hash(
            event.project_id, legacy["event_type"], original_hash, source,
        )[1] == event.content_hash:
            # A retry of the same scoped legacy claim must update its existing
            # row. If a scoped row already exists, retain the historical row
            # and let the normal unique-hash path select the scoped canonical.
            conn.execute(
                "UPDATE events SET content_hash=? WHERE id=? AND NOT EXISTS "
                "(SELECT 1 FROM events WHERE project_id=? AND content_hash=?)",
                (event.content_hash, legacy["id"], event.project_id, event.content_hash),
            )

def _corroborated_worker_scope(
    conn: sqlite3.Connection, project_id: str, evidence_id: int | None, revision: str | None,
) -> str | None:
    """Only use a worker scope corroborated by its own raw source and revision."""
    from cognikernel.storage.reports import swarm_scope

    source = _worker_evidence(conn, project_id, evidence_id)
    if source is None:
        return None
    metadata = json.loads(source["metadata"])
    parent = metadata.get("swarm_parent")
    if not parent or metadata.get("head_sha") != revision:
        return None
    return swarm_scope(project_id, source["source_type"], parent, revision, metadata.get("swarm_cwd"))


def _restore_worker_scope(conn: sqlite3.Connection, event: Event, row: sqlite3.Row) -> None:
    """Restore only a scope corroborated by both occurrences and the stored revision."""
    payload = json.loads(row["payload"])
    scope = event.payload.get("swarm_scope")
    if not scope or payload.get("swarm_scope") is not None or row["event_type"] != event.event_type:
        return
    if (row["captured_at_sha"] != event.captured_at_sha
            or _corroborated_worker_scope(conn, event.project_id, event.evidence_id, event.captured_at_sha) != scope
            or _corroborated_worker_scope(conn, event.project_id, row["evidence_id"], row["captured_at_sha"]) != scope):
        return
    payload["swarm_scope"] = scope
    conn.execute("UPDATE events SET payload=? WHERE id=?",
                 (json.dumps(payload, sort_keys=True, separators=(",", ":")), row["id"]))


def merge_event(conn: sqlite3.Connection, event: Event) -> tuple[str, int]:
    """Insert an event or increment its mention_count on hash collision.

    Returns ("inserted", row_id) or ("updated", row_id).
    Commits after the operation — use _insert_or_update() inside transactions.
    """
    candidate = deepcopy(event)
    with conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        outcome, row_id = _insert_or_update(conn, candidate)
    event.__dict__.update(candidate.__dict__)
    return outcome, row_id


def execute_merge(
    conn: sqlite3.Connection,
    session_id: str,
    candidates: list[Event],
    embed_events: bool = False,
    use_cross_encoder: bool = False,
    ground=None,
    *,
    evidence_id: int | None = None,
    evidence_policy: dict | None = None,
    diagnostics_dir: Path | None = None,
) -> dict:
    """Run a merge inside a single transaction.

    Returns a stats dict:
    {inserted, updated, superseded, cascaded, archived, rejected}.
    On failure, the transaction is rolled back and the error written to the
    dead-letter queue (extraction_failures).

    Pass the capture's evidence ID to record an empty merge as processed.
    For existing callers, a nonempty batch can supply the ID on its first event.

    This is the quality gate's admission point. Every production caller —
    session_end, process_jobs, rebuild_from_raw — funnels through here, so it
    is the choke point the gate needs; `ground` optionally supplies a
    GroundingContext for path referential integrity.

    Supersession always runs through `find_superseded`, so the temporal,
    authority, and provenance gates are the baseline regardless of embeddings —
    a lower-trust, newer, or same-transcript event never supersedes. The
    `embed_events` flag (config.embedding_enabled) only toggles the *semantic*
    candidate axis on top of that gated lexical floor. The merge stores
    embeddings for retrieval whenever the model is available.
    """
    stats = {"inserted": 0, "updated": 0, "superseded": 0, "cascaded": 0,
             "archived": 0, "rejected": 0}
    project_id = candidates[0].project_id if candidates else None
    if evidence_id is None and candidates:
        evidence_id = candidates[0].evidence_id
    if not candidates and evidence_id is None:
        return stats
    original_candidates = candidates
    candidates = [deepcopy(event) for event in original_candidates]
    admitted_indices = []

    merge_policy = None
    extractor_version = "cognikernel.v2"
    if evidence_id is not None and evidence_policy is not None:
        merge_policy = {
            "semantic_requested": embed_events,
            "semantic_used": False,
            "cross_encoder": {
                "requested": use_cross_encoder,
                "scored_pairs": 0,
                "unscored_pairs": 0,
            },
        }
        extractor_version = evidence_policy["extractor"]["effective_mode"]

    timing = MergeTiming() if diagnostics_dir is not None else None
    record_reused_pairs = timing.add_reused_pairs if timing is not None else None
    outcome = "failed"
    ended_ns = None
    try:
        prepared_embeddings, prepared_batches = _prepare_merge(
            conn, candidates, ground, evidence_id, use_cross_encoder,
        )
        if timing is not None:
            timing.prepared_pairs = sum(batch.prepared_pair_count() for batch in prepared_batches.values())
        with conn:
            if not conn.in_transaction:
                if timing is not None:
                    timing.acquire_started_ns = time.perf_counter_ns()
                conn.execute("BEGIN IMMEDIATE")
                if timing is not None:
                    timing.acquired_ns = time.perf_counter_ns()
            if evidence_id is not None:
                # The unique insert arbitrates concurrent retries before either
                # can apply effects. The receipt becomes visible at commit.
                receipt = conn.execute(
                    "INSERT INTO evidence_merge_receipts (evidence_id) VALUES (?) "
                    "ON CONFLICT (evidence_id) DO NOTHING",
                    (evidence_id,),
                )
                if receipt.rowcount == 0:
                    outcome = "replayed"
                    _log.info(
                        "merge.skip_replayed_evidence",
                        extra={"session_id": session_id, "evidence_id": evidence_id},
                    )
                    return stats
            for index, event in enumerate(candidates):
                # Quality gate — the real admission choke point. This loop is
                # what session_end, process_jobs and rebuild_from_raw all reach;
                # persist_events has no production callers. Runs before decision
                # keying and echo folding so rejected events skip storage and
                # downgraded events are stored already demoted.
                original_worker_hash = event.content_hash
                worker = _legacy_worker_candidate(conn, event)
                if worker and event.event_type not in CLAIM_TYPES:
                    stats["rejected"] += 1
                    continue
                verdict = admit(event, ground)
                if verdict.rule_id:
                    record_verdict(
                        conn, event.project_id, event.session_id, verdict.rule_id, commit=False
                    )
                if verdict.action == "reject":
                    _log.debug(
                        "merge.gate_rejected",
                        extra={"rule_id": verdict.rule_id, "note": verdict.note},
                    )
                    stats["rejected"] = stats.get("rejected", 0) + 1
                    continue
                apply_verdict(event, verdict)
                admitted_indices.append(index)

                # J2: derive the decision key at the single mint choke point so
                # every extraction path (broad, patterns, co-capture) gets one.
                if event.decision_key is None:
                    from cognikernel.utils.decision_key import derive_decision_key
                    event.decision_key = derive_decision_key(event.payload, event.event_type)
                # Fold matching descriptions with different hashes. A change in
                # wording must reach the normal supersession policy.
                echo_id = _find_echo(conn, event)
                if echo_id is not None:
                    _bump_event(conn, echo_id, event, extractor_version=extractor_version)
                    event.id = echo_id
                    stats["updated"] += 1
                    continue
                outcome, row_id = _insert_or_update(conn, event, extractor_version=extractor_version,
                                                    original_worker_hash=original_worker_hash if worker else None)
                stats[outcome] += 1
                event.id = row_id  # needed by cascade_component_status

                # Always store embeddings when the model is available — recall
                # (rank-and-return, agent judges) benefits from semantic retrieval
                # regardless of whether semantic *supersession* is enabled.
                # The precision failure was about auto-supersession, not retrieval.
                # _store_event_embedding is best-effort and never breaks the merge.
                embedding = _store_event_embedding(conn, row_id, event, prepared_embeddings)
                if is_worker_proposal(event.payload):
                    # Review resolves sibling proposals. Arrival order cannot
                    # retire a claim or propagate worker assertions by cascade.
                    continue
                # Gated supersession is the baseline (temporal + authority +
                # provenance). `embed_events` (config.embedding_enabled) still
                # controls whether the semantic axis fires for auto-supersession.
                # with_reasons=True (T-103 / #13): a single find_superseded call
                # can span more than one matching mechanism (a cross_encoder hit
                # here, a lexical hit there), so group by reason and issue one
                # apply_supersession per group — each old event gets the reason
                # that ACTUALLY matched it, not one label for a mixed batch.
                sup = find_superseded(
                    conn, event, use_embeddings=embed_events,
                    use_cross_encoder=use_cross_encoder, with_reasons=True, policy=merge_policy,
                    query_embedding=embedding,
                    prepared_batch=prepared_batches.pop(index, None),
                    record_reused_pairs=record_reused_pairs,
                )
                if not conn.in_transaction:
                    raise sqlite3.OperationalError("merge transaction ended during supersession")
                by_reason: dict[str, list[int]] = {}
                for sup_id, sup_reason in sup:
                    by_reason.setdefault(sup_reason, []).append(sup_id)
                for sup_reason, sup_ids in by_reason.items():
                    stats["superseded"] += apply_supersession(
                        conn, row_id, sup_ids, reason=sup_reason
                    )
                stats["superseded"] += _cross_type_dedup(conn, row_id, event)

                if event.event_type == "COMPONENT_STATUS":
                    stats["cascaded"] += cascade_component_status(conn, event)

            # Delegated work is part of the parent session. Counting each
            # worker as another session can archive the very policy it checks.
            if candidates and not any(is_worker_proposal(e.payload) for e in candidates):
                stats["archived"] += apply_decay_pass(conn, project_id, session_id)
            if merge_policy is not None:
                conn.execute(
                    "UPDATE evidence_merge_receipts SET policy=? WHERE evidence_id=?",
                    (json.dumps({**evidence_policy, "merge": merge_policy}, sort_keys=True, allow_nan=False),
                     evidence_id),
                )
        outcome = "committed"
        for index in admitted_indices:
            original_candidates[index].__dict__.update(candidates[index].__dict__)

    except Exception as exc:
        if timing is not None:
            ended_ns = time.perf_counter_ns()
        _log.error(
            "merge.transaction_failed",
            extra={"session_id": session_id, "error": str(exc)},
        )
        if project_id is not None:
            try:
                insert_extraction_failure(
                    conn,
                    project_id=project_id,
                    session_id=session_id,
                    stage="delta.merge",
                    error_message=str(exc),
                    raw_input_path="",
                )
            except Exception:
                pass
        raise
    finally:
        if timing is not None and diagnostics_dir is not None:
            timing.append(diagnostics_dir, ended_ns if ended_ns is not None else time.perf_counter_ns(), outcome)

    _log.info("merge.complete", extra={"session_id": session_id, **stats})
    return stats


def _prepare_merge(
    conn: sqlite3.Connection, candidates: list[Event], ground,
    evidence_id: int | None, use_cross_encoder: bool,
) -> tuple[dict[str, ndarray], dict[int, CrossEncoderBatch]]:
    if not candidates or conn.in_transaction:
        return {}, {}
    try:
        if evidence_id is not None and conn.execute(
            "SELECT 1 FROM evidence_merge_receipts WHERE evidence_id = ?", (evidence_id,),
        ).fetchone():
            return {}, {}
        embeddings = _prepare_merge_embeddings(conn, candidates, ground)
    except Exception as exc:
        _log.warning("merge.embedding_preparation_failed", extra={"error_type": type(exc).__name__})
        return {}, {}
    batches: dict[int, CrossEncoderBatch] = {}
    if use_cross_encoder:
        # Preserve the cold path's single advisory query while embeddings load.
        prospective = candidates if embeddings else candidates[:1]
        for index, event in enumerate(prospective):
            batch = _prepare_cross_encoder(conn, event, ground, embeddings)
            if batch is not None:
                batches[index] = batch
    return embeddings, batches


def _prepare_merge_embeddings(
    conn: sqlite3.Connection, candidates: list[Event], ground,
) -> dict[str, ndarray]:
    from cognikernel.embedding.model import embed_text, is_ready

    # Leave cold startup and retries to the existing on-demand path.
    if not is_ready():
        return {}
    embeddings: dict[str, ndarray] = {}
    for event in candidates:
        if admit(event, ground).action == "reject" or _find_echo(conn, event) is not None:
            continue
        text = embedding_input(event.payload, event.event_type)
        if text and text not in embeddings:
            vector = embed_text(text)
            if vector is not None:
                embeddings[text] = vector
    return embeddings


def _prepare_cross_encoder(
    conn: sqlite3.Connection, event: Event, ground, embeddings: dict[str, ndarray],
) -> CrossEncoderBatch | None:
    # Later candidates see writes from earlier candidates in the same merge.
    # Treat this read as advisory. The writer claims the receipt, admits the
    # event, checks for echoes and rebuilds the shortlist before reusing scores.
    try:
        if is_worker_proposal(event.payload) or not supports_cross_encoder(event):
            return None
        verdict = admit(event, ground)
        if verdict.action == "reject" or _find_echo(conn, event) is not None:
            return None
        if verdict.action == "downgrade":
            event = apply_verdict(replace(event, payload=event.payload.copy()), verdict)
        embedding = embeddings.get(embedding_input(event.payload, event.event_type)) if embeddings else None
        return prepare_cross_encoder_batch(conn, event, query_embedding=embedding)
    except Exception as exc:
        _log.warning("merge.cross_encoder_preparation_failed", extra={"error_type": type(exc).__name__})
        return None


# ── transaction-internal helpers (no conn.commit()) ───────────────────────────

def _store_event_embedding(
    conn: sqlite3.Connection, event_id: int, event: Event, prepared: dict[str, ndarray],
) -> ndarray | None:
    """Store a vector for the exact admitted input and reuse it in supersession."""
    vec = None
    try:
        from cognikernel.embedding.model import EMBEDDING_MODEL_VERSION, embed_text
        from cognikernel.embedding.store import upsert_embedding

        text = embedding_input(event.payload, event.event_type)
        vec = prepared.get(text)
        if vec is None:
            vec = embed_text(text)
        if vec is not None:
            upsert_embedding(conn, event_id, vec, EMBEDDING_MODEL_VERSION)
    except Exception as exc:
        if not conn.in_transaction:
            raise
        _log.warning("merge.embedding_failed", extra={"event_id": event_id, "error": str(exc)})
    return vec


def _insert_or_update(
    conn: sqlite3.Connection,
    event: Event,
    *,
    extractor_version: str = "cognikernel.v2",
    original_worker_hash: str | None = None,
) -> tuple[str, int]:
    """INSERT or UPDATE without committing — for use inside execute_merge."""
    original_worker_hash = original_worker_hash or event.content_hash
    worker = _legacy_worker_candidate(conn, event)
    if worker:
        _relocate_worker_retry(conn, event, original_worker_hash)
    collision = conn.execute(
        "SELECT id, event_type, payload, evidence_id, captured_at_sha FROM events WHERE project_id=? AND content_hash=?",
        (event.project_id, event.content_hash),
    ).fetchone()
    if collision and worker and _worker_evidence(conn, event.project_id, collision["evidence_id"]):
        scope = event.payload.get("swarm_scope")
        if (scope and json.loads(collision["payload"]).get("swarm_scope") is None
                and _corroborated_worker_scope(conn, event.project_id, event.evidence_id, event.captured_at_sha) == scope
                and (collision["event_type"] != event.event_type
                     or collision["captured_at_sha"] != event.captured_at_sha
                     or _corroborated_worker_scope(conn, event.project_id, collision["evidence_id"],
                                                   collision["captured_at_sha"]) != scope)):
            # The new source can support its own claim, but the historical
            # record has contradictory attribution. Retain the old event and
            # its audit history separately from the corroborated scoped claim.
            historical_hash = hashlib.sha256(json.dumps(
                ("legacy-unverified-worker", event.project_id, collision["id"], event.content_hash),
            ).encode()).hexdigest()
            conn.execute("UPDATE events SET content_hash=? WHERE id=?", (historical_hash, collision["id"]))
            collision = None
    if collision and worker != bool(is_worker_proposal(json.loads(collision["payload"])) or
                                    _worker_evidence(conn, event.project_id, collision["evidence_id"])):
        if not worker:
            # An earlier unscoped worker occupied the ordinary claim's hash.
            # Relocate only its hash, preserving its event ID and all audit links.
            source = _worker_evidence(conn, event.project_id, collision["evidence_id"])
            legacy_hash = (None if source is None else _scoped_worker_hash(
                event.project_id, collision["event_type"], event.content_hash, source,
            )[1])
            if legacy_hash is None or conn.execute("SELECT 1 FROM events WHERE project_id=? AND content_hash=?",
                                                   (event.project_id, legacy_hash)).fetchone():
                legacy_hash = hashlib.sha256(json.dumps(("legacy-worker", event.project_id, event.content_hash)).encode()).hexdigest()
            conn.execute("UPDATE events SET content_hash=? WHERE id=?", (legacy_hash, collision["id"]))
        else:
            event.content_hash = hashlib.sha256(json.dumps(("worker", event.content_hash)).encode()).hexdigest()
    try:
        cursor = conn.execute(
            """
            INSERT INTO events
                (project_id, session_id, created_at, event_type,
                 payload, content_hash, weight, mention_count, evidence_id,
                 decision_key, captured_at_sha)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.project_id,
                event.session_id,
                event.created_at,
                event.event_type,
                json.dumps(event.payload, sort_keys=True, separators=(",", ":")),
                event.content_hash,
                event.weight,
                event.mention_count,
                event.evidence_id,
                event.decision_key,
                event.captured_at_sha,
            ),
        )
        row_id = cursor.lastrowid  # type: ignore[assignment]
    except sqlite3.IntegrityError:
        if not conn.in_transaction:
            raise
        row = conn.execute(
            "SELECT id, session_id, payload, evidence_id, captured_at_sha, event_type "
            "FROM events WHERE project_id = ? AND content_hash = ?",
            (event.project_id, event.content_hash),
        ).fetchone()
        row_id = row["id"]
        if worker:
            _restore_worker_scope(conn, event, row)
        # F9: mention/weight bumps credit CROSS-SESSION restatements only.
        # Under delta ingest (I2), an in-session duplicate is overwhelmingly the
        # overlap window re-extracting the same lines on the next firing — not a
        # genuine restatement. Bumping those systematically inflated events that
        # straddle firing boundaries, letting boundary junk outrank real
        # decisions inside the block's section budgets (GAMMA_CK_TEST S2: two
        # mc=4 question-fragments displaced the default-alias decision).
        cross_session = row["session_id"] != event.session_id
        bump = WEIGHT_INCREMENT_ON_DEDUP if cross_session else 0.0
        mention = 1 if cross_session else 0
        # archived=0 always: a fresh mention RESURRECTS an archived event even
        # in-session — re-statement is direct evidence of renewed relevance.
        conn.execute(
            """
            UPDATE events
            SET mention_count = mention_count + ?,
                weight        = MIN(weight + ?, ?),
                archived      = 0,
                evidence_id   = COALESCE(evidence_id, ?)
            WHERE id = ?
            """,
            (
                mention,
                bump,
                MAX_EVENT_WEIGHT,
                event.evidence_id,
                row_id,
            ),
        )
        outcome = "updated"
    else:
        outcome = "inserted"

    if event.evidence_id is not None:
        from cognikernel.storage.evidence import link_event_provenance

        link_event_provenance(
            conn,
            event_id=row_id,
            evidence_id=event.evidence_id,
            extractor_version=extractor_version,
        )
    return outcome, row_id


def _find_echo(conn: sqlite3.Connection, event: Event) -> int | None:
    """Find an active same-type restatement with a different content hash.

    Ignore spacing while preserving word order, negation, values and punctuation.
    Token-set overlap can be perfect for a decision and its reversal.
    """
    # Matching text alone cannot establish a shared swarm and revision.
    # Restrict observations to exact content-hash deduplication in both passes.
    if is_worker_proposal(event.payload):
        return None
    words = event.payload.get("description", "").split()
    if not words:
        return None
    rows = conn.execute(
        """
        SELECT e.id, e.payload FROM events e
        LEFT JOIN raw_evidence source ON source.id=e.evidence_id AND source.project_id=e.project_id
        WHERE e.project_id    = ?
          AND e.event_type    = ?
          AND e.archived      = 0
          AND e.superseded_by IS NULL
          AND e.content_hash != ?
          AND json_extract(source.metadata, '$.swarm_parent') IS NULL
        ORDER BY e.id DESC
        """,
        (event.project_id, event.event_type, event.content_hash),
    ).fetchall()
    for row in rows:
        payload = json.loads(row["payload"])
        if is_worker_proposal(payload):
            continue
        if payload.get("description", "").split() == words:
            return row["id"]
    return None


def _bump_event(
    conn: sqlite3.Connection, event_id: int, event: Event, *, extractor_version: str = "cognikernel.v2",
) -> None:
    """Fold an echo into its canonical: bump mention_count + weight, link provenance.

    Mirrors the exact-hash dedup path in _insert_or_update — the recitation strengthens
    the canonical instead of creating a near-duplicate row. F9: the bump credits
    cross-session echoes only; an in-session repeat under delta ingest is
    overwhelmingly the overlap window re-extracting boundary lines."""
    row = conn.execute("SELECT session_id FROM events WHERE id = ?", (event_id,)).fetchone()
    cross_session = row is not None and row["session_id"] != event.session_id
    conn.execute(
        """
        UPDATE events
        SET mention_count = mention_count + ?,
            weight        = MIN(weight + ?, ?),
            evidence_id   = COALESCE(evidence_id, ?)
        WHERE id = ?
        """,
        (
            1 if cross_session else 0,
            WEIGHT_INCREMENT_ON_DEDUP if cross_session else 0.0,
            MAX_EVENT_WEIGHT,
            event.evidence_id,
            event_id,
        ),
    )
    if event.evidence_id is not None:
        from cognikernel.storage.evidence import link_event_provenance

        link_event_provenance(
            conn,
            event_id=event_id,
            evidence_id=event.evidence_id,
            extractor_version=extractor_version,
        )


def _cross_type_dedup(
    conn: sqlite3.Connection,
    new_event_id: int,
    event: "Event",
) -> int:
    """Supersede cross-type duplicates within _DEDUP_GROUP.

    When the same concept is captured under e.g. both CONSTRAINT_HARD and
    APPROACH_ABANDONED_DO_NOT_RETRY, keep only the highest-priority type.
    Returns the number of distinct rows superseded, including an incoming loser.
    """
    if event.event_type not in _DEDUP_GROUP:
        return 0

    new_priority = _DEDUP_PRIORITY[event.event_type]
    new_desc = event.payload.get("description", "")
    superseded: set[int] = set()

    peer_types = [t for t in _DEDUP_GROUP if t != event.event_type]
    placeholders = ",".join("?" * len(peer_types))
    rows = conn.execute(
        f"""
        SELECT e.id, e.event_type, e.payload FROM events e
        LEFT JOIN raw_evidence source ON source.id=e.evidence_id AND source.project_id=e.project_id
        WHERE e.project_id    = ?
          AND e.event_type    IN ({placeholders})
          AND e.archived      = 0
          AND e.superseded_by IS NULL
          AND json_extract(source.metadata, '$.swarm_parent') IS NULL
        """,
        (event.project_id, *peer_types),
    ).fetchall()

    for row in rows:
        payload = json.loads(row["payload"])
        if is_worker_proposal(payload):
            continue
        peer_desc = payload.get("description", "")
        if not supersedes(new_desc, peer_desc):
            continue

        peer_priority = _DEDUP_PRIORITY[row["event_type"]]
        if new_priority < peer_priority:
            # New event wins — supersede the peer
            if set_superseded_by(conn, row["id"], new_event_id, reason="cross_type_priority"):
                superseded.add(row["id"])
        else:
            # Peer wins — mark new event as superseded by peer
            if set_superseded_by(conn, new_event_id, row["id"], reason="cross_type_priority"):
                superseded.add(new_event_id)

    return len(superseded)
