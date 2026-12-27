"""Constraint supersession — keyword-overlap detection without embeddings.

Two complementary metrics:
  Jaccard similarity   — catches different word choice for the same concept
  Levenshtein (norm.)  — catches slight phrasing variations of the same sentence

OR rule: either metric triggering marks events as overlapping.
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from math import ceil
from typing import TYPE_CHECKING

# Subject-normalization primitives live in utils.subject (a dependency-free base)
# so extraction.decision_key can reuse them without importing delta — breaking the
# extraction<->delta layering cycle. Re-exported here for backward compatibility
# (delta.__init__ exports derive_subject; storage.fts imports STOPWORDS).
from cognikernel.utils.subject import STOPWORDS, derive_subject  # noqa: F401  (re-export)
from cognikernel.model import is_worker_proposal
from cognikernel.quality.detectors import describes_future_session_handoff
from cognikernel.storage.events import set_superseded_by

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy import ndarray

    from cognikernel.delta.supersede_xenc import BatchScores
    from cognikernel.storage.events import Event

_SUPERSESSION_TYPES: frozenset[str] = frozenset({
    "CONSTRAINT_HARD",
    "CONSTRAINT_SOFT",
    "DECISION",
    "APPROACH_ABANDONED",
    "APPROACH_ABANDONED_DO_NOT_RETRY",
    "THREAD_OPEN",
})

# T-202b (#20 Defect B): THREAD_OPEN's matching rule is deliberately NOT the
# topical predicate every other type uses. A session can produce many
# THREAD_OPEN candidates that describe unrelated, momentary actions ("now
# writing the tests", "now running mypy") -- descriptions_overlap/
# subject_supersedes correctly find no relation between them, so under the
# normal predicate nothing ever consolidates that volume. Confirmed against
# a real store: one benchmark session produced 25 such candidates, and
# because THREAD_OPEN is not in _SUPERSESSION_TYPES today, all 25 survive to
# compete for the single render slot with no notion of "which one was said
# last" -- an early, already-stale statement won twice over the genuinely
# final one (research/fixes/thread_precision.md).
#
# So for THREAD_OPEN specifically, find_superseded below replaces the
# topical check with two things: an unconditional match (any older
# candidate that clears the gates IS treated as superseded -- there is
# nothing to compare content on) and a NEW session-scope requirement (only
# a candidate from the SAME session_id is eligible). Session-scoping is the
# safety boundary: without it, this would also fire across sessions and
# risk making Defect A (an ordinary later instruction outranking a
# genuinely still-open cross-session thread) worse -- turning a lost
# ranking tie-break into an outright, unrecoverable deletion. That failure
# mode is a separate, still-open defect (T-202a) this change must not touch.
_THREAD_SESSION_SCOPED_TYPES: frozenset[str] = frozenset({"THREAD_OPEN"})

JACCARD_THRESHOLD: float = 0.6
LEVENSHTEIN_THRESHOLD: float = 0.15


def normalize_for_overlap(text: str) -> set[str]:
    """Lowercase, strip punctuation, remove stopwords and tokens ≤ 2 chars."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return {t for t in text.split() if len(t) > 2 and t not in STOPWORDS}


def jaccard_similarity(text_a: str, text_b: str) -> float:
    """Jaccard on normalised token sets: |A ∩ B| / |A ∪ B|."""
    a = normalize_for_overlap(text_a)
    b = normalize_for_overlap(text_b)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def levenshtein_normalized(a: str, b: str) -> float:
    """Normalised edit distance in [0.0 (identical) … 1.0 (totally different)]."""
    a = a.lower().strip()
    b = b.lower().strip()
    if a == b:
        return 0.0
    if not a or not b:
        return 1.0
    m, n = len(a), len(b)
    if m < n:
        a, b, m, n = b, a, n, m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        for j in range(1, n + 1):
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + (a[i - 1] != b[j - 1]),
            )
        prev = curr
    return prev[n] / m


def _edit_distance_within_threshold(a: str, b: str) -> bool:
    a = a.lower().strip()
    b = b.lower().strip()
    if a == b:
        return True
    if len(a) < len(b):
        a, b = b, a
    m, n = len(a), len(b)
    gap = m - n
    if gap / m > LEVENSHTEIN_THRESHOLD:
        return False

    # Round up for pruning, then compare the normalized distance as before.
    # The endpoint diagonals differ by the required deletions. Each step past
    # either endpoint diagonal costs two extra edits to leave and return.
    budget = ceil(m * LEVENSHTEIN_THRESHOLD)
    slack = (budget - gap) // 2
    exceeded = budget + 1
    previous = [exceeded] * (n + 2)
    current = previous.copy()
    initial_width = min(n, slack) + 1
    previous[:initial_width] = range(initial_width)

    for i, char in enumerate(a, start=1):
        first = max(1, i - gap - slack)
        last = min(n, i + slack)
        # Reset the cells adjacent to the band before reusing the row.
        current[first - 1] = i if i <= gap + slack else exceeded
        current[last + 1] = exceeded
        for j in range(first, last + 1):
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (char != b[j - 1]),
            )
        if min(current[first - 1:last + 1]) > budget:
            return False
        previous, current = current, previous
    return previous[n] / m <= LEVENSHTEIN_THRESHOLD


def descriptions_overlap(desc_a: str, desc_b: str) -> bool:
    """Return True if two descriptions express the same concept.

    Check Jaccard first, then the length guard and the inclusive normalized
    Levenshtein threshold. The edit-distance pass visits only cells that could
    still reach the threshold and stops when a whole row exceeds the budget.
    """
    if jaccard_similarity(desc_a, desc_b) >= JACCARD_THRESHOLD:
        return True
    la, lb = len(desc_a.strip()), len(desc_b.strip())
    if la and lb and abs(la - lb) / max(la, lb) > LEVENSHTEIN_THRESHOLD:
        return False  # Levenshtein lower bound already exceeds the threshold
    return _edit_distance_within_threshold(desc_a, desc_b)


# ── subject-keyed supersession (revived from a6b5d15) ────────────────────────
#
# `descriptions_overlap` (Jaccard + Levenshtein) misses the canonical case where
# a decision's *choice* changes but its *topic* stays the same — the choice verbs
# and tool names differ enough that token overlap falls below threshold. Extracting
# the *topic* the decision is about (independent of the specific choice) provides
# a third discriminating axis.
#
# Gated by SUBJECT_MATCH_MIN_JACCARD (0.3) so a shared *generic* topic alone
# cannot force a supersession — the two descriptions must also share enough tokens
# to indicate genuine relatedness. Combined predicate: `supersedes` = lexical OR
# same-subject-gated. Additive only: can add supersessions, never remove.

SUBJECT_MATCH_MIN_JACCARD: float = 0.3

# derive_subject (and its regex/stopword helpers) moved to utils.subject — see the
# re-export import at the top of this module.


def subject_supersedes(desc_a: str, desc_b: str) -> bool:
    """True when two descriptions share a derived subject and are related enough.

    Requires both descriptions to derive the same non-empty topic AND share at
    least SUBJECT_MATCH_MIN_JACCARD token overlap — so a shared *generic* topic
    alone (e.g. 'the API') cannot force an unrelated pair to supersede.
    """
    sa = derive_subject(desc_a)
    if not sa or sa != derive_subject(desc_b):
        return False
    return jaccard_similarity(desc_a, desc_b) >= SUBJECT_MATCH_MIN_JACCARD


def supersedes(desc_a: str, desc_b: str) -> bool:
    """Combined supersession predicate: textual overlap OR same-subject (gated)."""
    return descriptions_overlap(desc_a, desc_b) or subject_supersedes(desc_a, desc_b)


def events_overlap(event_a: Event, event_b: Event) -> bool:
    """Return True if two events express the same concept in different words."""
    if event_a.event_type != event_b.event_type:
        return False
    desc_a = event_a.payload.get("description", "")
    desc_b = event_b.payload.get("description", "")
    return supersedes(desc_a, desc_b)


def _is_worker_event(conn: sqlite3.Connection, event: Event) -> bool:
    if is_worker_proposal(event.payload):
        return True
    if event.evidence_id is None:
        return False
    return conn.execute(
        "SELECT 1 FROM raw_evidence WHERE id=? AND project_id=? "
        "AND json_extract(metadata, '$.swarm_parent') IS NOT NULL",
        (event.evidence_id, event.project_id),
    ).fetchone() is not None


def detect_supersession(
    conn: sqlite3.Connection,
    new_event: Event,
) -> list[int]:
    """Return IDs of existing events superseded by new_event.

    Queries same-type, non-superseded events then applies overlap detection.
    Returns empty list for event types that do not support supersession.
    """
    if new_event.event_type not in _SUPERSESSION_TYPES or _is_worker_event(conn, new_event):
        return []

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
        """,
        (new_event.project_id, new_event.event_type, new_event.content_hash),
    ).fetchall()

    new_desc = new_event.payload.get("description", "")
    superseded_ids: list[int] = []
    for row in rows:
        payload = json.loads(row["payload"])
        if is_worker_proposal(payload):
            continue
        cand_desc = payload.get("description", "")
        if supersedes(new_desc, cand_desc):
            superseded_ids.append(row["id"])

    return superseded_ids


def apply_supersession(
    conn: sqlite3.Connection,
    new_event_id: int,
    superseded_ids: list[int],
    reason: str | None = None,
) -> int:
    """Mark each superseded event as replaced by new_event_id. Returns count updated.

    Routes through set_superseded_by so a mutual match (new_event_id already
    superseded by one of superseded_ids) is refused rather than forming a
    cycle that would drop both events out of every live query.

    `reason` (T-103 / #13) applies to every id in this call — one fixed
    vocabulary value from storage.events.SUPERSEDE_REASONS (e.g. "lexical",
    "subject_key"), for the debugger. Defaults to None so existing callers
    that pre-date per-reason attribution are unaffected. A single call's
    candidates can span more than one matching mechanism (see
    find_superseded(with_reasons=True)); callers that need per-id attribution
    should group by reason and call this once per group, as execute_merge
    does, rather than passing one reason for a mixed batch.
    """
    return sum(
        1 for old_id in superseded_ids
        if set_superseded_by(conn, old_id, new_event_id, reason=reason)
    )


# ── gated supersession: temporal + authority + provenance, with optional semantic ─
#
# `find_superseded` is the single supersession entry point for the merge. The
# three structured gates are the ALWAYS-ON baseline — they apply whether or not
# embeddings are enabled, because they are correctness properties independent of
# the retrieval mechanism (decoupled from config.embedding_enabled by design):
#   - temporal direction: a new event only supersedes an OLDER one (created_at);
#   - authority precedence: a lower-trust event never supersedes a higher-trust
#     one (e.g. inferred-from-code must not overwrite a user-stated decision);
#   - provenance: a match within the SAME transcript (evidence_id) is a
#     restatement, not an evolution, so it is never superseded.
#
# On top of that gated floor, the *candidate* set is found by lexical overlap
# (descriptions_overlap) OR — when `use_embeddings` is True — a semantic cosine
# axis that also catches paraphrased corrections lexical overlap misses — a
# decision restated later in different, lexically-distinct words. The semantic
# axis is purely additive: with embeddings off (or the model absent) matching
# degrades to gated-lexical, never to ungated.

# SAFETY REVERT to 0.75. The CK-E6 sweep picked 0.65 on a generic labeled set, but
# re-validation on REAL same-project data (scripts/_mob_d9_revalidate.py) found it
# UNSAFE: the genuine correction target (#66, cosine 0.658) and unrelated decisions
# in the same project (#6 "composite PK" 0.654, #10 "UUID PK" 0.633) are
# NON-SEPARABLE by cosine — any threshold catching the real correction also
# false-supersedes unrelated decisions (deleting a still-valid decision: the
# precision failure we bias against). The eval missed this because its negatives
# were cross-domain (too easy); real decisions share domain vocabulary and cluster
# at 0.63-0.66. bge-small over BARE descriptions lacks the discriminator. 0.75 is
# the bleed-stop (no observed FP) but catches almost nothing semantic — a real fix
# needs STRUCTURE (subject-keyed candidates and/or required provenance/authority
# co-fire), not a threshold. Decision pending (see the integration follow-up).
SUPERSESSION_COSINE_THRESHOLD: float = 0.75

# Higher = more authoritative. A new event must be >= a candidate's precedence
# to supersede it. Mirrors extraction.authority string constants.
_AUTHORITY_PRECEDENCE: dict[str, int] = {
    "user_stated": 3,
    "assistant_decided": 2,
    "llm": 2,
    "assistant_answer_to_user_question": 1,
    "inferred_from_code": 0,
}
_AUTHORITY_DEFAULT = 2

# F1: types whose *choice* can evolve into a DIFFERENT type on the same subject —
# e.g. a soft constraint ("passwords hashed with bcrypt") is later restated as a
# decision ("switch to argon2id for password hashing"). Cross-type supersession is
# allowed ONLY within this family and ONLY when the derived subject matches (the
# stricter subject+Jaccard gate, never lexical-overlap-only or semantic-only), so
# a decision and a constraint on the same topic must be a genuine restatement of
# the same choice. The graveyard family (APPROACH_ABANDONED*) is excluded — that
# evolution is handled by merge._cross_type_dedup, not subject keying.
_CHOICE_FAMILY: frozenset[str] = frozenset({
    "CONSTRAINT_HARD",
    "CONSTRAINT_SOFT",
    "DECISION",
})


# R5: cap on cross-encoder forward passes per supersession check, to bound the
# Stop-hook merge cost. The cross-encoder reranks the top-K cosine candidates only.
_XENC_MAX_CANDIDATES: int = 80

# R5 HYBRID (precision-first). The cross-encoder ALONE over-supersedes on real stores —
# it scores ~0.97 for almost any SAME-TOPIC pair, conflating topical relatedness with
# supersession (validated: a default-alias change "superseded" 48 unrelated decisions).
# No threshold is safe alone. Requiring a LEXICAL co-fire (Jaccard floor, below
# lexical_supersedes' own 0.6) filters those topical false positives — they share the
# topic but not the changed VALUE's tokens — while still catching paraphrases that
# overlap moderately. Validated: real-store over-supersession 48/14 -> 1/0, gold P100
# guard_fp 0, recall a modest +8pts over lexical-only. The cross-encoder is a precision-
# gated RERANKER here, never a standalone recall expander.
_XENC_SUPERSEDE_MIN: float = 0.97   # high precision bar for the cross-encoder score
_XENC_JAC_MIN: float = 0.3          # required lexical co-fire


def cross_encoder_operating_point(deployed_min: float | None) -> float:
    return deployed_min if deployed_min is not None and 0 < deployed_min <= 1 else _XENC_SUPERSEDE_MIN


@dataclass(frozen=True)
class CrossEncoderBatch:
    pairs: list[tuple[str, str]]
    scores: list[float | None]
    batch_scores: BatchScores

    def prepared_pair_count(self) -> int:
        return sum(len(scores) for scores in self.batch_scores.values())

    def score_live(
        self, pairs: list[tuple[str, str]], record_reused_pairs: Callable[[int], None] | None,
    ) -> list[float | None]:
        if pairs == self.pairs and all(score is not None for score in self.scores):
            if record_reused_pairs is not None:
                record_reused_pairs(self.prepared_pair_count())
            return self.scores

        from cognikernel.delta import supersede_xenc

        if record_reused_pairs is None:
            return supersede_xenc.prob_supersedes_batch(pairs, batch_scores=self.batch_scores)
        prepared_keys = set(self.batch_scores)
        reused_keys = set()
        scores = supersede_xenc.prob_supersedes_batch(
            pairs, batch_scores=self.batch_scores, reused_batch_keys=reused_keys,
        )
        # A later live batch can also reuse scores first computed under the lock.
        record_reused_pairs(sum(len(self.batch_scores[key]) for key in prepared_keys & reused_keys))
        return scores


def _schema_ddl_scope(payload: dict) -> str:
    """Read the table-qualified subject produced by DDL extraction."""
    subject = payload.get("subject")
    if payload.get("provenance") == "schema_ddl" and isinstance(subject, str):
        return subject.strip().casefold()
    return ""


def _eligible_candidates(
    conn: sqlite3.Connection, new_event: Event,
) -> tuple[list[sqlite3.Row], dict[int, str]]:
    if _is_worker_event(conn, new_event):
        return [], {}
    # Candidate types: always the same type; plus, when the new event is in the
    # choice family, the other choice-family types so a decision can supersede a
    # same-subject constraint and vice-versa (F1). Cross-type matches are held to
    # the stricter subject gate below.
    cand_types = {new_event.event_type}
    if new_event.event_type in _CHOICE_FAMILY:
        cand_types |= _CHOICE_FAMILY
    type_placeholders = ",".join("?" * len(cand_types))

    rows = conn.execute(
        f"""
        SELECT e.id, e.payload, e.created_at, e.evidence_id, e.event_type, e.session_id FROM events e
        LEFT JOIN raw_evidence source ON source.id=e.evidence_id AND source.project_id=e.project_id
        WHERE e.project_id    = ?
          AND e.event_type    IN ({type_placeholders})
          AND e.archived      = 0
          AND e.superseded_by IS NULL
          AND e.content_hash != ?
          AND json_extract(source.metadata, '$.swarm_parent') IS NULL
        """,
        (new_event.project_id, *sorted(cand_types), new_event.content_hash),
    ).fetchall()
    if not rows:
        return rows, {}

    new_desc = new_event.payload.get("description", "")
    new_auth = _AUTHORITY_PRECEDENCE.get(
        new_event.payload.get("authority", ""), _AUTHORITY_DEFAULT
    )
    new_created = new_event.created_at
    new_evidence = new_event.evidence_id
    new_ddl_scope = _schema_ddl_scope(new_event.payload)
    thread_scoped = new_event.event_type in _THREAD_SESSION_SCOPED_TYPES
    new_handoff = thread_scoped and describes_future_session_handoff(new_desc)

    eligible: dict[int, str] = {}
    policy_rows = []
    for row in rows:
        payload = json.loads(row["payload"])
        if is_worker_proposal(payload):
            # Proposals must not consume a slot in the bounded policy shortlist.
            continue
        policy_rows.append(row)
        # Threads collapse narration within one session and may share evidence.
        # Other claims must come from distinct evidence to supersede each other.
        if thread_scoped:
            if row["session_id"] != new_event.session_id:
                continue
        elif new_evidence is not None and row["evidence_id"] == new_evidence:
            continue

        c_created = row["created_at"]
        if c_created is not None and new_created is not None and c_created > new_created:
            continue
        cand_auth = _AUTHORITY_PRECEDENCE.get(payload.get("authority", ""), _AUTHORITY_DEFAULT)
        if new_auth < cand_auth:
            continue
        if new_ddl_scope:
            candidate_scope = _schema_ddl_scope(payload)
            if candidate_scope and candidate_scope != new_ddl_scope:
                continue
        description = payload.get("description", "")
        # Keep an explicit handoff active when the incoming thread is narration.
        if thread_scoped and not new_handoff and describes_future_session_handoff(description):
            continue
        eligible[row["id"]] = description

    return policy_rows, eligible


def _candidate_cosines(
    conn: sqlite3.Connection,
    new_event: Event,
    rows: list[sqlite3.Row],
    query_embedding: ndarray | None,
) -> dict[int, float]:
    try:
        import numpy as np

        from cognikernel.embedding.input import embedding_input
        from cognikernel.embedding.model import EMBEDDING_MODEL_VERSION, embed_text
        from cognikernel.embedding.store import load_embeddings

        query_vec = query_embedding
        if query_vec is None:
            query_vec = embed_text(embedding_input(new_event.payload, new_event.event_type))
        if query_vec is None:
            return {}
        qv = np.asarray(query_vec, dtype="float32")
        embeddings = load_embeddings(conn, [row["id"] for row in rows], EMBEDDING_MODEL_VERSION)
        return {cid: float(qv @ np.asarray(vec, dtype="float32")) for cid, vec in embeddings.items()}
    except Exception:
        return {}


def _cross_encoder_candidates(
    new_event: Event,
    rows: list[sqlite3.Row],
    eligible: dict[int, str],
    cand_cos: dict[int, float],
) -> list[tuple[int, str]]:
    same_type = [row["id"] for row in rows if row["event_type"] == new_event.event_type]
    ranked = sorted(
        (cid for cid in same_type if cid in cand_cos),
        key=cand_cos.__getitem__, reverse=True,
    )
    # Filtering before ranking would promote candidates outside the original cap.
    shortlist = ranked[:_XENC_MAX_CANDIDATES] or same_type[:_XENC_MAX_CANDIDATES]
    new_desc = new_event.payload.get("description", "")
    return [
        (cid, eligible[cid]) for cid in shortlist
        if cid in eligible and eligible[cid]
        and jaccard_similarity(new_desc, eligible[cid]) >= _XENC_JAC_MIN
    ]


def supports_cross_encoder(event: Event) -> bool:
    return (
        event.event_type in _SUPERSESSION_TYPES
        and event.event_type not in _THREAD_SESSION_SCOPED_TYPES
        and bool(event.payload.get("description", ""))
    )


def prepare_cross_encoder_batch(
    conn: sqlite3.Connection, new_event: Event, *, query_embedding: ndarray | None = None,
) -> CrossEncoderBatch | None:
    """Score prospective inputs without holding a write transaction."""
    if not supports_cross_encoder(new_event):
        return None

    new_desc = new_event.payload.get("description", "")
    rows, eligible = _eligible_candidates(conn, new_event)
    if not eligible:
        return None
    cand_cos = _candidate_cosines(conn, new_event, rows, query_embedding)
    pairs = [(new_desc, desc) for _, desc in _cross_encoder_candidates(new_event, rows, eligible, cand_cos)]
    if not pairs:
        return None

    from cognikernel.delta import supersede_xenc

    if supersede_xenc.is_available():
        batch_scores: BatchScores = {}
        scores = supersede_xenc.prob_supersedes_batch(pairs, batch_scores=batch_scores)
        return CrossEncoderBatch(pairs, scores, batch_scores)
    return None


def find_superseded(
    conn: sqlite3.Connection,
    new_event: Event,
    *,
    use_embeddings: bool = True,
    use_cross_encoder: bool = False,
    with_reasons: bool = False,
    policy: dict | None = None,
    query_embedding: ndarray | None = None,
    prepared_batch: CrossEncoderBatch | None = None,
    record_reused_pairs: Callable[[int], None] | None = None,
) -> list[int] | list[tuple[int, str]]:
    """Gated supersession finder (temporal + authority + provenance + lexical/semantic).

    Returns ids of active, same-type events that `new_event` supersedes. The
    three structured gates always apply. `use_embeddings` enables cosine as
    a matching signal. The optional cross-encoder also uses cosine to rank its
    shortlist when vectors are available. The new event is assumed to be the
    most recent assertion.

    `THREAD_OPEN` (T-202b / #20 Defect B) is the one exception to all of that:
    no topical predicate, the provenance gate is bypassed rather than applied,
    and a session-scope requirement takes its place — see
    `_THREAD_SESSION_SCOPED_TYPES`. Every earlier `THREAD_OPEN` from the SAME
    session that clears temporal + authority is superseded outright, so a
    session's narration collapses to whichever statement was made last,
    instead of every "now doing X" surviving indefinitely to compete for the
    single render slot. That collapse is ASYMMETRIC (#25): a candidate that
    explicitly hands work to a later session is never superseded by one that
    does not, so narration cannot delete a real queued item.

    `with_reasons` (T-103 / #13) is opt-in and additive: default False keeps
    the original `list[int]` shape every existing caller and test depends on
    (find_superseded(...) == [], old_id in find_superseded(...), etc. all
    keep working unmodified). True returns `list[tuple[id, reason]]` instead,
    attributing EACH candidate to the specific mechanism that matched it —
    cross_encoder > semantic > lexical > subject_key, in the same precedence
    the boolean OR below already evaluates, so this never changes WHICH ids
    are returned, only what execute_merge can additionally record about them.
    Cross-type (F1) matches are always "subject_key" — it's the same
    predicate as the same-type case, just applied across the choice family,
    and `THREAD_OPEN` matches are always "thread_recency", since no topical
    predicate ran for them at all.
    """
    if new_event.event_type not in _SUPERSESSION_TYPES:
        return []

    rows, eligible = _eligible_candidates(conn, new_event)
    if not eligible:
        return []
    if new_event.event_type in _THREAD_SESSION_SCOPED_TYPES:
        return [(cid, "thread_recency") for cid in eligible] if with_reasons else list(eligible)

    new_desc = new_event.payload.get("description", "")

    # Cosine ranking is shared by semantic matching and the cross-encoder.
    cand_cos = _candidate_cosines(conn, new_event, rows, query_embedding) if (
        use_embeddings or use_cross_encoder
    ) else {}

    # Semantic axis (optional, additive): candidates above the safe cosine threshold.
    sem_matches: set[int] = (
        {cid for cid, c in cand_cos.items() if c >= SUPERSESSION_COSINE_THRESHOLD}
        if use_embeddings else set()
    )
    if cand_cos and policy is not None:
        from cognikernel.embedding.model import EMBEDDING_MODEL_VERSION

        policy["embedding_model"] = EMBEDDING_MODEL_VERSION
        if use_embeddings:
            policy["semantic_used"] = True
            policy["semantic_min"] = SUPERSESSION_COSINE_THRESHOLD

    # Cross-encoder axis (R5, optional + additive): a learned PAIRWISE scorer that catches
    # paraphrased corrections lexical+cosine miss WITHOUT the same-area false positives a
    # bare cosine causes (the F5 fix). Bi-encoder RETRIEVE -> cross-encoder RERANK: score
    # only the top-_XENC_MAX_CANDIDATES same-type candidates by cosine, so cost is bounded
    # regardless of store size. Additive above the always-on gates; fail-open (no model ->
    # empty). Precision-calibrated threshold ships with the model. Same-type only.
    xenc_matches: set[int] = set()
    if use_cross_encoder and new_desc:
        trace = policy["cross_encoder"] if policy is not None else None
        try:
            scorable = _cross_encoder_candidates(new_event, rows, eligible, cand_cos)
            available = False
            if scorable:
                from cognikernel.delta import supersede_xenc

                available = supersede_xenc.is_available()
                if trace is not None:
                    trace["available"] = available
            if available:
                # Operating point: a shipped, re-validated deployed_min from the
                # model's threshold.json wins; else the store-validated constant.
                # (threshold.json's raw val-calibrated `threshold` is NEVER used
                # here — val calibration doesn't transfer to real stores.)
                xenc_min = cross_encoder_operating_point(supersede_xenc.deployed_min())
                pairs = [(new_desc, description) for _, description in scorable]
                # Reuse scores only for identical model inputs in identical order.
                # Map them to the live row IDs from this transaction.
                if prepared_batch is not None:
                    scores = prepared_batch.score_live(pairs, record_reused_pairs)
                else:
                    scores = supersede_xenc.prob_supersedes_batch(pairs)
                if trace is not None:
                    trace.update(
                        min_probability=xenc_min,
                        min_jaccard=_XENC_JAC_MIN,
                        artifacts=supersede_xenc.loaded_fingerprints(),
                    )
                    scored = sum(score is not None for score in scores)
                    trace["scored_pairs"] += scored
                    trace["unscored_pairs"] += len(scorable) - scored
                for (cid, _), p in zip(scorable, scores):
                    if p is not None and p >= xenc_min:
                        xenc_matches.add(cid)
        except Exception:
            xenc_matches = set()
            if trace is not None:
                trace["errors"] = trace.get("errors", 0) + 1

    superseded: list[int] = []
    reasons: dict[int, str] = {}
    for row in rows:
        if row["id"] not in eligible:
            continue
        cand_desc = eligible[row["id"]]
        if row["event_type"] == new_event.event_type:
            # Same type: full predicate — cross-encoder OR semantic OR lexical OR
            # subject, evaluated in that order so the reason attributed below
            # (T-103 / #13) matches the most specific mechanism that actually
            # fired without changing which candidates match (identical to the
            # single combined `supersedes()` OR this replaces).
            reason: str | None = None
            if row["id"] in xenc_matches:
                reason = "cross_encoder"
            elif row["id"] in sem_matches:
                reason = "semantic"
            elif descriptions_overlap(new_desc, cand_desc):
                reason = "lexical"
            elif subject_supersedes(new_desc, cand_desc):
                reason = "subject_key"
            if reason is not None:
                superseded.append(row["id"])
                reasons[row["id"]] = reason
        else:
            # Cross type (F1): require the stronger structural signal — same derived
            # subject + Jaccard floor. Lexical-overlap-only / semantic-only is NOT
            # enough across types, to protect precision.
            if subject_supersedes(new_desc, cand_desc):
                superseded.append(row["id"])
                reasons[row["id"]] = "subject_key"

    if with_reasons:
        return [(sid, reasons[sid]) for sid in superseded]
    return superseded
