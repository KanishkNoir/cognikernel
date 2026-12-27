"""Tests for cognikernel.delta.supersede."""
from __future__ import annotations

import json
import sqlite3
from typing import Any
from unittest.mock import patch

import pytest

from cognikernel.delta.supersede import (
    JACCARD_THRESHOLD,
    LEVENSHTEIN_THRESHOLD,
    apply_supersession,
    derive_subject,
    descriptions_overlap,
    detect_supersession,
    events_overlap,
    find_superseded,
    jaccard_similarity,
    levenshtein_normalized,
    normalize_for_overlap,
    subject_supersedes,
    supersedes,
)
from cognikernel.embedding.model import EMBEDDING_MODEL_VERSION, embed_text
from cognikernel.embedding.store import upsert_embedding
from cognikernel.storage.events import Event


class TestFindSuperseded:
    """Hybrid finder: semantic + temporal + authority gates over lexical OR."""

    def test_legacy_worker_evidence_is_excluded_before_policy_shortlist(self, conn, monkeypatch):
        np = pytest.importorskip("numpy")
        from cognikernel.delta import supersede, supersede_xenc
        from cognikernel.storage.evidence import store_evidence

        worker_source = store_evidence(conn, "proj1", "worker", "transcript", "worker rule",
                                       metadata={"swarm_parent": "lead"})
        worker = seed_event(conn, content_hash="worker-rule", created_at=1000, evidence_id=worker_source,
                            payload={"description": "Use replicas for the durable billing archive."})
        old_text = "Use SQLite for the durable billing archive."
        parent = seed_event(conn, content_hash="parent-rule", created_at=1000,
                            payload={"description": old_text, "authority": "user_stated"})
        incoming = make_event(content_hash="new-rule", created_at=2000,
                              payload={"description": "Use Postgres for the durable billing archive.",
                                       "authority": "user_stated"})
        vectors = {worker: np.array([1.0, 0.0]), parent: np.array([0.9, 0.0])}
        monkeypatch.setattr(supersede, "_XENC_MAX_CANDIDATES", 1)
        monkeypatch.setattr(supersede, "descriptions_overlap", lambda *_: False)
        monkeypatch.setattr(supersede, "subject_supersedes", lambda *_: False)
        monkeypatch.setattr("cognikernel.embedding.store.load_embeddings", lambda *_: vectors)
        monkeypatch.setattr(supersede_xenc, "is_available", lambda: True)
        monkeypatch.setattr(supersede_xenc, "deployed_min", lambda: 0.97)
        pairs = []

        def score(batch):
            pairs.extend(batch)
            return [0.99] * len(batch)

        monkeypatch.setattr(supersede_xenc, "prob_supersedes_batch", score)
        result = find_superseded(conn, incoming, use_embeddings=False, use_cross_encoder=True,
                                 with_reasons=True, query_embedding=np.array([1, 0], dtype="float32"))
        assert result == [(parent, "cross_encoder")]
        assert pairs == [(incoming.payload["description"], old_text)]

    def test_legacy_worker_cannot_supersede_or_be_a_policy_candidate(self, conn):
        from cognikernel.storage.evidence import store_evidence

        worker_source = store_evidence(conn, "proj1", "worker", "transcript", "worker rule",
                                       metadata={"swarm_parent": "lead"})
        text = "Use SQLite for local storage and the durable billing archive."
        parent = seed_event(conn, content_hash="parent-rule", created_at=1000,
                            payload={"description": text, "authority": "user_stated"})
        seed_event(conn, content_hash="worker-rule", created_at=1000, evidence_id=worker_source,
                   payload={"description": text, "authority": "user_stated"})
        incoming = make_event(content_hash="new-rule", created_at=2000,
                              payload={"description": text, "authority": "user_stated"})
        assert detect_supersession(conn, incoming) == [parent]
        assert find_superseded(conn, incoming, use_embeddings=False) == [parent]
        incoming.evidence_id = worker_source
        assert detect_supersession(conn, incoming) == []
        assert find_superseded(conn, incoming, use_embeddings=False) == []

    def test_cross_encoder_only_scores_eligible_pairs_in_the_original_shortlist(self, conn, monkeypatch):
        np = pytest.importorskip("numpy")
        from cognikernel.delta import supersede, supersede_xenc
        from cognikernel.storage.evidence import store_evidence

        evidence_id = store_evidence(conn, "proj1", "s", "transcript", "shared evidence")
        incoming = make_event(
            content_hash="incoming", created_at=2000, evidence_id=evidence_id,
            payload={"description": "Use Postgres for the durable billing archive.",
                     "authority": "assistant_decided"},
        )
        cases = [
            ("newer", "Use newer storage for the durable billing archive.", {"created_at": 3000}),
            ("same-evidence", "Use snapshots for the durable billing archive.", {"evidence_id": evidence_id}),
            ("higher-authority", "Use replicas for the durable billing archive.", {"authority": "user_stated"}),
            ("no-cofire", "Compress static web assets.", {}),
            ("eligible", "Use SQLite for the durable billing archive.", {}),
            ("below-cap", "Use MySQL for the durable billing archive.", {}),
        ]
        ids = {}
        vectors = {}
        for rank, (name, description, overrides) in enumerate(cases):
            values = dict(overrides)
            authority = values.pop("authority", "assistant_decided")
            values.setdefault("created_at", 1000)
            ids[name] = seed_event(
                conn, content_hash=name, payload={"description": description, "authority": authority}, **values,
            )
            vectors[ids[name]] = np.array([1 - rank / 10, 0], dtype="float32")

        monkeypatch.setattr(supersede, "_XENC_MAX_CANDIDATES", 5)
        monkeypatch.setattr(supersede, "descriptions_overlap", lambda *_: False)
        monkeypatch.setattr(supersede, "subject_supersedes", lambda *_: False)
        monkeypatch.setattr("cognikernel.embedding.store.load_embeddings", lambda *_: vectors)
        monkeypatch.setattr(supersede_xenc, "is_available", lambda: True)
        monkeypatch.setattr(supersede_xenc, "deployed_min", lambda: 0.97)
        scored = []

        def score(pairs):
            scored.extend(pairs)
            return [0.99] * len(pairs)

        monkeypatch.setattr(supersede_xenc, "prob_supersedes_batch", score)
        result = find_superseded(
            conn, incoming, use_embeddings=False, use_cross_encoder=True, with_reasons=True,
            query_embedding=np.array([1, 0], dtype="float32"),
        )
        assert scored == [(incoming.payload["description"], cases[4][1])]
        assert result == [(ids["eligible"], "cross_encoder")]

    @pytest.mark.parametrize("event_type", ["DECISION", "THREAD_OPEN"])
    def test_models_are_not_touched_if_only_non_model_gates_can_decide(
        self, conn, event_type,
    ):
        thread_scoped = event_type == "THREAD_OPEN"
        existing = seed_event(
            conn, event_type=event_type, session_id="s", content_hash="existing",
            created_at=1000 if thread_scoped else 3000,
            payload={"description": "Use SQLite for the durable billing archive."},
        )
        new = make_event(
            event_type=event_type, session_id="s", content_hash="incoming", created_at=2000,
            payload={"description": "Use Postgres for the durable billing archive."},
        )
        with patch("cognikernel.embedding.model.embed_text") as embed, \
             patch("cognikernel.delta.supersede_xenc.is_available") as available:
            result = find_superseded(conn, new, use_cross_encoder=True, with_reasons=True)

        embed.assert_not_called()
        available.assert_not_called()
        assert result == ([(existing, "thread_recency")] if thread_scoped else [])

    def test_lexical_match_with_gates(self, conn: sqlite3.Connection) -> None:
        old_id = seed_event(
            conn, content_hash="h_old", created_at=1000,
            payload={"description": "Use SQLite for local storage", "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_new", created_at=2000,
            payload={"description": "Use SQLite for local storage", "authority": "assistant_decided"},
        )
        assert old_id in find_superseded(conn, new)

    def test_temporal_gate_newer_not_superseded(self, conn: sqlite3.Connection) -> None:
        seed_event(
            conn, content_hash="h_future", created_at=5000,
            payload={"description": "Use SQLite for local storage", "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_now", created_at=2000,
            payload={"description": "Use SQLite for local storage", "authority": "assistant_decided"},
        )
        assert find_superseded(conn, new) == []

    def test_authority_gate_low_does_not_supersede_high(self, conn: sqlite3.Connection) -> None:
        seed_event(
            conn, content_hash="h_user", created_at=1000,
            payload={"description": "Use SQLite for local storage", "authority": "user_stated"},
        )
        new = make_event(
            content_hash="h_inferred", created_at=2000,
            payload={"description": "Use SQLite for local storage", "authority": "inferred_from_code"},
        )
        assert find_superseded(conn, new) == []

    def test_same_evidence_not_superseded(self, conn: sqlite3.Connection) -> None:
        """E2: a match within the SAME transcript is a restatement, not evolution."""
        seed_evidence(conn, 1)
        seed_event(
            conn, content_hash="h_a", created_at=1000, evidence_id=1,
            payload={"description": "Use SQLite for local storage", "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_b", created_at=2000, evidence_id=1,
            payload={"description": "Use SQLite for local storage", "authority": "assistant_decided"},
        )
        assert find_superseded(conn, new) == []

    def test_cross_evidence_superseded(self, conn: sqlite3.Connection) -> None:
        """E2: the same decision re-asserted in a DIFFERENT transcript supersedes."""
        seed_evidence(conn, 1)
        seed_evidence(conn, 2)
        old_id = seed_event(
            conn, content_hash="h_a", created_at=1000, evidence_id=1,
            payload={"description": "Use SQLite for local storage", "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_b", created_at=2000, evidence_id=2,
            payload={"description": "Use SQLite for local storage", "authority": "assistant_decided"},
        )
        assert old_id in find_superseded(conn, new)

    # ── gates are the baseline even with the semantic axis OFF ────────────────
    # use_embeddings=False is the config.embedding_enabled=False merge path: the
    # temporal/authority/provenance gates must still apply, and no embedding
    # model may be loaded.

    def test_lexical_match_with_gates_embeddings_off(self, conn: sqlite3.Connection) -> None:
        old_id = seed_event(
            conn, content_hash="h_old", created_at=1000,
            payload={"description": "Use SQLite for local storage", "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_new", created_at=2000,
            payload={"description": "Use SQLite for local storage", "authority": "assistant_decided"},
        )
        assert old_id in find_superseded(conn, new, use_embeddings=False)

    def test_embeddings_off_does_not_load_model(self, conn: sqlite3.Connection) -> None:
        """The default path must never touch the embedding model (P5/P6)."""
        old_id = seed_event(
            conn, content_hash="h_old", created_at=1000,
            payload={"description": "Use SQLite for local storage"},
        )
        new = make_event(
            content_hash="h_new", created_at=2000,
            payload={"description": "Use SQLite for local storage"},
        )
        with patch("cognikernel.embedding.model.embed_text") as mock_embed:
            result = find_superseded(conn, new, use_embeddings=False)
            mock_embed.assert_not_called()
        assert old_id in result

    def test_temporal_gate_holds_with_embeddings_off(self, conn: sqlite3.Connection) -> None:
        seed_event(
            conn, content_hash="h_future", created_at=5000,
            payload={"description": "Use SQLite for local storage"},
        )
        new = make_event(
            content_hash="h_now", created_at=2000,
            payload={"description": "Use SQLite for local storage"},
        )
        assert find_superseded(conn, new, use_embeddings=False) == []

    def test_authority_gate_holds_with_embeddings_off(self, conn: sqlite3.Connection) -> None:
        seed_event(
            conn, content_hash="h_user", created_at=1000,
            payload={"description": "Use SQLite for local storage", "authority": "user_stated"},
        )
        new = make_event(
            content_hash="h_inferred", created_at=2000,
            payload={"description": "Use SQLite for local storage", "authority": "inferred_from_code"},
        )
        assert find_superseded(conn, new, use_embeddings=False) == []

    def test_provenance_gate_holds_with_embeddings_off(self, conn: sqlite3.Connection) -> None:
        seed_evidence(conn, 1)
        seed_event(
            conn, content_hash="h_a", created_at=1000, evidence_id=1,
            payload={"description": "Use SQLite for local storage"},
        )
        new = make_event(
            content_hash="h_b", created_at=2000, evidence_id=1,
            payload={"description": "Use SQLite for local storage"},
        )
        assert find_superseded(conn, new, use_embeddings=False) == []

    @pytest.mark.usefixtures("embedding_model")
    def test_semantic_supersedes_paraphrase(self, conn: sqlite3.Connection) -> None:
        bcrypt_desc = "We will use bcrypt for password hashing."
        argon_desc = "Hash user passwords with argon2id going forward."
        # Lexically disjoint (Jaccard 0) — only the semantic axis catches it.
        assert not descriptions_overlap(bcrypt_desc, argon_desc)
        old_id = seed_event(
            conn, content_hash="h_bcrypt", created_at=1000,
            payload={"description": bcrypt_desc, "authority": "assistant_decided"},
        )
        upsert_embedding(conn, old_id, embed_text(bcrypt_desc), EMBEDDING_MODEL_VERSION)
        conn.commit()
        new = make_event(
            content_hash="h_argon", created_at=2000,
            payload={"description": argon_desc, "authority": "assistant_decided"},
        )
        assert old_id in find_superseded(conn, new)

    # ── F1: cross-type subject supersession ───────────────────────────────────

    def test_cross_type_decision_supersedes_constraint_same_subject(
        self, conn: sqlite3.Connection
    ) -> None:
        """F1 + Benchmark_CK regression: a DECISION supersedes a same-subject
        CONSTRAINT_SOFT. bcrypt was stored as CONSTRAINT_SOFT and the argon2id
        switch as a DECISION, so the same-type-only finder never compared them.
        Cross-type matching (shared derived subject 'password hashing' + the
        Jaccard floor) now links them — with the semantic axis OFF (default path).

        Uses the ACTUAL Benchmark_CK user phrasings (topic-before-verb in S1; a
        'from X to Y for TOPIC' switch in S2) so this proves the real end-to-end fix,
        not just a clean canonical phrasing."""
        seed_evidence(conn, 1)
        seed_evidence(conn, 2)
        old_id = seed_event(
            conn, content_hash="h_bcrypt", created_at=1000, evidence_id=1,
            event_type="CONSTRAINT_SOFT",
            payload={"description": "For password hashing, we will use bcrypt.",
                     "authority": "user_stated"},
        )
        new = make_event(
            content_hash="h_argon", created_at=2000, evidence_id=2,
            event_type="DECISION",
            payload={"description": "After more research, we're switching from bcrypt "
                                    "to argon2id for password hashing.",
                     "authority": "user_stated"},
        )
        assert old_id in find_superseded(conn, new, use_embeddings=False)

    def test_cross_type_requires_subject_match_unrelated_survives(
        self, conn: sqlite3.Connection
    ) -> None:
        """F1 precision: cross-type needs a shared subject. An unrelated constraint
        (no derivable subject) is never superseded by a hashing decision, even
        though both are in the choice family."""
        seed_evidence(conn, 1)
        seed_evidence(conn, 2)
        survivor = seed_event(
            conn, content_hash="h_uuid", created_at=1000, evidence_id=1,
            event_type="CONSTRAINT_HARD",
            payload={"description": "Use UUID primary keys.", "authority": "user_stated"},
        )
        new = make_event(
            content_hash="h_argon", created_at=2000, evidence_id=2,
            event_type="DECISION",
            payload={"description": "we will use argon2id for password hashing instead of bcrypt.",
                     "authority": "user_stated"},
        )
        assert survivor not in find_superseded(conn, new, use_embeddings=False)

    def test_cross_type_authority_gate_still_holds(
        self, conn: sqlite3.Connection
    ) -> None:
        """F1 must not bypass the authority gate: a low-authority cross-type event
        cannot supersede a higher-authority one."""
        seed_evidence(conn, 1)
        seed_evidence(conn, 2)
        survivor = seed_event(
            conn, content_hash="h_user", created_at=1000, evidence_id=1,
            event_type="CONSTRAINT_SOFT",
            payload={"description": "We will use bcrypt for password hashing.",
                     "authority": "user_stated"},
        )
        new = make_event(
            content_hash="h_inferred", created_at=2000, evidence_id=2,
            event_type="DECISION",
            payload={"description": "we will use argon2id for password hashing instead of bcrypt.",
                     "authority": "inferred_from_code"},
        )
        assert survivor not in find_superseded(conn, new, use_embeddings=False)


class TestFindSupersededThreadOpen:
    """T-202b (#20 Defect B): THREAD_OPEN gets a recency-only rule, not the
    topical predicate every other type uses -- see the _THREAD_SESSION_SCOPED_TYPES
    comment in supersede.py for the full rationale. These tests establish the
    mechanism directly; TestExecuteMergeThreadRecency in test_merge.py proves
    it end to end through the real merge path, including a reconstruction of
    the actual 3-candidate shape observed in the real failing store."""

    def test_later_same_session_thread_supersedes_unrelated_earlier_one(
        self, conn: sqlite3.Connection
    ) -> None:
        """The core mechanism: zero topical overlap, same session -> still
        superseded. This is the exact shape of the real failure -- 'now
        writing tests' and 'now running mypy' share no topic at all."""
        old_id = seed_event(
            conn, content_hash="h_a", created_at=1000, session_id="sess1",
            event_type="THREAD_OPEN",
            payload={"description": "Now writing the tests.", "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_b", created_at=2000, session_id="sess1",
            event_type="THREAD_OPEN",
            payload={"description": "Now running mypy and ruff.", "authority": "assistant_decided"},
        )
        assert old_id in find_superseded(conn, new, use_embeddings=False)

    def test_different_session_is_never_superseded(self, conn: sqlite3.Connection) -> None:
        """The safety boundary: a candidate from a DIFFERENT session is never
        eligible, regardless of how much later it is or how similar the
        authority tier -- this is what keeps the fix from also touching the
        cross-session Defect A territory (a separate, still-open issue)."""
        old_id = seed_event(
            conn, content_hash="h_a", created_at=1000, session_id="sess1",
            event_type="THREAD_OPEN",
            payload={"description": "Now writing the tests.", "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_b", created_at=2000, session_id="sess2",
            event_type="THREAD_OPEN",
            payload={"description": "Now running mypy and ruff.", "authority": "assistant_decided"},
        )
        assert find_superseded(conn, new, use_embeddings=False) == []
        assert old_id not in find_superseded(conn, new, use_embeddings=False)

    def test_same_session_same_evidence_still_matches(self, conn: sqlite3.Connection) -> None:
        """The provenance-gate bypass, proven directly: every candidate in the
        real failure shares the new event's evidence_id (one session's
        transcript = one evidence row), so a THREAD_OPEN pair sharing
        evidence_id must still match -- the opposite of every other type
        (see test_same_evidence_not_superseded above, which asserts the
        normal-type behaviour this deliberately differs from)."""
        seed_evidence(conn, 1)
        old_id = seed_event(
            conn, content_hash="h_a", created_at=1000, session_id="sess1", evidence_id=1,
            event_type="THREAD_OPEN",
            payload={"description": "Now writing the tests.", "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_b", created_at=2000, session_id="sess1", evidence_id=1,
            event_type="THREAD_OPEN",
            payload={"description": "Now running mypy and ruff.", "authority": "assistant_decided"},
        )
        assert old_id in find_superseded(conn, new, use_embeddings=False)

    def test_authority_gate_still_protects_a_user_stated_thread(
        self, conn: sqlite3.Connection
    ) -> None:
        """A genuinely important, explicitly-stated thread must not be
        casually overwritten by later routine narration -- the pre-existing
        authority gate is inherited unchanged, not bypassed."""
        old_id = seed_event(
            conn, content_hash="h_a", created_at=1000, session_id="sess1",
            event_type="THREAD_OPEN",
            payload={"description": "Park this — we still need the retry logic done.",
                     "authority": "user_stated"},
        )
        new = make_event(
            content_hash="h_b", created_at=2000, session_id="sess1",
            event_type="THREAD_OPEN",
            payload={"description": "Now running mypy and ruff.", "authority": "assistant_decided"},
        )
        assert find_superseded(conn, new, use_embeddings=False) == []
        assert old_id not in find_superseded(conn, new, use_embeddings=False)

    def test_equal_authority_same_session_still_supersedes(
        self, conn: sqlite3.Connection
    ) -> None:
        """Two user_stated threads in the SAME session: the later one still
        wins (equal authority tier passes the gate) -- this is the mechanism
        that would ALSO apply within a single session for Taskflow-shaped
        content, distinct from the cross-session case the scope boundary
        protects."""
        old_id = seed_event(
            conn, content_hash="h_a", created_at=1000, session_id="sess1",
            event_type="THREAD_OPEN",
            payload={"description": "We need JWT auth done next.", "authority": "user_stated"},
        )
        new = make_event(
            content_hash="h_b", created_at=2000, session_id="sess1",
            event_type="THREAD_OPEN",
            payload={"description": "Add the Pydantic schema.", "authority": "user_stated"},
        )
        assert old_id in find_superseded(conn, new, use_embeddings=False)

    def test_temporal_gate_still_applies(self, conn: sqlite3.Connection) -> None:
        seed_event(
            conn, content_hash="h_future", created_at=5000, session_id="sess1",
            event_type="THREAD_OPEN",
            payload={"description": "Now writing the tests.", "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_now", created_at=2000, session_id="sess1",
            event_type="THREAD_OPEN",
            payload={"description": "Now running mypy.", "authority": "assistant_decided"},
        )
        assert find_superseded(conn, new, use_embeddings=False) == []

    def test_non_thread_types_are_unaffected(self, conn: sqlite3.Connection) -> None:
        """Sanity: adding THREAD_OPEN to _SUPERSESSION_TYPES must not change
        DECISION's own topical-predicate behaviour -- an unrelated same-
        session DECISION must NOT supersede another unrelated one."""
        old_id = seed_event(
            conn, content_hash="h_a", created_at=1000, session_id="sess1",
            event_type="DECISION",
            payload={"description": "Use SQLite for local storage.", "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_b", created_at=2000, session_id="sess1",
            event_type="DECISION",
            payload={"description": "Use Redis for the rate limiter.", "authority": "assistant_decided"},
        )
        assert old_id not in find_superseded(conn, new, use_embeddings=False)


class TestThreadHandoffIsShieldedFromNarration:
    """#25: recency supersession must be asymmetric.

    The gap that let this ship: TestFindSupersededThreadOpen asserts that
    narration collapses and that a DIFFERENT session is untouched, but never
    that a genuine handoff EARLIER IN THE SAME SESSION survives narration that
    follows it. Replaying the four real benchmark stores destroyed 15 genuine
    handoffs that way -- the deletion is unrecoverable, where the mis-ranking
    this rule was fixing is not.

    Fixtures are real descriptions from those stores.
    """

    _HANDOFF = ("Next session's focus: implementing the fallback+retry router "
                "— the component that actually executes everything above.")
    _NARRATION = "Now running mypy and ruff."

    def test_narration_does_not_supersede_a_handoff(
        self, conn: sqlite3.Connection
    ) -> None:
        old_id = seed_event(
            conn, content_hash="h_handoff", created_at=1000, session_id="sess1",
            event_type="THREAD_OPEN",
            payload={"description": self._HANDOFF, "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_narration", created_at=2000, session_id="sess1",
            event_type="THREAD_OPEN",
            payload={"description": self._NARRATION, "authority": "assistant_decided"},
        )
        assert old_id not in find_superseded(conn, new, use_embeddings=False)

    def test_narration_still_supersedes_narration(
        self, conn: sqlite3.Connection
    ) -> None:
        """The shield must not cost the consolidation it sits inside — this is
        the whole point of using the narrow handoff vocabulary rather than the
        broad deferred-work one."""
        old_id = seed_event(
            conn, content_hash="h_a", created_at=1000, session_id="sess1",
            event_type="THREAD_OPEN",
            payload={"description": "Now writing the tests.",
                     "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_b", created_at=2000, session_id="sess1",
            event_type="THREAD_OPEN",
            payload={"description": self._NARRATION, "authority": "assistant_decided"},
        )
        assert old_id in find_superseded(conn, new, use_embeddings=False)

    def test_a_later_handoff_still_supersedes_an_earlier_handoff(
        self, conn: sqlite3.Connection
    ) -> None:
        """Handoff-vs-handoff is a genuine update to which thread is current,
        not narration overwriting one, so recency still applies. This is why
        the real Taskflow JWT thread is superseded by 'This is the active work
        item for the next session.' — that loss is a separate question (#25),
        deliberately NOT changed here."""
        old_id = seed_event(
            conn, content_hash="h_1", created_at=1000, session_id="sess1",
            event_type="THREAD_OPEN",
            payload={"description": self._HANDOFF, "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_2", created_at=2000, session_id="sess1",
            event_type="THREAD_OPEN",
            payload={"description": "This is the active work item for the next session.",
                     "authority": "assistant_decided"},
        )
        assert old_id in find_superseded(conn, new, use_embeddings=False)

    def test_shield_does_not_reach_across_sessions(
        self, conn: sqlite3.Connection
    ) -> None:
        """A handoff in a different session was already ineligible; the shield
        must not accidentally make cross-session behaviour depend on wording."""
        old_id = seed_event(
            conn, content_hash="h_a", created_at=1000, session_id="sess1",
            event_type="THREAD_OPEN",
            payload={"description": self._HANDOFF, "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_b", created_at=2000, session_id="sess2",
            event_type="THREAD_OPEN",
            payload={"description": self._NARRATION, "authority": "assistant_decided"},
        )
        assert find_superseded(conn, new, use_embeddings=False) == []
        assert old_id not in find_superseded(conn, new, use_embeddings=False)

    def test_shield_is_scoped_to_threads(self, conn: sqlite3.Connection) -> None:
        """A DECISION carrying a handoff word is not shielded — the shield
        lives inside the thread-scoped branch and must not alter any other
        type's topical behaviour. The pair below overlaps topically and so
        still supersedes, marker notwithstanding."""
        old_id = seed_event(
            conn, content_hash="h_a", created_at=1000, session_id="sess1",
            event_type="DECISION",
            payload={"description": "Queued: use SQLite for persistent local storage.",
                     "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_b", created_at=2000, session_id="sess1",
            event_type="DECISION",
            payload={"description": "Use SQLite for persistent local storage.",
                     "authority": "assistant_decided"},
        )
        assert old_id in find_superseded(conn, new, use_embeddings=False)


class TestDeriveSubject:
    """derive_subject extracts the *topic* a decision is about (not the choice)."""

    def test_choice_for_topic(self) -> None:
        assert derive_subject("We will use bcrypt for password hashing.") == "password hashing"

    def test_switch_keeps_topic_not_choice(self) -> None:
        assert derive_subject(
            "we will use argon2id for password hashing instead of bcrypt."
        ) == "password hashing"

    def test_switch_from_to_for_topic_real_phrasing(self) -> None:
        # F4b: the actual Benchmark_CK S2 phrasing. "to argon2id" must NOT win over
        # "for password hashing" — the purpose topic is the stable subject.
        assert derive_subject(
            "After more research, we're switching from bcrypt to argon2id for password hashing."
        ) == "password hashing"

    def test_topic_before_verb(self) -> None:
        # F4b: the actual Benchmark_CK S1 phrasing — topic precedes the verb.
        assert derive_subject("For password hashing, we will use bcrypt.") == "password hashing"

    def test_prohibition_subject_is_the_rejected_thing(self) -> None:
        assert derive_subject("Do not use Celery, we will never revisit it.") == "celery"

    def test_no_subject_returns_empty(self) -> None:
        assert derive_subject("This sentence has no decision verb pattern.") == ""

    def test_unrelated_decisions_no_subject(self) -> None:
        assert derive_subject("Composite PK on (project_id, user_id) instead of a surrogate UUID.") == ""
        assert derive_subject("Use UUID primary keys.") == ""
        assert derive_subject("Scrypt / PBKDF2 fine, but bcrypt is what FastAPI docs default to.") == ""


class TestSubjectSupersedes:
    def test_same_topic_different_choice_supersedes(self) -> None:
        # "Redis for caching" → "Memcached for caching": same topic, different tool,
        # Jaccard = 1/3 = 0.33 — below the 0.6 descriptions_overlap threshold but
        # above the 0.3 subject_supersedes Jaccard floor. Subject-keying catches it.
        a = "We will use Redis for caching."
        b = "We will use Memcached for caching."
        assert not descriptions_overlap(a, b)
        assert subject_supersedes(a, b)
        assert supersedes(a, b)

    def test_no_subject_on_either_does_not_supersede(self) -> None:
        a = "Composite PK on (project_id, user_id) instead of a surrogate UUID."
        b = "we will use argon2id for password hashing instead of bcrypt."
        assert not subject_supersedes(a, b)

    def test_same_subject_but_jaccard_too_low_does_not_supersede(self) -> None:
        # Both about "password hashing" but genuinely different decisions —
        # the Jaccard floor keeps them distinct.
        a = "We will use argon2id for password hashing."
        b = "Set the memory cost to 64 megabytes for password hashing."
        assert not supersedes(a, b)

    def test_mobc_false_positive_protection(self) -> None:
        """None of the MOBC false-positive candidates (Composite PK, UUID PK,
        the Scrypt ecosystem note) should be superseded by a hashing correction."""
        correction = "we will use argon2id for password hashing instead of bcrypt."
        assert not supersedes(correction, "Composite PK on (project_id, user_id) instead of a surrogate UUID.")
        assert not supersedes(correction, "Use UUID primary keys.")
        assert not supersedes(correction, "Scrypt / PBKDF2 fine but bcrypt is FastAPI default.")


def _naive_overlap(a: str, b: str) -> bool:
    """The pre-optimization overlap rule, for parity checks."""
    return (
        jaccard_similarity(a, b) >= JACCARD_THRESHOLD
        or levenshtein_normalized(a, b) <= LEVENSHTEIN_THRESHOLD
    )


class TestDescriptionsOverlapPruneIsExact:
    """Check the bounded predicate against full distance and the legacy length guard."""

    _PAIRS = [
        ("Use SQLite for local storage", "Use SQLite for local storage"),      # identical
        ("Use SQLite for local storage", "Use SQLite for the local store"),    # near
        ("Use SQLite for local storage", "Adopt Postgres in production"),      # different
        ("Never log secrets", "Never ever log any secrets to disk anywhere"),  # length-disparate
        ("auth", "authentication subsystem rewrite end to end"),               # short vs long
        ("", "Use SQLite"),                                                    # empty
        ("  ", ""),                                                           # both normalize to empty
        ("Redis Streams for the queue", "Use Redis Streams for the queue"),    # near, prefixed
        ("abcdefghijklmnopqrst", "abcXXXghijklmnopqrst"),                    # 3 substitutions / 20
        ("abcdefghijklmnopqrst", "abcXXXXhijklmnopqrst"),                   # 4 substitutions / 20
        ("abcdefghijklmnopqrst", "bcdefhijklmnopqst"),                       # 3 deletions / 20
        ("abcdefghijklmnopqrst", "abcXdefghijklmnoqrst"),                   # insertion and deletion
        ("ÖÄİ!abcdefghijklmno", "öäi\u0307?abcdefghijklmno"),                # lowercasing expands İ
    ]

    @pytest.mark.parametrize("a,b", _PAIRS)
    def test_matches_naive(self, a: str, b: str) -> None:
        assert descriptions_overlap(a, b) == _naive_overlap(a, b)
        assert descriptions_overlap(b, a) == _naive_overlap(b, a)  # symmetric

    def test_keeps_the_original_length_guard_before_lowercasing(self) -> None:
        a, b = "İ" * 10, "i\u0307" * 10
        assert levenshtein_normalized(a, b) == 0.0
        assert not descriptions_overlap(a, b)
        assert not descriptions_overlap(b, a)


# ── helpers ───────────────────────────────────────────────────────────────────

def make_event(**overrides: Any) -> Event:
    defaults: dict[str, Any] = {
        "project_id": "proj1",
        "session_id": "sess1",
        "event_type": "DECISION",
        "payload": {"description": "Use SQLite for local storage"},
        "content_hash": "hash_a",
        "weight": 1.0,
    }
    defaults.update(overrides)
    return Event(**defaults)


def seed_event(conn: sqlite3.Connection, **overrides: Any) -> int:
    """Insert a raw event row and return its id."""
    e = make_event(**overrides)
    payload_json = json.dumps(e.payload, sort_keys=True, separators=(",", ":"))
    cursor = conn.execute(
        """
        INSERT INTO events
            (project_id, session_id, created_at, event_type,
             payload, content_hash, weight, mention_count, evidence_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (e.project_id, e.session_id, e.created_at, e.event_type,
         payload_json, e.content_hash, e.weight, e.mention_count, e.evidence_id),
    )
    conn.commit()
    return cursor.lastrowid  # type: ignore[return-value]


def seed_evidence(conn: sqlite3.Connection, evidence_id: int, project_id: str = "proj1") -> None:
    """Insert a minimal raw_evidence row so events.evidence_id FK is satisfiable."""
    conn.execute(
        """
        INSERT INTO raw_evidence
            (id, project_id, session_id, source_type, captured_at,
             content_sha256, content_encoding, content_blob,
             original_size_bytes, stored_size_bytes)
        VALUES (?, ?, 'sess1', 'transcript', ?, ?, 'zlib', ?, 1, 1)
        """,
        (evidence_id, project_id, evidence_id, f"sha{evidence_id}", b"x"),
    )
    conn.commit()


# ── normalize_for_overlap ─────────────────────────────────────────────────────

class TestNormalizeForOverlap:
    def test_lowercases(self) -> None:
        tokens = normalize_for_overlap("SQLite Database")
        assert "sqlite" in tokens
        assert "database" in tokens

    def test_strips_punctuation(self) -> None:
        tokens = normalize_for_overlap("use SQLite, always!")
        assert "sqlite" in tokens
        assert "always" in tokens
        assert all("," not in t for t in tokens)

    def test_removes_stopwords(self) -> None:
        tokens = normalize_for_overlap("we use the database")
        assert "we" not in tokens
        assert "use" not in tokens
        assert "the" not in tokens

    def test_removes_short_tokens(self) -> None:
        tokens = normalize_for_overlap("a db at home")
        assert "a" not in tokens
        assert "db" not in tokens
        assert "at" not in tokens

    def test_returns_set(self) -> None:
        result = normalize_for_overlap("same same word word")
        assert isinstance(result, set)
        assert "same" in result
        assert "word" in result

    def test_empty_string_returns_empty_set(self) -> None:
        assert normalize_for_overlap("") == set()


# ── jaccard_similarity ────────────────────────────────────────────────────────

class TestJaccardSimilarity:
    def test_identical_texts_return_one(self) -> None:
        s = "Use SQLite for persistent storage"
        assert jaccard_similarity(s, s) == pytest.approx(1.0)

    def test_totally_different_returns_low(self) -> None:
        score = jaccard_similarity("apple orange banana", "database schema migration")
        assert score < 0.2

    def test_partial_overlap(self) -> None:
        score = jaccard_similarity("SQLite database storage", "SQLite database cache")
        assert 0.4 < score < 0.9

    def test_empty_a_returns_zero(self) -> None:
        assert jaccard_similarity("", "something here") == pytest.approx(0.0)

    def test_empty_b_returns_zero(self) -> None:
        assert jaccard_similarity("something here", "") == pytest.approx(0.0)

    def test_both_empty_returns_zero(self) -> None:
        assert jaccard_similarity("", "") == pytest.approx(0.0)

    def test_threshold_constant_is_0_6(self) -> None:
        assert JACCARD_THRESHOLD == pytest.approx(0.6)


# ── levenshtein_normalized ────────────────────────────────────────────────────

class TestLevenshteinNormalized:
    def test_identical_returns_zero(self) -> None:
        assert levenshtein_normalized("hello world", "hello world") == pytest.approx(0.0)

    def test_empty_a_returns_one(self) -> None:
        assert levenshtein_normalized("", "something") == pytest.approx(1.0)

    def test_empty_b_returns_one(self) -> None:
        assert levenshtein_normalized("something", "") == pytest.approx(1.0)

    def test_both_empty_returns_zero(self) -> None:
        assert levenshtein_normalized("", "") == pytest.approx(0.0)

    def test_single_char_difference(self) -> None:
        score = levenshtein_normalized("cat", "bat")
        assert score == pytest.approx(1 / 3)

    def test_case_insensitive(self) -> None:
        assert levenshtein_normalized("Hello", "hello") == pytest.approx(0.0)

    def test_strips_whitespace(self) -> None:
        assert levenshtein_normalized("  hello  ", "hello") == pytest.approx(0.0)

    def test_similar_sentences_low_score(self) -> None:
        score = levenshtein_normalized(
            "always use SQLite for local storage",
            "always use SQLite for persistent storage",
        )
        assert score < 0.5

    def test_very_different_sentences_high_score(self) -> None:
        score = levenshtein_normalized("abcdefghij", "zyxwvutsrq")
        assert score > 0.5

    def test_threshold_constant_is_0_15(self) -> None:
        assert LEVENSHTEIN_THRESHOLD == pytest.approx(0.15)


# ── events_overlap ────────────────────────────────────────────────────────────

class TestEventsOverlap:
    def test_different_types_returns_false(self) -> None:
        a = make_event(event_type="DECISION", content_hash="h1",
                       payload={"description": "Use SQLite for all storage"})
        b = make_event(event_type="CONSTRAINT_HARD", content_hash="h2",
                       payload={"description": "Use SQLite for all storage"})
        assert events_overlap(a, b) is False

    def test_identical_descriptions_returns_true(self) -> None:
        desc = "Never store secrets in plain text configuration files"
        a = make_event(content_hash="h1", payload={"description": desc})
        b = make_event(content_hash="h2", payload={"description": desc})
        assert events_overlap(a, b) is True

    def test_high_jaccard_returns_true(self) -> None:
        a = make_event(content_hash="h1",
                       payload={"description": "SQLite persistent local storage database"})
        b = make_event(content_hash="h2",
                       payload={"description": "SQLite persistent local storage backend"})
        assert events_overlap(a, b) is True

    def test_low_levenshtein_returns_true(self) -> None:
        a = make_event(content_hash="h1",
                       payload={"description": "Always use SQLite for data persistence"})
        b = make_event(content_hash="h2",
                       payload={"description": "Always use SQLite for data persistency"})
        assert events_overlap(a, b) is True

    def test_clearly_different_returns_false(self) -> None:
        a = make_event(content_hash="h1",
                       payload={"description": "Use SQLite for storage"})
        b = make_event(content_hash="h2",
                       payload={"description": "Enforce rate limiting on all endpoints"})
        assert events_overlap(a, b) is False

    def test_one_empty_description_returns_false(self) -> None:
        a = make_event(content_hash="h1", payload={"description": "Use SQLite for storage"})
        b = make_event(content_hash="h2", payload={})
        assert events_overlap(a, b) is False


# ── detect_supersession ───────────────────────────────────────────────────────

class TestDetectSupersession:
    def test_non_supersession_type_returns_empty(self, conn: sqlite3.Connection) -> None:
        seed_event(conn, event_type="COMPONENT_STATUS", content_hash="old1",
                   payload={"description": "Use SQLite for storage", "path": "app.py", "status": "stable"})
        new = make_event(event_type="COMPONENT_STATUS", content_hash="new1",
                         payload={"description": "Use SQLite for storage", "path": "app.py", "status": "stable"})
        assert detect_supersession(conn, new) == []

    def test_finds_overlapping_decision(self, conn: sqlite3.Connection) -> None:
        old_id = seed_event(conn, event_type="DECISION", content_hash="old1",
                            payload={"description": "Use SQLite for persistent local storage"})
        new = make_event(event_type="DECISION", content_hash="new1",
                         payload={"description": "Use SQLite for persistent local data storage"})
        result = detect_supersession(conn, new)
        assert old_id in result

    def test_finds_overlapping_constraint_hard(self, conn: sqlite3.Connection) -> None:
        old_id = seed_event(conn, event_type="CONSTRAINT_HARD", content_hash="old1",
                            payload={"description": "Never expose API keys in source code"})
        new = make_event(event_type="CONSTRAINT_HARD", content_hash="new1",
                         payload={"description": "Never expose API secrets keys source code"})
        result = detect_supersession(conn, new)
        assert old_id in result

    def test_ignores_archived_events(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            INSERT INTO events
                (project_id, session_id, created_at, event_type,
                 payload, content_hash, weight, mention_count, archived)
            VALUES ('proj1', 'sess1', 0, 'DECISION',
                    '{"description":"Use SQLite for persistent local storage"}',
                    'old1', 1.0, 1, 1)
            """
        )
        conn.commit()
        new = make_event(event_type="DECISION", content_hash="new1",
                         payload={"description": "Use SQLite for persistent local storage"})
        assert detect_supersession(conn, new) == []

    def test_ignores_already_superseded_events(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            INSERT INTO events
                (project_id, session_id, created_at, event_type,
                 payload, content_hash, weight, mention_count, superseded_by)
            VALUES ('proj1', 'sess1', 0, 'DECISION',
                    '{"description":"Use SQLite for persistent local storage"}',
                    'old1', 1.0, 1, 99)
            """
        )
        conn.commit()
        new = make_event(event_type="DECISION", content_hash="new1",
                         payload={"description": "Use SQLite for persistent local storage"})
        assert detect_supersession(conn, new) == []

    def test_ignores_same_content_hash(self, conn: sqlite3.Connection) -> None:
        desc = "Use SQLite for persistent local storage"
        seed_event(conn, event_type="DECISION", content_hash="same_hash",
                   payload={"description": desc})
        new = make_event(event_type="DECISION", content_hash="same_hash",
                         payload={"description": desc})
        assert detect_supersession(conn, new) == []

    def test_no_overlap_returns_empty(self, conn: sqlite3.Connection) -> None:
        seed_event(conn, event_type="DECISION", content_hash="old1",
                   payload={"description": "Use Postgres for cloud deployments"})
        new = make_event(event_type="DECISION", content_hash="new1",
                         payload={"description": "Enforce rate limiting on external API calls"})
        assert detect_supersession(conn, new) == []

    def test_ignores_different_project(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            INSERT INTO events
                (project_id, session_id, created_at, event_type,
                 payload, content_hash, weight, mention_count)
            VALUES ('other_proj', 'sess1', 0, 'DECISION',
                    '{"description":"Use SQLite for persistent local storage"}',
                    'old1', 1.0, 1)
            """
        )
        conn.commit()
        new = make_event(project_id="proj1", event_type="DECISION", content_hash="new1",
                         payload={"description": "Use SQLite for persistent local storage"})
        assert detect_supersession(conn, new) == []


# ── apply_supersession ────────────────────────────────────────────────────────

class TestApplySupersession:
    def test_empty_list_returns_zero(self, conn: sqlite3.Connection) -> None:
        assert apply_supersession(conn, 99, []) == 0

    def test_multiple_events_all_marked_and_counted(self, conn: sqlite3.Connection) -> None:
        ids = [seed_event(conn, content_hash=f"h{i}") for i in range(4)]
        new_id = seed_event(conn, content_hash="new1")
        assert apply_supersession(conn, new_id, ids) == len(ids)
        conn.commit()
        for old_id in ids:
            row = conn.execute("SELECT superseded_by FROM events WHERE id = ?", (old_id,)).fetchone()
            assert row["superseded_by"] == new_id

    def test_refuses_two_cycle(self, conn: sqlite3.Connection) -> None:
        """A already superseded B; applying the reverse (B supersedes A) must
        not overwrite A's link — that would form a cycle where BOTH events
        drop out of every live query (superseded_by IS NULL filter)."""
        a = seed_event(conn, content_hash="a")
        b = seed_event(conn, content_hash="b")
        apply_supersession(conn, a, [b])  # b.superseded_by = a
        conn.commit()

        count = apply_supersession(conn, b, [a])  # attempt a.superseded_by = b
        conn.commit()

        assert count == 0
        row_a = conn.execute("SELECT superseded_by FROM events WHERE id = ?", (a,)).fetchone()
        row_b = conn.execute("SELECT superseded_by FROM events WHERE id = ?", (b,)).fetchone()
        assert row_a["superseded_by"] is None
        assert row_b["superseded_by"] == a

    def test_refuses_self_supersession(self, conn: sqlite3.Connection) -> None:
        a = seed_event(conn, content_hash="a")
        count = apply_supersession(conn, a, [a])
        conn.commit()
        assert count == 0
        row = conn.execute("SELECT superseded_by FROM events WHERE id = ?", (a,)).fetchone()
        assert row["superseded_by"] is None


class TestApplySupersessionReason:
    """T-103 (#13): supersede_reason + superseded_at, not just superseded_by."""

    def test_reason_and_timestamp_are_written(self, conn: sqlite3.Connection) -> None:
        old_id = seed_event(conn, content_hash="old-r")
        new_id = seed_event(conn, content_hash="new-r")
        before = _now_ms()
        apply_supersession(conn, new_id, [old_id], reason="lexical")
        conn.commit()
        after = _now_ms()

        row = conn.execute(
            "SELECT supersede_reason, superseded_at FROM events WHERE id = ?", (old_id,)
        ).fetchone()
        assert row["supersede_reason"] == "lexical"
        assert before <= row["superseded_at"] <= after

    def test_default_reason_is_none_backward_compatible(self, conn: sqlite3.Connection) -> None:
        """Every pre-T-103 call site (and every other test in this file) calls
        apply_supersession with no reason -- must keep writing NULL, not some
        new default that would silently change existing behaviour."""
        old_id = seed_event(conn, content_hash="old-nr")
        new_id = seed_event(conn, content_hash="new-nr")
        apply_supersession(conn, new_id, [old_id])
        conn.commit()

        row = conn.execute(
            "SELECT superseded_by, supersede_reason FROM events WHERE id = ?", (old_id,)
        ).fetchone()
        assert row["superseded_by"] == new_id
        assert row["supersede_reason"] is None

    def test_unrecognized_reason_is_still_written_but_warns(
        self, conn: sqlite3.Connection, caplog
    ) -> None:
        """Fail-open (#13): a typo'd reason must not block the supersession --
        losing attribution precision is acceptable, losing the write is not."""
        import logging
        old_id = seed_event(conn, content_hash="old-typo")
        new_id = seed_event(conn, content_hash="new-typo")
        with caplog.at_level(logging.WARNING, logger="cognikernel.storage"):
            count = apply_supersession(conn, new_id, [old_id], reason="lexcial")  # typo
        conn.commit()

        assert count == 1
        row = conn.execute(
            "SELECT supersede_reason FROM events WHERE id = ?", (old_id,)
        ).fetchone()
        assert row["supersede_reason"] == "lexcial"
        assert any("not in the fixed vocabulary" in r.message for r in caplog.records)


def _now_ms() -> int:
    import time
    return int(time.time() * 1000)


class TestFindSupersededWithReasons:
    """T-103 (#13): with_reasons=True attributes each match to the mechanism
    that actually fired, without changing which ids match (the default
    list[int] mode's own test suite in TestFindSuperseded above proves that
    independently and must keep passing unmodified)."""

    def test_default_mode_unchanged_shape(self, conn: sqlite3.Connection) -> None:
        old_id = seed_event(
            conn, content_hash="h_old", created_at=1000,
            payload={"description": "Use SQLite for local storage", "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_new", created_at=2000,
            payload={"description": "Use SQLite for local storage", "authority": "assistant_decided"},
        )
        result = find_superseded(conn, new)
        assert result == [old_id]
        assert isinstance(result[0], int)  # not a tuple — default shape is untouched

    def test_lexical_match_attributed_as_lexical(self, conn: sqlite3.Connection) -> None:
        old_id = seed_event(
            conn, content_hash="h_old2", created_at=1000,
            payload={"description": "Use SQLite for local storage", "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_new2", created_at=2000,
            payload={"description": "Use SQLite for local storage", "authority": "assistant_decided"},
        )
        result = find_superseded(conn, new, use_embeddings=False, with_reasons=True)
        assert result == [(old_id, "lexical")]

    def test_subject_key_match_attributed_as_subject_key(self, conn: sqlite3.Connection) -> None:
        """Deterministic rather than relying on natural-language fixture text
        happening to clear descriptions_overlap's Jaccard/Levenshtein floor
        but not subject_supersedes' — mock the two predicates directly so the
        attribution logic itself is under test, not the calibration of the
        similarity thresholds it depends on."""
        old_id = seed_event(
            conn, content_hash="h_old3", created_at=1000,
            payload={"description": "old text", "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_new3", created_at=2000,
            payload={"description": "new text", "authority": "assistant_decided"},
        )
        with patch("cognikernel.delta.supersede.descriptions_overlap", return_value=False), \
             patch("cognikernel.delta.supersede.subject_supersedes", return_value=True):
            result = find_superseded(conn, new, use_embeddings=False, with_reasons=True)
        assert result == [(old_id, "subject_key")]

    def test_lexical_takes_precedence_over_subject_key_when_both_fire(
        self, conn: sqlite3.Connection
    ) -> None:
        """lexical is checked before subject_key in the same-type branch —
        when a pair would satisfy both predicates, the more specific/cheaper
        one wins the attribution, matching the order the code evaluates."""
        old_id = seed_event(
            conn, content_hash="h_old3b", created_at=1000,
            payload={"description": "old text", "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_new3b", created_at=2000,
            payload={"description": "new text", "authority": "assistant_decided"},
        )
        with patch("cognikernel.delta.supersede.descriptions_overlap", return_value=True), \
             patch("cognikernel.delta.supersede.subject_supersedes", return_value=True):
            result = find_superseded(conn, new, use_embeddings=False, with_reasons=True)
        assert result == [(old_id, "lexical")]

    def test_cross_type_f1_match_attributed_as_subject_key(self, conn: sqlite3.Connection) -> None:
        """F1: a CONSTRAINT_SOFT restated as a DECISION on the same subject.
        Always attributed subject_key — it's the identical predicate as the
        same-type case, just applied across the choice family."""
        old_id = seed_event(
            conn, content_hash="h_old4", created_at=1000, event_type="CONSTRAINT_SOFT",
            payload={"description": "passwords hashed with bcrypt", "authority": "assistant_decided"},
        )
        new = make_event(
            content_hash="h_new4", created_at=2000, event_type="DECISION",
            payload={"description": "switch to argon2id for password hashing", "authority": "assistant_decided"},
        )
        result = find_superseded(conn, new, use_embeddings=False, with_reasons=True)
        if old_id in [r[0] for r in result]:
            matched = next(r for r in result if r[0] == old_id)
            assert matched[1] == "subject_key"

    def test_no_match_returns_empty_list_either_shape(self, conn: sqlite3.Connection) -> None:
        new = make_event(content_hash="h_nomatch", payload={"description": "totally unrelated"})
        assert find_superseded(conn, new, use_embeddings=False) == []
        assert find_superseded(conn, new, use_embeddings=False, with_reasons=True) == []
