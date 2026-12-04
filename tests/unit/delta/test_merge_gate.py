"""The quality gate must run on the REAL write path.

execute_merge is what session_end, process_jobs and rebuild_from_raw all call.
persist_events has no production callers at all — the plan asserted it was "the
one function every extraction path reaches", which was wrong. These tests pin
the gate to the path that actually stores events.
"""
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from cognikernel.delta.merge import execute_merge
from cognikernel.model import Event
from cognikernel.storage.connection import get_connection
from cognikernel.storage.evidence import store_evidence
from cognikernel.storage.quality_telemetry import get_rule_counts


def _event(event_type: str, description: str, chash: str, **payload) -> Event:
    return Event(
        project_id="p",
        session_id="s",
        event_type=event_type,
        payload={"description": description, **payload},
        content_hash=chash,
        weight=1.0,
    )


def _stored(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]


class TestGateOnMergePath:
    def test_boilerplate_is_not_merged(self, conn: sqlite3.Connection) -> None:
        execute_merge(conn, "s", [
            _event("CONSTRAINT_HARD",
                   "Pick up the last task as if the break never happened.", "a"),
        ])
        assert _stored(conn) == 0

    def test_interrogative_constraint_is_not_merged(self, conn: sqlite3.Connection) -> None:
        execute_merge(conn, "s", [
            _event("CONSTRAINT_HARD", "Should we just bring in Celery?", "b"),
        ])
        assert _stored(conn) == 0

    def test_clean_event_is_merged(self, conn: sqlite3.Connection) -> None:
        stats = execute_merge(conn, "s", [
            _event("DECISION", "The dispatcher retries twice.", "c"),
        ])
        assert _stored(conn) == 1
        assert stats["inserted"] == 1

    def test_subject_less_is_merged_but_demoted(self, conn: sqlite3.Connection) -> None:
        execute_merge(conn, "s", [
            _event("DECISION", "It must not take down the pipeline.", "d"),
        ])
        row = conn.execute("SELECT payload, weight FROM events").fetchone()
        assert row is not None
        assert "context_dependent" in row[0]
        assert row[1] < 1.0

    def test_rejection_is_counted_in_telemetry(self, conn: sqlite3.Connection) -> None:
        execute_merge(conn, "s", [
            _event("CONSTRAINT_HARD",
                   "Pick up the last task as if the break never happened.", "e"),
        ])
        assert any(c["rule_id"] == "D4" for c in get_rule_counts(conn, "p"))

    def test_all_rejected_still_returns_valid_stats(self, conn: sqlite3.Connection) -> None:
        stats = execute_merge(conn, "s", [
            _event("CONSTRAINT_HARD", "Should we use Celery?", "f"),
        ])
        assert stats["inserted"] == 0
        assert set(stats) >= {"inserted", "updated", "superseded", "cascaded", "archived"}

    def test_mixed_batch_keeps_the_good_one(self, conn: sqlite3.Connection) -> None:
        execute_merge(conn, "s", [
            _event("CONSTRAINT_HARD", "Should we use Celery?", "g"),
            _event("DECISION", "Use Postgres for the queue.", "h"),
        ])
        assert _stored(conn) == 1
        row = conn.execute("SELECT payload FROM events").fetchone()
        assert "Postgres" in row[0]

    def test_aborted_merge_rolls_back_rejection_counter_and_receipt(self, conn, monkeypatch):
        evidence_id = store_evidence(conn, "p", "s", "transcript", b"fixture")
        candidate = _event("CONSTRAINT_HARD", "Pick up the last task as if the break never happened.", "h")
        candidate.evidence_id = evidence_id

        def abort(*_):
            raise RuntimeError("after verdict")

        with monkeypatch.context() as patch:
            patch.setattr("cognikernel.delta.merge.apply_decay_pass", abort)
            with pytest.raises(RuntimeError, match="after verdict"):
                execute_merge(conn, "s", [candidate])

        assert get_rule_counts(conn, "p") == []
        assert conn.execute("SELECT COUNT(*) FROM evidence_merge_receipts").fetchone()[0] == 0
        assert execute_merge(conn, "s", [candidate])["rejected"] == 1
        assert get_rule_counts(conn, "p") == [{"rule_id": "D4", "total": 1}]

    def test_concurrent_retries_cannot_both_apply_merge_effects(self, tmp_db):
        with get_connection(tmp_db) as conn:
            evidence_id = store_evidence(conn, "p", "s", "transcript", b"fixture")
        start = Barrier(2)

        def merge_once():
            candidate = _event(
                "CONSTRAINT_HARD", "Pick up the last task as if the break never happened.", "h"
            )
            candidate.evidence_id = evidence_id
            with get_connection(tmp_db) as conn:
                start.wait(timeout=10)
                return execute_merge(conn, "s", [candidate])["rejected"]

        with ThreadPoolExecutor(max_workers=2) as pool:
            attempts = [pool.submit(merge_once) for _ in range(2)]
            assert sorted(attempt.result(timeout=40) for attempt in attempts) == [0, 1]
        with get_connection(tmp_db) as conn:
            assert get_rule_counts(conn, "p") == [{"rule_id": "D4", "total": 1}]

    def test_empty_capture_records_a_receipt(self, conn):
        evidence_id = store_evidence(conn, "p", "s", "transcript", b"fixture")

        stats = execute_merge(conn, "s", [], evidence_id=evidence_id)

        assert all(count == 0 for count in stats.values())
        assert conn.execute("SELECT evidence_id FROM evidence_merge_receipts").fetchone()[0] == evidence_id

    def test_embedding_error_that_aborts_sqlite_cannot_continue_the_merge(self, conn, monkeypatch):
        evidence_id = store_evidence(conn, "p", "s", "transcript", b"fixture")
        candidate = _event("DECISION", "Use Postgres for the queue.", "a")
        candidate.evidence_id = evidence_id
        conn.execute(
            "CREATE TRIGGER fail_embedding BEFORE INSERT ON event_embeddings "
            "BEGIN SELECT RAISE(ROLLBACK, 'embedding write aborted the transaction'); END"
        )

        def write_embedding(conn, event_id, *_):
            conn.execute(
                "INSERT INTO event_embeddings (event_id, model_version, dim, vector, created_at) "
                "VALUES (?, 'fixture', 1, X'00000000', 0)",
                (event_id,),
            )

        with monkeypatch.context() as patch:
            patch.setattr("cognikernel.embedding.model.embed_text", lambda _: object())
            patch.setattr("cognikernel.embedding.store.upsert_embedding", write_embedding)
            with pytest.raises(sqlite3.IntegrityError, match="embedding write aborted the transaction"):
                execute_merge(conn, "s", [candidate])

        assert _stored(conn) == 0
        assert conn.execute("SELECT COUNT(*) FROM evidence_merge_receipts").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM session_decay_receipts").fetchone()[0] == 0
