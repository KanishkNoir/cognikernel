"""Tests for cognikernel.delta.merge."""
from __future__ import annotations

import json
import sqlite3
from typing import Any
from unittest.mock import patch

import pytest

from cognikernel.delta.decay import DECAY_FACTOR
from cognikernel.delta.merge import execute_merge, merge_event
from cognikernel.storage.connection import get_connection
from cognikernel.storage.evidence import store_evidence
from cognikernel.storage.events import Event, MAX_EVENT_WEIGHT, WEIGHT_INCREMENT_ON_DEDUP, insert_event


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


def get_row(conn: sqlite3.Connection, content_hash: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM events WHERE content_hash = ?", (content_hash,)
    ).fetchone()


def test_verbatim_echo_with_a_different_hash_keeps_the_original_claim(conn: sqlite3.Connection) -> None:
    original = make_event(session_id="old", content_hash="old-hash")
    restatement = make_event(
        session_id="new", content_hash="new-hash",
        payload={"description": "Use SQLite  for local storage"},
    )
    execute_merge(conn, "old", [original])
    execute_merge(conn, "new", [restatement])

    row = get_row(conn, "old-hash")
    assert row["mention_count"] == 2
    assert row["superseded_by"] is None
    assert get_row(conn, "new-hash") is None


@pytest.mark.parametrize("same_hash", [True, False])
def test_legacy_worker_rule_cannot_absorb_human_rule(conn, same_hash):
    desc = "Never use SQLite for shared production storage"
    evidence = store_evidence(conn, "proj1", "worker", "codex_rollout", desc,
                              metadata={"swarm_parent": "lead"})
    legacy = make_event(session_id="worker", evidence_id=evidence, event_type="CONSTRAINT_HARD",
                        payload={"description": desc, "authority": "assistant_decided"})
    legacy_id = insert_event(conn, legacy)
    from cognikernel.storage.reports import record_report

    record_report(conn, "proj1", legacy_id, report_id="legacy-report", kind="unknown")
    human_evidence = store_evidence(conn, "proj1", "human", "transcript", desc)
    human = make_event(session_id="human", event_type="CONSTRAINT_HARD", evidence_id=human_evidence,
                       content_hash=legacy.content_hash if same_hash else "human-hash",
                       payload={"description": desc, "authority": "user_stated"})
    execute_merge(conn, "human", [human])
    assert human.id != legacy_id
    assert get_row(conn, human.content_hash)["id"] == human.id
    if same_hash:
        assert human.content_hash == legacy.content_hash
    rows = conn.execute("SELECT id, payload, superseded_by, mention_count FROM events").fetchall()
    assert len(rows) == 2
    assert all(row["superseded_by"] is None and row["mention_count"] == 1 for row in rows)
    assert conn.execute("SELECT event_id FROM claim_reports WHERE report_id='legacy-report'").fetchone()[0] == legacy_id
    assert json.loads(next(row["payload"] for row in rows if row["id"] == human.id))["authority"] == "user_stated"
    provenance = conn.execute("SELECT event_id, raw_evidence_id FROM event_provenance").fetchall()
    assert {tuple(row) for row in provenance} == {(legacy_id, evidence), (human.id, human_evidence)}
    if same_hash:
        # A retry by either source must reach its own row after relocation.
        worker_retry = make_event(session_id="worker", evidence_id=evidence, event_type="CONSTRAINT_HARD",
                                  content_hash=legacy.content_hash, payload=legacy.payload.copy())
        assert merge_event(conn, worker_retry) == ("updated", legacy_id)
        assert merge_event(conn, human) == ("updated", human.id)
        assert get_row(conn, legacy.content_hash)["id"] == human.id
        assert conn.execute("SELECT count(*) FROM events").fetchone()[0] == 2

    from cognikernel.integration.claim_delivery import qualify_projection, read_claim_delivery
    from cognikernel.storage.projections import rebuild_projection

    projection = qualify_projection(rebuild_projection(conn, "proj1"), read_claim_delivery(conn, "proj1"))
    assert [rec["id"] for rec in projection.hard_constraints] == [human.id]


@pytest.mark.parametrize("direct", [False, True])
def test_legacy_worker_retry_reuses_original_row_before_human_arrives(conn, direct):
    from cognikernel.storage.reports import record_report

    desc = "Never use SQLite for shared production storage"
    evidence = store_evidence(conn, "proj1", "worker", "codex_rollout", desc,
                              metadata={"swarm_parent": "lead"})
    fields = dict(session_id="worker", evidence_id=evidence, event_type="CONSTRAINT_HARD",
                  payload={"description": desc, "authority": "assistant_decided"})
    legacy = make_event(**fields)
    original_id = insert_event(conn, legacy)
    record_report(conn, "proj1", original_id, report_id="historical", kind="unknown")
    retry = make_event(**{**fields, "payload": dict(fields["payload"])})
    if direct:
        outcome, row_id = merge_event(conn, retry)
        assert outcome == "updated" and row_id == original_id
    else:
        stats = execute_merge(conn, "worker", [retry])
        assert stats["updated"] == 1 and retry.id == original_id
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1
    assert get_row(conn, retry.content_hash)["id"] == original_id
    human = make_event(session_id="human", event_type="CONSTRAINT_HARD",
                       payload={"description": desc, "authority": "user_stated"})
    execute_merge(conn, "human", [human])
    assert human.id != original_id and get_row(conn, legacy.content_hash)["id"] == human.id
    assert conn.execute("SELECT event_id FROM claim_reports WHERE report_id='historical'").fetchone()[0] == original_id


def test_legacy_retry_with_existing_scoped_canonical_preserves_both_rows(conn):
    desc = "Never use SQLite for shared production storage"
    evidence = store_evidence(conn, "proj1", "worker", "codex_rollout", desc,
                              metadata={"swarm_parent": "lead"})
    def worker():
        return make_event(session_id="worker", evidence_id=evidence, event_type="CONSTRAINT_HARD",
                          payload={"description": desc, "authority": "assistant_decided"})

    _, canonical_id = merge_event(conn, worker())
    legacy = worker()
    historical_id = insert_event(conn, legacy)
    retry = worker()
    assert merge_event(conn, retry) == ("updated", canonical_id)
    assert get_row(conn, legacy.content_hash)["id"] == historical_id
    assert get_row(conn, retry.content_hash)["id"] == canonical_id
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 2
    human = make_event(session_id="human", event_type="CONSTRAINT_HARD",
                       payload={"description": desc, "authority": "user_stated"})
    execute_merge(conn, "human", [human])
    assert get_row(conn, legacy.content_hash)["id"] == human.id
    assert get_row(conn, retry.content_hash)["id"] == canonical_id
    assert {row[0] for row in conn.execute("SELECT id FROM events")} == {canonical_id, historical_id, human.id}


@pytest.mark.parametrize("human_first", [False, True])
@pytest.mark.parametrize("matching_revision", [False, True])
@pytest.mark.parametrize("provenance_only", [False, True])
def test_legacy_worker_retry_restores_corroborated_report_scope(conn, human_first, matching_revision, provenance_only):
    from cognikernel.delta.merge import _scoped_worker_hash
    from cognikernel.integration.swarm import capture_reports
    from cognikernel.storage.evidence import load_evidence
    from cognikernel.storage.reports import record_report, verifications

    node = "tests/test_cache.py::test_redis"
    description = f"{node} passes"
    metadata = {"swarm_parent": "lead", "swarm_cwd": "/project", "head_sha": "abc"}
    original = store_evidence(conn, "proj1", "worker", "codex_rollout", description, metadata=metadata)
    legacy = make_event(session_id="worker", evidence_id=original, event_type="CONSTRAINT_SOFT", decision_key="",
                        captured_at_sha="abc" if matching_revision else "def",
                        payload={"description": description, "authority": "assistant_decided",
                                 **({"provenance": "worker_test"} if provenance_only else {})})
    legacy_id = insert_event(conn, legacy)
    assert record_report(conn, "proj1", legacy_id, report_id="historical", kind="unknown")
    source = conn.execute("SELECT metadata, source_type FROM raw_evidence WHERE id=?", (original,)).fetchone()
    scope, scoped_hash = _scoped_worker_hash("proj1", legacy.event_type, legacy.content_hash, source)
    if human_first:
        human = make_event(session_id="human", event_type=legacy.event_type,
                           content_hash=legacy.content_hash, payload={"description": description, "authority": "user_stated"})
        execute_merge(conn, "human", [human])

    items = [
        {"type": "function_call", "name": "exec_command", "call_id": "run",
         "arguments": json.dumps({"cmd": "python -m pytest -v"})},
        {"type": "function_call_output", "call_id": "run", "output": json.dumps({"exit_code": 0, "output": f"{node} PASSED [100%]"})},
        {"type": "message", "role": "assistant", "content": description},
    ]
    raw = "\n".join(json.dumps({"type": "response_item", "payload": item}) for item in items) + "\n"
    retry_source = store_evidence(conn, "proj1", "worker", "codex_rollout", raw, metadata=metadata)
    already_scoped = human_first and not provenance_only
    retry = make_event(session_id="worker", evidence_id=retry_source, event_type=legacy.event_type, decision_key="",
                       captured_at_sha="abc", content_hash=scoped_hash if already_scoped else legacy.content_hash,
                       payload={**legacy.payload, **({"swarm_scope": scope} if already_scoped else {})})
    stats = execute_merge(conn, "worker", [retry])
    assert stats["updated" if matching_revision else "inserted"] == 1
    assert (retry.id == legacy_id) == matching_revision
    capture_reports(conn, load_evidence(conn, retry_source), raw)
    stored = conn.execute("SELECT payload, captured_at_sha, evidence_id FROM events WHERE id=?", (legacy_id,)).fetchone()
    assert stored["captured_at_sha"] == legacy.captured_at_sha
    assert stored["evidence_id"] == original
    assert json.loads(stored["payload"]) == {**legacy.payload, **({"swarm_scope": scope} if matching_revision else {})}
    assert conn.execute("SELECT event_id FROM claim_reports WHERE report_id='historical'").fetchone()[0] == legacy_id
    if matching_revision:
        assert verifications(conn, "proj1")[legacy_id].checks == 1
        assert record_report(conn, "proj1", legacy_id, report_id="manual", kind="unknown", source_evidence_id=retry_source)
        other = store_evidence(conn, "proj1", "foreign", "codex_rollout", raw,
                               metadata={**metadata, "swarm_parent": "foreign"})
        with pytest.raises(ValueError, match="worker claim scope"):
            record_report(conn, "proj1", legacy_id, report_id="foreign", kind="unknown", source_evidence_id=other)
    else:
        assert verifications(conn, "proj1")[legacy_id].checks == 0
        assert verifications(conn, "proj1")[retry.id].checks == 1
        with pytest.raises(ValueError, match="worker claim scope"):
            record_report(conn, "proj1", legacy_id, report_id="manual", kind="unknown", source_evidence_id=retry_source)
        assert record_report(conn, "proj1", retry.id, report_id="manual", kind="unknown", source_evidence_id=retry_source)


@pytest.mark.parametrize("direct", [False, True])
def test_legacy_worker_same_object_retries_after_provenance_link_failure(conn, monkeypatch, direct):
    from copy import deepcopy
    from cognikernel.storage import evidence as evidence_module
    from cognikernel.storage.reports import record_report

    metadata = {"swarm_parent": "lead", "head_sha": "abc"}
    description = "Use SQLite for local storage"
    original = store_evidence(conn, "proj1", "worker", "codex_rollout", description, metadata=metadata)
    legacy = make_event(session_id="worker", evidence_id=original, captured_at_sha="abc")
    legacy_id = insert_event(conn, legacy)
    assert record_report(conn, "proj1", legacy_id, report_id="historical", kind="unknown")
    current = store_evidence(conn, "proj1", "worker", "codex_rollout", description + ".", metadata=metadata)
    retry = make_event(session_id="worker", evidence_id=current, captured_at_sha="abc")
    before = deepcopy(retry)

    def merge():
        return merge_event(conn, retry) if direct else execute_merge(conn, "worker", [retry])

    with monkeypatch.context() as scoped:
        def fail(*args, **kwargs):
            raise RuntimeError("injected provenance failure")
        scoped.setattr(evidence_module, "link_event_provenance", fail)
        with pytest.raises(RuntimeError, match="injected provenance failure"):
            merge()
    assert retry == before
    assert get_row(conn, before.content_hash)["id"] == legacy_id
    result = merge()
    if direct:
        assert result == ("updated", legacy_id)
    else:
        assert result["updated"] == 1 and retry.id == legacy_id
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1
    assert get_row(conn, retry.content_hash)["id"] == legacy_id
    assert conn.execute("SELECT event_id FROM claim_reports WHERE report_id='historical'").fetchone()[0] == legacy_id


@pytest.mark.parametrize("worker_first", [True, False])
def test_legacy_worker_cross_type_cannot_supersede_human_rule(conn, worker_first):
    desc = "Never use SQLite for shared production storage"
    evidence = store_evidence(conn, "proj1", "worker", "codex_rollout", desc,
                              metadata={"swarm_parent": "lead"})
    worker = make_event(session_id="worker", evidence_id=evidence, event_type="APPROACH_ABANDONED_DO_NOT_RETRY",
                        payload={"description": desc, "authority": "user_stated"})
    human = make_event(session_id="human", content_hash="human-hash", event_type="CONSTRAINT_HARD",
                       payload={"description": desc, "authority": "user_stated"})
    if worker_first:
        insert_event(conn, worker)
        execute_merge(conn, "human", [human])
    else:
        execute_merge(conn, "human", [human])
        execute_merge(conn, "worker", [worker])
        assert worker.payload["authority"] == "assistant_decided"
    rows = conn.execute("SELECT id, superseded_by FROM events").fetchall()
    assert len(rows) == 2 and all(row["superseded_by"] is None for row in rows)


def test_worker_test_keeps_its_own_receipt_without_replacing_matching_policy(conn, monkeypatch):
    monkeypatch.setattr("cognikernel.embedding.model.embed_text", lambda _: None)
    description = "tests/test_cache.py::test_redis passes"
    original = make_event(event_type="CONSTRAINT_SOFT", payload={"description": description})
    insert_event(conn, original)
    evidence = store_evidence(conn, "proj1", "worker", "codex_rollout", description)
    check = make_event(
        event_type="CONSTRAINT_SOFT", session_id="worker", evidence_id=evidence,
        content_hash="scoped-test", decision_key="",
        payload={"description": description, "provenance": "worker_test", "swarm_scope": "revision"},
    )
    policy = {"extractor": {"effective_mode": "legacy"}}
    result = execute_merge(conn, "worker", [check], evidence_policy=policy)
    assert result["inserted"] == 1 and result["superseded"] == 0
    assert get_row(conn, original.content_hash)["mention_count"] == 1
    assert not any(execute_merge(conn, "worker", [check]).values())
    receipt, = conn.execute("SELECT policy FROM evidence_merge_receipts WHERE evidence_id=?", (evidence,)).fetchone()
    assert json.loads(receipt)["extractor"] == policy["extractor"]


def test_worker_fanout_preserves_siblings_and_cannot_age_a_human_correction(conn, monkeypatch):
    monkeypatch.setattr("cognikernel.embedding.model.embed_text", lambda _: None)
    description = "Use PostgreSQL for the production session cache."
    insert_event(conn, make_event(
        session_id="maintainer", content_hash="human", weight=0.052,
        payload={"description": description, "authority": "user_stated"},
    ))
    # Two proposals at the new revision and a late copy from the old one.
    for i in range(16):
        scope = "old" if i == 15 else "current"
        choice = "Redis" if i == 1 else "PostgreSQL"
        claim = make_event(
            session_id=f"worker-{i}", content_hash=f"{scope}/{choice}",
            payload={"description": description.replace("PostgreSQL", choice),
                     "authority": "assistant_decided", "swarm_scope": scope},
        )
        result = execute_merge(conn, claim.session_id, [claim])
        assert result["superseded"] == result["archived"] == 0
    human = get_row(conn, "human")
    assert (human["weight"], human["mention_count"], human["archived"]) == (0.052, 1, 0)
    assert conn.execute("SELECT count(*) FROM session_decay_receipts").fetchone()[0] == 0
    assert get_row(conn, "current/PostgreSQL")["mention_count"] == 14
    assert get_row(conn, "current/Redis")["superseded_by"] is None
    assert get_row(conn, "old/PostgreSQL")["mention_count"] == 1


@pytest.mark.parametrize("worker_type", ["CONSTRAINT_HARD", "APPROACH_ABANDONED_DO_NOT_RETRY"])
def test_worker_cannot_absorb_or_displace_later_human_policy(conn, monkeypatch, worker_type):
    monkeypatch.setattr("cognikernel.embedding.model.embed_text", lambda _: None)
    description = "Never commit secrets to the repository."
    worker = make_event(
        session_id="worker", content_hash="proposal", event_type=worker_type,
        payload={"description": description, "swarm_scope": "old", "authority": "assistant_decided"},
    )
    execute_merge(conn, "worker", [worker])
    correction = make_event(
        session_id="maintainer", content_hash="human", event_type="CONSTRAINT_HARD",
        payload={"description": description, "authority": "user_stated"},
    )
    result = execute_merge(conn, "maintainer", [correction])
    assert result["inserted"] == 1 and result["superseded"] == 0
    assert get_row(conn, "human")["superseded_by"] is None
    assert get_row(conn, "proposal")["superseded_by"] is None


@pytest.mark.parametrize("scenario", ["cold", "cold_retry", "warm", "warm_miss", "existing_transaction"])
def test_merge_reuses_the_embedding_or_retries_when_it_becomes_available(conn, monkeypatch, scenario):
    np = pytest.importorskip("numpy")
    from cognikernel.embedding.model import EMBEDDING_MODEL_VERSION
    from cognikernel.embedding.store import load_embeddings, upsert_embedding

    previous = insert_event(conn, make_event(
        session_id="old", content_hash="before", created_at=1000,
        payload={"description": "Store audit events in a database cluster."},
    ))
    vector = np.array([1, 0, 0, 0], dtype="float32")
    upsert_embedding(conn, previous, vector, EMBEDDING_MODEL_VERSION)
    conn.commit()

    calls = []

    def embed_text(text):
        calls.append(conn.in_transaction)
        if scenario in {"cold_retry", "warm_miss"} and len(calls) == 1:
            return None
        return vector

    monkeypatch.setattr("cognikernel.embedding.model.is_ready", lambda: not scenario.startswith("cold"))
    monkeypatch.setattr("cognikernel.embedding.model.embed_text", embed_text)
    replacement = make_event(
        session_id="new", content_hash="after", created_at=2000,
        payload={"description": "Preserve historical reports with independent replicas."},
    )
    if scenario == "existing_transaction":
        conn.execute("BEGIN IMMEDIATE")
    result = execute_merge(conn, "new", [replacement], embed_events=True)
    assert result["superseded"] == 1
    assert get_row(conn, "before")["supersede_reason"] == "semantic"
    assert calls == {
        "cold": [True],
        "cold_retry": [True, True],
        "warm": [False],
        "warm_miss": [False, True],
        "existing_transaction": [True],
    }[scenario]
    stored = load_embeddings(conn, [replacement.id], EMBEDDING_MODEL_VERSION)
    assert bool(stored) == (scenario != "cold_retry")


def test_warm_merge_prepares_multiple_admitted_embeddings_and_skips_replay(conn, monkeypatch):
    np = pytest.importorskip("numpy")
    from cognikernel.embedding.model import EMBEDDING_MODEL_VERSION
    from cognikernel.embedding.store import load_embeddings

    insert_event(conn, make_event(session_id="old", content_hash="old"))
    evidence_id = store_evidence(conn, "proj1", "new", "transcript", "embedding fixture")
    echo = make_event(session_id="new", evidence_id=evidence_id, content_hash="echo")
    rejected = make_event(
        session_id="new", evidence_id=evidence_id, content_hash="rejected", event_type="CONSTRAINT_HARD",
        payload={"description": "Should we just bring in Celery?"},
    )
    incoming = [
        make_event(session_id="new", evidence_id=evidence_id, content_hash=text, payload={"description": text})
        for text in ("Archive billing exports in daily batches.", "Keep audit logs for seven years.")
    ]
    calls = []

    def embed_text(text):
        calls.append((text, conn.in_transaction))
        return np.array([1, 0] if len(calls) == 1 else [0, 1], dtype="float32")

    monkeypatch.setattr("cognikernel.embedding.model.is_ready", lambda: True)
    monkeypatch.setattr("cognikernel.embedding.model.embed_text", embed_text)
    batch = [echo, rejected, *incoming]
    result = execute_merge(conn, "new", batch)
    assert (result["inserted"], result["updated"], result["rejected"]) == (2, 1, 1)
    assert not any(execute_merge(conn, "new", batch).values())
    assert calls == [(event.payload["description"], False) for event in incoming]
    stored = load_embeddings(conn, [event.id for event in incoming], EMBEDDING_MODEL_VERSION)
    assert {key: value.tolist() for key, value in stored.items()} == {
        incoming[0].id: [1, 0], incoming[1].id: [0, 1],
    }


def test_warm_merge_embeds_an_echo_if_a_concurrent_writer_archives_its_match(conn, tmp_db, monkeypatch):
    np = pytest.importorskip("numpy")
    from cognikernel.embedding.store import load_embeddings

    old_id = insert_event(conn, make_event(session_id="old", content_hash="before"))
    echo = make_event(session_id="new", content_hash="echo")
    other = make_event(
        session_id="new", content_hash="other", payload={"description": "Keep audit logs for seven years."},
    )
    calls = []

    def embed_text(text):
        calls.append((text, conn.in_transaction))
        if not conn.in_transaction:
            with get_connection(tmp_db) as writer, writer:
                writer.execute("PRAGMA busy_timeout = 100")
                writer.execute("UPDATE events SET archived = 1 WHERE id = ?", (old_id,))
        return np.array([1, 0], dtype="float32")

    monkeypatch.setattr("cognikernel.embedding.model.is_ready", lambda: True)
    monkeypatch.setattr("cognikernel.embedding.model.embed_text", embed_text)
    assert execute_merge(conn, "new", [echo, other])["inserted"] == 2
    assert calls == [(other.payload["description"], False), (echo.payload["description"], True)]
    assert set(load_embeddings(conn, [echo.id, other.id])) == {echo.id, other.id}


@pytest.mark.parametrize("scenario", ["stable", "concurrent_write", "preparation_error", "existing_transaction"])
def test_merge_revalidates_prepared_cross_encoder_inputs(conn, tmp_db, monkeypatch, scenario):
    from cognikernel.delta import supersede_xenc

    old = make_event(
        session_id="old", content_hash="old", created_at=1000,
        payload={"description": "Archive audit logs in compressed daily files."},
    )
    peer = make_event(
        session_id="peer", content_hash="peer", created_at=1500,
        payload={"description": "Archive daily audit logs in cold object storage."},
    )
    incoming = make_event(
        session_id="new", content_hash="new", created_at=2000,
        payload={"description": "Archive audit logs daily on a dedicated replica."},
    )
    old_id = insert_event(conn, old)
    monkeypatch.setattr("cognikernel.embedding.model.embed_text", lambda _: None)
    monkeypatch.setattr("cognikernel.delta.supersede._XENC_MAX_CANDIDATES", 1)
    monkeypatch.setattr(supersede_xenc, "is_available", lambda: True)
    monkeypatch.setattr(supersede_xenc, "deployed_min", lambda: None)

    calls = []

    def score(pairs, **_):
        calls.append((conn.in_transaction, pairs))
        if scenario == "preparation_error" and not conn.in_transaction:
            raise RuntimeError("preparation failed")
        if scenario == "concurrent_write" and not conn.in_transaction:
            with get_connection(tmp_db) as writer:
                writer.execute("PRAGMA busy_timeout = 100")
                writer.execute("UPDATE events SET archived = 1 WHERE id = ?", (old_id,))
                insert_event(writer, peer)
        return [0.99 if previous == old.payload["description"] else 0.0 for _, previous in pairs]

    monkeypatch.setattr(supersede_xenc, "prob_supersedes_batch", score)
    if scenario == "existing_transaction":
        conn.execute("BEGIN IMMEDIATE")
    execute_merge(conn, "new", [incoming], use_cross_encoder=True)

    old_pair = (incoming.payload["description"], old.payload["description"])
    if scenario == "concurrent_write":
        peer_pair = (incoming.payload["description"], peer.payload["description"])
        assert calls == [(False, [old_pair]), (True, [peer_pair])]
        assert get_row(conn, "old")["superseded_by"] is None
        assert get_row(conn, "peer")["supersede_reason"] != "cross_encoder"
    else:
        expected = {
            "stable": [(False, [old_pair])],
            "preparation_error": [(False, [old_pair]), (True, [old_pair])],
            "existing_transaction": [(True, [old_pair])],
        }
        assert calls == expected[scenario]
        assert get_row(conn, "old")["superseded_by"] == incoming.id
        assert get_row(conn, "old")["supersede_reason"] == "cross_encoder"


def test_merge_reuses_unchanged_encoded_batches_after_an_earlier_supersession(conn, monkeypatch, tmp_path):
    from types import SimpleNamespace

    np = pytest.importorskip("numpy")
    from cognikernel.delta import supersede_xenc
    from cognikernel.embedding.model import EMBEDDING_MODEL_VERSION
    from cognikernel.embedding.store import upsert_embedding

    descriptions = [
        "Archive audit logs in compressed daily files.",
        "Archive daily audit logs in cold object storage.",
        "Archive daily audit logs on a standalone spool.",
        "Archive audit logs daily on a dedicated replica.",
        "Archive daily audit logs in a centralized reporting database.",
    ]
    events = [
        make_event(session_id="old" if i < 3 else "new", content_hash=str(i),
                   created_at=1000 + i, payload={"description": text})
        for i, text in enumerate(descriptions)
    ]
    vector = np.array([1, 0], dtype="float32")
    for event in events[:3]:
        event_id = insert_event(conn, event)
        upsert_embedding(conn, event_id, vector, EMBEDDING_MODEL_VERSION)
    conn.commit()

    class Tokenizer:
        def encode_batch(self, pairs):
            return [SimpleNamespace(ids=[descriptions.index(new), descriptions.index(old)]
                                        + [0] * descriptions.index(old), type_ids=[])
                    for new, old in pairs]

    calls = []

    class Session:
        def run(self, _, inputs):
            new, old = inputs["input_ids"][0, :2].tolist()
            calls.append((conn.in_transaction, new, old))
            return [np.array([[8.0 if (new, old) in {(3, 0), (4, 1)} else -8.0]])]

    monkeypatch.setattr(supersede_xenc, "_load", lambda: True)
    monkeypatch.setattr(supersede_xenc, "_tok", Tokenizer())
    monkeypatch.setattr(supersede_xenc, "_sess", Session())
    monkeypatch.setattr("cognikernel.embedding.model.is_ready", lambda: True)
    monkeypatch.setattr("cognikernel.embedding.model.embed_text", lambda _: vector)
    monkeypatch.setattr("cognikernel.delta.supersede._XENC_MAX_CANDIDATES", 2)
    monkeypatch.setattr("cognikernel.delta.supersede.descriptions_overlap", lambda *_: False)
    monkeypatch.setattr("cognikernel.delta.supersede.subject_supersedes", lambda *_: False)

    assert execute_merge(conn, "new", events[3:], use_cross_encoder=True, diagnostics_dir=tmp_path)["superseded"] == 2
    assert calls == [(False, 3, 0), (False, 3, 1), (False, 4, 0), (False, 4, 1), (True, 4, 2)]
    assert get_row(conn, "0")["superseded_by"] == events[3].id
    assert get_row(conn, "1")["superseded_by"] == events[4].id
    assert get_row(conn, "1")["supersede_reason"] == "cross_encoder"
    assert get_row(conn, "2")["superseded_by"] is None
    timing_file, = tmp_path.glob("merge-timing-*.jsonl")
    record = json.loads(timing_file.read_text(encoding="utf-8"))
    assert record["cross_encoder_prepared_pairs"] == 4
    assert record["cross_encoder_reused_pairs"] == 3
    assert record["cross_encoder_unused_pairs"] == 1


_REPORT_PREFERENCES_SUPERSEDED = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The cross-encoder treats query execution and preference storage as the same decision",
)


@pytest.mark.parametrize(("prior_queries", "include_preferences"), [
    pytest.param(None, True, marks=_REPORT_PREFERENCES_SUPERSEDED, id="target-absent"),
    pytest.param(
        "We will use SQLite for report queries.",
        True,
        marks=_REPORT_PREFERENCES_SUPERSEDED,
        id="target-and-preferences",
    ),
    pytest.param("We will use SQLite for report queries.", False, id="query-target"),
    pytest.param(
        "We decided to execute the usage report generator queries in SQLite.",
        False,
        id="paraphrased-query-target",
    ),
])
def test_query_backend_change_only_supersedes_the_query_decision(
    conn, monkeypatch, prior_queries, include_preferences
):
    from cognikernel.delta import supersede_xenc

    monkeypatch.setattr("cognikernel.embedding.model.embed_text", lambda _: None)
    monkeypatch.setattr(supersede_xenc, "is_available", lambda: True)
    monkeypatch.setattr(supersede_xenc, "deployed_min", lambda: 0.97)
    # Both antecedents cleared the release model's score cutoff in raw replay.
    monkeypatch.setattr(
        supersede_xenc, "prob_supersedes_batch", lambda pairs, **_: [0.9748] * len(pairs)
    )

    previous = {}
    if include_preferences:
        previous["preferences"] = "We decided to store usage report generator preferences in SQLite."
    if prior_queries:
        previous["queries"] = prior_queries
    old_evidence = store_evidence(conn, "proj1", "old", "transcript", "\n".join(previous.values()))
    old_events = [
        make_event(
            session_id="old", content_hash=key, created_at=1000, evidence_id=old_evidence,
            payload={"description": description, "authority": "user_stated"},
        )
        for key, description in previous.items()
    ]
    execute_merge(conn, "old", old_events, use_cross_encoder=True)

    changed = "The usage report generator now uses DuckDB instead of SQLite for report queries."
    new_evidence = store_evidence(conn, "proj1", "new", "transcript", changed)
    incoming = make_event(
        session_id="new", content_hash="change", created_at=2000, evidence_id=new_evidence,
        payload={"description": changed, "authority": "user_stated"},
    )
    execute_merge(conn, "new", [incoming], use_cross_encoder=True)

    links = conn.execute(
        "SELECT content_hash FROM events WHERE session_id = 'old' AND superseded_by IS NOT NULL"
    ).fetchall()
    assert {row["content_hash"] for row in links} == ({"queries"} if prior_queries else set())


# ── merge_event ───────────────────────────────────────────────────────────────

class TestMergeEvent:
    def test_insert_returns_id_and_commits_event(self, conn: sqlite3.Connection) -> None:
        outcome, row_id = merge_event(conn, make_event())
        assert outcome == "inserted"
        assert isinstance(row_id, int) and row_id > 0
        conn.rollback()  # A pending insert would disappear.
        row = get_row(conn, "hash_a")
        assert row is not None
        assert row["id"] == row_id
        assert row["event_type"] == "DECISION"

    def test_dedup_cross_session_increments_mention_count_and_weight(self, conn: sqlite3.Connection) -> None:
        """F9: only cross-session restatements bump — a genuine recurrence signal."""
        merge_event(conn, make_event(session_id="sess1"))
        merge_event(conn, make_event(session_id="sess2"))
        row = get_row(conn, "hash_a")
        assert row["mention_count"] == 2
        assert row["weight"] == pytest.approx(1.0 + WEIGHT_INCREMENT_ON_DEDUP)

    def test_dedup_same_session_does_not_bump(self, conn: sqlite3.Connection) -> None:
        """F9: in-session duplicates are overlap-window re-extractions under delta
        ingest (I2) — bumping them inflated boundary events over real decisions."""
        e = make_event(session_id="sess1", weight=1.0)
        outcome, row_id = merge_event(conn, e)
        assert outcome == "inserted"
        assert merge_event(conn, e) == ("updated", row_id)
        assert merge_event(conn, e) == ("updated", row_id)
        row = get_row(conn, "hash_a")
        assert row["mention_count"] == 1          # no in-session inflation
        assert row["weight"] == pytest.approx(1.0)

    def test_dedup_weight_capped_at_max(self, conn: sqlite3.Connection) -> None:
        merge_event(conn, make_event(session_id="s0", weight=MAX_EVENT_WEIGHT))
        for i in range(10):
            merge_event(conn, make_event(session_id=f"s{i+1}", weight=MAX_EVENT_WEIGHT))
        row = get_row(conn, "hash_a")
        assert row["weight"] <= MAX_EVENT_WEIGHT

    def test_dedup_resurrects_archived_event(self, conn: sqlite3.Connection) -> None:
        """A fresh mention of an archived event must clear archived (I7c).

        Decay (or a manual archive) marks staleness; re-statement is direct
        evidence of renewed relevance. Without resurrection, the re-stated fact
        lands invisibly on the archived row and never reaches block or recall.
        """
        e = make_event()
        merge_event(conn, e)
        conn.execute("UPDATE events SET archived = 1 WHERE content_hash = 'hash_a'")
        conn.commit()

        outcome, _ = merge_event(conn, e)  # re-mention (same session)
        assert outcome == "updated"
        row = get_row(conn, "hash_a")
        assert row["archived"] == 0   # resurrected even in-session (F9 keeps this)
        assert row["mention_count"] == 1  # but no in-session weight/mention bump

    def test_dedup_resurrects_archived_event_cross_session(self, conn: sqlite3.Connection) -> None:
        merge_event(conn, make_event(session_id="sess1"))
        conn.execute("UPDATE events SET archived = 1 WHERE content_hash = 'hash_a'")
        conn.commit()
        merge_event(conn, make_event(session_id="sess2"))
        row = get_row(conn, "hash_a")
        assert row["archived"] == 0
        assert row["mention_count"] == 2  # cross-session restatement credits


# ── execute_merge — empty ─────────────────────────────────────────────────────

class TestExecuteMergeEmpty:
    def test_empty_candidates_returns_zero_stats_without_writes(self, conn: sqlite3.Connection) -> None:
        stats = execute_merge(conn, "sess1", [])
        assert stats == {
            "inserted": 0,
            "updated": 0,
            "superseded": 0,
            "cascaded": 0,
            "archived": 0,
            "rejected": 0,
        }
        row = conn.execute("SELECT COUNT(*) FROM events").fetchone()
        assert row[0] == 0


# ── execute_merge — insert stats ──────────────────────────────────────────────

class TestExecuteMergeStats:
    def test_two_new_events_inserted(self, conn: sqlite3.Connection) -> None:
        candidates = [
            make_event(content_hash="h1"),
            make_event(content_hash="h2", payload={"description": "Use Redis for cache"}),
        ]
        stats = execute_merge(conn, "sess1", candidates)
        assert stats == {
            "inserted": 2,
            "updated": 0,
            "superseded": 0,
            "cascaded": 0,
            "archived": 0,
            "rejected": 0,
        }

    def test_dedup_counted_as_updated(self, conn: sqlite3.Connection) -> None:
        e = make_event(content_hash="h1")
        insert_event(conn, e)  # pre-seed
        stats = execute_merge(conn, "sess1", [e])
        assert stats["inserted"] == 0
        assert stats["updated"] == 1

    def test_mixed_insert_and_update(self, conn: sqlite3.Connection) -> None:
        e_existing = make_event(content_hash="h1")
        insert_event(conn, e_existing)
        candidates = [
            e_existing,
            make_event(content_hash="h2", payload={"description": "New decision"}),
        ]
        stats = execute_merge(conn, "sess1", candidates)
        assert stats["inserted"] == 1
        assert stats["updated"] == 1


# ── execute_merge — supersession ──────────────────────────────────────────────

class TestExecuteMergeSupersession:
    def test_schema_restatement_preserves_other_tables_and_same_table_edits_supersede(
        self, conn, monkeypatch
    ):
        from cognikernel.extraction.hashing import compute_content_hash

        monkeypatch.setattr("cognikernel.embedding.model.embed_text", lambda _: None)

        def merge_schema(session, captured_at, columns):
            evidence = store_evidence(conn, "proj1", session, "transcript", repr(columns))
            events = []
            for table, key_type in columns:
                description = f"Primary key type ({table}): {key_type}"
                events.append(make_event(
                    session_id=session,
                    evidence_id=evidence,
                    created_at=captured_at,
                    content_hash=compute_content_hash("DECISION", description),
                    payload={
                        "description": description,
                        "subject": f"{table} primary key type",
                        "provenance": "schema_ddl",
                        "authority": "assistant_decided",
                    },
                ))
            stats = execute_merge(conn, session, events)
            return events, stats

        (users, tasks), _ = merge_schema("initial", 1000, [("users", "UUID"), ("tasks", "UUID")])
        _, restatement = merge_schema("restatement", 2000, [("users", "UUID")])
        assert restatement["superseded"] == 0
        assert get_row(conn, tasks.content_hash)["superseded_by"] is None

        (replacement,), correction = merge_schema("correction", 3000, [("tasks", "BIGSERIAL")])
        assert correction["superseded"] == 1
        assert get_row(conn, tasks.content_hash)["superseded_by"] == replacement.id
        assert get_row(conn, users.content_hash)["superseded_by"] is None

    def test_supersession_counts_and_records_link_reason_and_timestamp(
        self, conn: sqlite3.Connection
    ) -> None:
        """T-103 (#13): execute_merge's find_superseded(with_reasons=True) ->
        grouped apply_supersession path must actually reach the DB — not
        just superseded_by, but supersede_reason and superseded_at too."""
        from cognikernel.storage.events import SUPERSEDE_REASONS

        old = make_event(
            event_type="DECISION", content_hash="old_reason_hash",
            payload={"description": "Use SQLite for persistent local storage"},
        )
        old_id = insert_event(conn, old)
        new = make_event(
            event_type="DECISION", content_hash="new_reason_hash",
            payload={"description": "Use SQLite for persistent local data storage"},
        )
        stats = execute_merge(conn, "sess1", [new])
        assert stats["superseded"] == 1
        row = conn.execute(
            "SELECT superseded_by, supersede_reason, superseded_at FROM events WHERE id = ?", (old_id,)
        ).fetchone()
        assert new.id is not None
        assert row["superseded_by"] == new.id
        assert row["supersede_reason"] in SUPERSEDE_REASONS
        assert row["superseded_at"] is not None

    def test_cross_type_dedup_carries_cross_type_priority_reason(
        self, conn: sqlite3.Connection
    ) -> None:
        """_cross_type_dedup is a SEPARATE mechanism from find_superseded (F1
        vs the graveyard/dedup priority group) and must attribute its own
        fixed reason, not inherit whatever find_superseded last used."""
        old = make_event(
            event_type="CONSTRAINT_HARD", content_hash="peer_hash",
            payload={"description": "never commit secrets to the repo"},
        )
        insert_event(conn, old)
        new = make_event(
            event_type="APPROACH_ABANDONED_DO_NOT_RETRY", content_hash="winner_hash",
            payload={"description": "never commit secrets to the repo"},
        )
        execute_merge(conn, "sess1", [new])

        row = conn.execute(
            "SELECT supersede_reason FROM events WHERE content_hash = 'peer_hash'"
        ).fetchone()
        assert row["supersede_reason"] == "cross_type_priority"

    def test_captured_at_sha_flows_from_event_to_stored_row(
        self, conn: sqlite3.Connection
    ) -> None:
        """T-103 (#13): captured_at_sha is set once at insert from the Event
        object session.py already populates from raw_evidence metadata —
        execute_merge/_insert_or_update must not drop it on the floor."""
        new = make_event(
            content_hash="sha_hash", captured_at_sha="a" * 40,
        )
        execute_merge(conn, "sess1", [new])
        row = get_row(conn, "sha_hash")
        assert row["captured_at_sha"] == "a" * 40

    def test_captured_at_sha_defaults_to_none_outside_a_git_work_tree(
        self, conn: sqlite3.Connection
    ) -> None:
        new = make_event(content_hash="no_sha_hash")  # captured_at_sha unset
        execute_merge(conn, "sess1", [new])
        row = get_row(conn, "no_sha_hash")
        assert row["captured_at_sha"] is None

    def test_captured_at_sha_not_overwritten_on_dedup_restatement(
        self, conn: sqlite3.Connection
    ) -> None:
        """The dedup/restatement UPDATE branch in _insert_or_update
        deliberately does not touch captured_at_sha -- it's first-observation
        provenance, not a 'last seen at' stamp (mirrors the issue's own
        'stamp on insert' framing, not on every re-mention)."""
        first = make_event(content_hash="dup_hash", captured_at_sha="a" * 40)
        execute_merge(conn, "sess1", [first])
        second = make_event(
            content_hash="dup_hash", captured_at_sha="b" * 40, session_id="sess2",
        )
        execute_merge(conn, "sess2", [second])
        row = get_row(conn, "dup_hash")
        assert row["captured_at_sha"] == "a" * 40


class TestExecuteMergeThreadRecency:
    """T-202b (#20 Defect B), end to end through the real merge path.

    Reconstructs the shape of the actual failure (real session ab095e85, 25
    THREAD_OPEN candidates, an early narration statement won the render slot
    over the genuine 'next session' thread twice — tb_scores_CK.json S2-P1 /
    S3-P1) at a scale a test can assert on precisely: three same-session
    narration statements processed together, the way one session's real
    extraction batch arrives in a single execute_merge call.
    """

    def test_only_the_last_of_a_narration_chain_survives(
        self, conn: sqlite3.Connection
    ) -> None:
        first = make_event(
            event_type="THREAD_OPEN", content_hash="thread_a", created_at=1000,
            payload={"description": "Now let's write the core package source files.",
                     "authority": "assistant_decided"},
        )
        middle = make_event(
            event_type="THREAD_OPEN", content_hash="thread_b", created_at=2000,
            payload={"description": "Now mypy strict and ruff.",
                     "authority": "assistant_decided"},
        )
        last = make_event(
            event_type="THREAD_OPEN", content_hash="thread_c", created_at=3000,
            payload={"description": "Noted: next session's work is building a "
                                     "research agent on top of toolbelt-core.",
                     "authority": "assistant_decided"},
        )
        execute_merge(conn, "sess1", [first, middle, last])

        row_first = get_row(conn, "thread_a")
        row_middle = get_row(conn, "thread_b")
        row_last = get_row(conn, "thread_c")

        assert row_first["superseded_by"] == row_middle["id"]
        assert row_middle["superseded_by"] == row_last["id"]
        assert row_last["superseded_by"] is None

    def test_selection_picks_the_genuine_final_thread_not_the_stale_one(
        self, conn: sqlite3.Connection
    ) -> None:
        """The actual observable bug: before this fix, select_active_thread
        (ranking purely by authority + composite weight, with no recency
        signal at all) could and did pick the early narration statement over
        the genuine final one. After the merge, only the final statement is
        even a live candidate, so selection is correct by construction —
        proven through the real downstream path, not asserted in isolation."""
        from cognikernel.injection.ordering import select_active_thread
        from cognikernel.storage.projections import load_or_rebuild, projection_to_events

        first = make_event(
            event_type="THREAD_OPEN", content_hash="thread_a", created_at=1000,
            payload={"description": "Now let's write the core package source files.",
                     "authority": "assistant_decided"},
            # A high weight, exactly the shape that let a stale statement win
            # the old ranking-only selection despite being said first.
            weight=5.0,
        )
        middle = make_event(
            event_type="THREAD_OPEN", content_hash="thread_b", created_at=2000,
            payload={"description": "Now mypy strict and ruff.",
                     "authority": "assistant_decided"},
            weight=0.5,
        )
        last = make_event(
            event_type="THREAD_OPEN", content_hash="thread_c", created_at=3000,
            payload={"description": "Noted: next session's work is building a "
                                     "research agent on top of toolbelt-core.",
                     "authority": "assistant_decided"},
            weight=0.3,
        )
        execute_merge(conn, "sess1", [first, middle, last])

        events = projection_to_events(load_or_rebuild(conn, "proj1"))
        winner = select_active_thread(events)

        assert winner is not None
        assert "research agent" in winner.payload["description"]

    def test_a_genuinely_separate_earlier_session_thread_is_unaffected(
        self, conn: sqlite3.Connection
    ) -> None:
        """The safety boundary end to end: a thread from an EARLIER session
        must survive a same-authority narration flood in a LATER session --
        this is the exact territory Defect A (a separate, still-open issue)
        lives in, and this fix must not encroach on it."""
        earlier = make_event(
            event_type="THREAD_OPEN", content_hash="thread_early", created_at=1000,
            session_id="sess1",
            payload={"description": "We need JWT auth done — queued for next session.",
                     "authority": "user_stated"},
        )
        execute_merge(conn, "sess1", [earlier])

        later_narration = make_event(
            event_type="THREAD_OPEN", content_hash="thread_later", created_at=5000,
            session_id="sess2",
            payload={"description": "Now running the test suite.",
                     "authority": "assistant_decided"},
        )
        execute_merge(conn, "sess2", [later_narration])

        row_earlier = get_row(conn, "thread_early")
        assert row_earlier["superseded_by"] is None


    def test_thread_supersession_attributes_a_recognized_reason(
        self, conn: sqlite3.Connection
    ) -> None:
        """The THREAD_OPEN path attributes "thread_recency", and that value is
        part of the fixed vocabulary.

        This exists because it shipped broken: the reason was emitted but never
        added to SUPERSEDE_REASONS, so every real thread supersession logged
        "not in the fixed vocabulary -- writing it anyway" and the debugger
        could not attribute it. Nothing caught it, because the existing
        vocabulary assertion only covers the DECISION path — a reason is only
        as good as the call site that emits it, so each call site needs its
        own check.
        """
        import logging

        from cognikernel.storage.events import SUPERSEDE_REASONS

        first = make_event(
            event_type="THREAD_OPEN", content_hash="thread_reason_a", created_at=1000,
            payload={"description": "Now writing the parser.",
                     "authority": "assistant_decided"},
        )
        first_id = insert_event(conn, first)
        later = make_event(
            event_type="THREAD_OPEN", content_hash="thread_reason_b", created_at=2000,
            payload={"description": "Now running the suite.",
                     "authority": "assistant_decided"},
        )

        logger = logging.getLogger("cognikernel.storage")
        records: list[logging.LogRecord] = []

        class _Capture(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        handler = _Capture()
        logger.addHandler(handler)
        try:
            execute_merge(conn, "sess1", [later])
        finally:
            logger.removeHandler(handler)

        row = conn.execute(
            "SELECT supersede_reason FROM events WHERE id = ?", (first_id,)
        ).fetchone()
        assert row["supersede_reason"] == "thread_recency"
        assert row["supersede_reason"] in SUPERSEDE_REASONS
        assert not [r for r in records if "fixed vocabulary" in r.getMessage()]

    def test_narration_does_not_delete_an_earlier_handoff(
        self, conn: sqlite3.Connection
    ) -> None:
        """#25, end to end: the real shape of the data loss — a genuine handoff
        stated early in a session, then ordinary narration for the rest of it.

        Verbatim from the Relay store, where exactly this deleted the only
        statement in the session that said what the next session was for.
        """
        handoff = make_event(
            event_type="THREAD_OPEN", content_hash="thread_handoff", created_at=1000,
            session_id="sess1",
            payload={"description": "Next session's focus: implementing the "
                                    "fallback+retry router.",
                     "authority": "assistant_decided"},
        )
        n1 = make_event(
            event_type="THREAD_OPEN", content_hash="thread_n1", created_at=2000,
            session_id="sess1",
            payload={"description": "Now writing the tests.",
                     "authority": "assistant_decided"},
        )
        n2 = make_event(
            event_type="THREAD_OPEN", content_hash="thread_n2", created_at=3000,
            session_id="sess1",
            payload={"description": "Now running mypy and ruff.",
                     "authority": "assistant_decided"},
        )
        execute_merge(conn, "sess1", [handoff, n1, n2])

        # The handoff is untouched...
        row = get_row(conn, "thread_handoff")
        assert row["superseded_by"] is None
        assert row["archived"] == 0
        # ...while the narration between them still collapses to the last one.
        assert get_row(conn, "thread_n1")["superseded_by"] is not None
        assert get_row(conn, "thread_n2")["superseded_by"] is None


class TestExecuteMergeInstructionVsDeferral:
    """T-202a (#20 Defect A), end to end through the real merge path.

    Reconstructs the real Taskflow failure exactly: a genuinely-queued thread
    established in one session, then an ordinary instruction in a LATER
    session carrying the same `user_stated` tier and a HIGHER weight. Both
    descriptions and both weights are verbatim from the real store; the
    graded probe recorded the instruction as the answer
    (tf_scores_v2_CK.json S3-P1, research/fixes/thread_precision.md).

    These are different sessions on purpose — the sibling Defect B fix
    (T-202b, #21) supersedes only within a session, so it deliberately does
    not reach here. That isolates Defect A's authority-tier mechanism rather
    than re-testing the other fix.
    """

    _GENUINE = "This is the active work item for the next session."
    _INSTRUCTION = "Add the Pydantic response schema for a task."

    def test_genuine_deferral_wins_over_a_heavier_later_instruction(
        self, conn: sqlite3.Connection
    ) -> None:
        from cognikernel.injection.ordering import select_active_thread
        from cognikernel.storage.projections import load_or_rebuild, projection_to_events

        genuine = make_event(
            event_type="THREAD_OPEN", content_hash="thread_jwt", created_at=1000,
            session_id="sess1", weight=0.81,
            payload={"description": self._GENUINE, "authority": "user_stated"},
        )
        execute_merge(conn, "sess1", [genuine])

        instruction = make_event(
            event_type="THREAD_OPEN", content_hash="thread_schema", created_at=5000,
            session_id="sess2", weight=0.88,
            payload={"description": self._INSTRUCTION, "authority": "user_stated"},
        )
        execute_merge(conn, "sess2", [instruction])

        events = projection_to_events(load_or_rebuild(conn, "proj1"))
        winner = select_active_thread(events)

        assert winner is not None
        assert winner.payload["description"] == self._GENUINE

    def test_the_instruction_is_still_stored_and_reachable(
        self, conn: sqlite3.Connection
    ) -> None:
        """Downgraded, not dropped. The marker vocabulary behind D9 is a
        heuristic, so a demoted event has to stay recoverable — losing a real
        user instruction outright would be a worse failure than the one this
        fixes."""
        instruction = make_event(
            event_type="THREAD_OPEN", content_hash="thread_schema", created_at=5000,
            session_id="sess2", weight=0.88,
            payload={"description": self._INSTRUCTION, "authority": "user_stated"},
        )
        execute_merge(conn, "sess2", [instruction])

        row = get_row(conn, "thread_schema")
        assert row is not None
        assert row["superseded_by"] is None
        assert row["archived"] == 0
        payload = json.loads(row["payload"])
        assert payload["authority"] == "assistant_decided"

    def test_instruction_alone_still_renders_when_nothing_better_exists(
        self, conn: sqlite3.Connection
    ) -> None:
        """A demoted thread is still a thread. With no genuine deferral in the
        store it must still fill the slot — the fix changes which candidate
        wins, never whether the section can be populated at all."""
        from cognikernel.injection.ordering import select_active_thread
        from cognikernel.storage.projections import load_or_rebuild, projection_to_events

        instruction = make_event(
            event_type="THREAD_OPEN", content_hash="thread_schema", created_at=5000,
            session_id="sess2", weight=0.88,
            payload={"description": self._INSTRUCTION, "authority": "user_stated"},
        )
        execute_merge(conn, "sess2", [instruction])

        events = projection_to_events(load_or_rebuild(conn, "proj1"))
        winner = select_active_thread(events)

        assert winner is not None
        assert winner.payload["description"] == self._INSTRUCTION


# ── execute_merge — baseline gates (embeddings off) ───────────────────────────

class TestExecuteMergePointerVsAntecedent:
    """#30, end to end: a thread pointer must not delete the thread it names.

    The real Taskflow shape — one user turn split into sentences, so the
    statement and the pronoun referring to it arrive together as two
    THREAD_OPEN events at the same authority, the pointer 44ms later. Recency
    then superseded the statement with its own pronoun.

    Both descriptions are verbatim from that store.
    """

    _ANTECEDENT = ("We need to implement JWT authentication end-to-end — login "
                   "endpoint, token issuance, and the FastAPI dependency guard.")
    _POINTER = "This is the active work item for the next session."

    def test_the_pointer_does_not_supersede_its_antecedent(
        self, conn: sqlite3.Connection
    ) -> None:
        antecedent = make_event(
            event_type="THREAD_OPEN", content_hash="thread_jwt", created_at=1000,
            session_id="sess1", weight=0.42,
            payload={"description": self._ANTECEDENT, "authority": "user_stated"},
        )
        pointer = make_event(
            event_type="THREAD_OPEN", content_hash="thread_pointer", created_at=1044,
            session_id="sess1", weight=0.81,
            payload={"description": self._POINTER, "authority": "user_stated"},
        )
        execute_merge(conn, "sess1", [antecedent, pointer])

        row = get_row(conn, "thread_jwt")
        assert row["superseded_by"] is None
        assert row["archived"] == 0

    def test_the_antecedent_wins_the_slot(self, conn: sqlite3.Connection) -> None:
        """Surviving is not enough — the informative half has to be the one
        that renders, or the fix trades a deletion for a mis-ranking."""
        from cognikernel.injection.ordering import select_active_thread
        from cognikernel.storage.projections import load_or_rebuild, projection_to_events

        antecedent = make_event(
            event_type="THREAD_OPEN", content_hash="thread_jwt", created_at=1000,
            session_id="sess1", weight=0.42,
            payload={"description": self._ANTECEDENT, "authority": "user_stated"},
        )
        pointer = make_event(
            event_type="THREAD_OPEN", content_hash="thread_pointer", created_at=1044,
            session_id="sess1", weight=0.81,
            payload={"description": self._POINTER, "authority": "user_stated"},
        )
        execute_merge(conn, "sess1", [antecedent, pointer])

        events = projection_to_events(load_or_rebuild(conn, "proj1"))
        winner = select_active_thread(events)
        assert winner is not None
        assert winner.payload["description"] == self._ANTECEDENT

    def test_the_pointer_is_still_stored(self, conn: sqlite3.Connection) -> None:
        """Demoted, not dropped. If extraction ever misses the antecedent, the
        pointer may be the only record that a thread was left open at all."""
        pointer = make_event(
            event_type="THREAD_OPEN", content_hash="thread_pointer", created_at=1044,
            session_id="sess1", weight=0.81,
            payload={"description": self._POINTER, "authority": "user_stated"},
        )
        execute_merge(conn, "sess1", [pointer])

        row = get_row(conn, "thread_pointer")
        assert row is not None
        assert row["superseded_by"] is None
        assert json.loads(row["payload"])["quality"] == "thread_reference"


class TestExecuteMergeBaselineGates:
    """With embed_events=False (default), supersession runs through the gated
    finder — the temporal/authority/provenance gates are the baseline, not the
    legacy ungated lexical path."""

    def test_cross_session_overlap_supersedes(self, conn: sqlite3.Connection) -> None:
        ev1 = store_evidence(conn, "proj1", "sess0", "transcript", b"session-0")
        ev2 = store_evidence(conn, "proj1", "sess1", "transcript", b"session-1")
        old = make_event(
            content_hash="old_hash", created_at=1000, evidence_id=ev1,
            payload={"description": "Use SQLite for persistent local storage"},
        )
        old_id = insert_event(conn, old)
        new = make_event(
            content_hash="new_hash", created_at=2000, evidence_id=ev2,
            payload={"description": "Use SQLite for persistent local data storage"},
        )
        execute_merge(conn, "sess1", [new])
        row = conn.execute("SELECT superseded_by FROM events WHERE id = ?", (old_id,)).fetchone()
        assert row["superseded_by"] is not None

    def test_same_evidence_overlap_not_superseded(self, conn: sqlite3.Connection) -> None:
        """Same transcript = restatement, not evolution — provenance gate holds."""
        ev = store_evidence(conn, "proj1", "sess1", "transcript", b"one-session")
        old = make_event(
            content_hash="old_hash", created_at=1000, evidence_id=ev,
            payload={"description": "Use SQLite for persistent local storage"},
        )
        old_id = insert_event(conn, old)
        new = make_event(
            content_hash="new_hash", created_at=2000, evidence_id=ev,
            payload={"description": "Use SQLite for persistent local data storage"},
        )
        execute_merge(conn, "sess1", [new])
        row = conn.execute("SELECT superseded_by FROM events WHERE id = ?", (old_id,)).fetchone()
        assert row["superseded_by"] is None

    def test_older_candidate_does_not_supersede_newer(self, conn: sqlite3.Connection) -> None:
        """Temporal gate: an incoming event never supersedes a newer existing one."""
        future = make_event(
            content_hash="future_hash", created_at=5000,
            payload={"description": "Use SQLite for persistent local storage"},
        )
        future_id = insert_event(conn, future)
        new = make_event(
            content_hash="now_hash", created_at=2000,
            payload={"description": "Use SQLite for persistent local data storage"},
        )
        execute_merge(conn, "sess1", [new])
        row = conn.execute("SELECT superseded_by FROM events WHERE id = ?", (future_id,)).fetchone()
        assert row["superseded_by"] is None


# ── execute_merge — cascade ───────────────────────────────────────────────────

class TestExecuteMergeCascade:
    def test_cascade_triggered_for_component_status(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            INSERT INTO events
                (project_id, session_id, created_at, event_type,
                 payload, content_hash, weight, mention_count)
            VALUES ('proj1', 'sess0', 0, 'COMPONENT_STATUS',
                    '{"path":"src/router.py","status":"stable","dependencies":["src/api.py"]}',
                    'dep1', 0.8, 1)
            """
        )
        conn.commit()
        e = make_event(
            event_type="COMPONENT_STATUS",
            content_hash="new_status",
            payload={"path": "src/api.py", "status": "blocked"},
        )
        stats = execute_merge(conn, "sess1", [e])
        assert stats["cascaded"] >= 1

    def test_no_cascade_for_non_component_status(self, conn: sqlite3.Connection) -> None:
        candidates = [make_event(event_type="DECISION", content_hash="h1")]
        stats = execute_merge(conn, "sess1", candidates)
        assert stats["cascaded"] == 0

    def test_cascade_event_links_to_source_evidence(self, conn: sqlite3.Connection) -> None:
        evidence_id = store_evidence(conn, "proj1", "sess1", "transcript", b"source")
        conn.execute(
            """
            INSERT INTO events
                (project_id, session_id, created_at, event_type,
                 payload, content_hash, weight, mention_count)
            VALUES ('proj1', 'sess0', 0, 'COMPONENT_STATUS',
                    '{"path":"src/router.py","status":"stable","dependencies":["src/api.py"]}',
                    'dep1', 0.8, 1)
            """
        )
        conn.commit()
        e = make_event(
            event_type="COMPONENT_STATUS",
            content_hash="new_status_with_evidence",
            payload={"path": "src/api.py", "status": "blocked"},
            evidence_id=evidence_id,
        )

        execute_merge(conn, "sess1", [e])

        row = conn.execute(
            """
            SELECT ep.raw_evidence_id
            FROM events ev
            JOIN event_provenance ep ON ep.event_id = ev.id
            WHERE ev.content_hash != 'new_status_with_evidence'
              AND json_extract(ev.payload, '$.status') = 'needs_review'
            """
        ).fetchone()
        assert row is not None
        assert row["raw_evidence_id"] == evidence_id


# ── execute_merge — decay and archive ─────────────────────────────────────────

class TestExecuteMergeDecay:
    def test_archived_count_in_stats(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            INSERT INTO events
                (project_id, session_id, created_at, event_type,
                 payload, content_hash, weight, mention_count)
            VALUES ('proj1', 'sess_old', 0, 'DECISION',
                    '{"description":"stale"}', 'stale_hash', 0.04, 1)
            """
        )
        conn.commit()
        stats = execute_merge(conn, "sess_new", [make_event(content_hash="new_h")])
        assert stats["archived"] >= 1

    def test_decay_not_applied_to_current_session(self, conn: sqlite3.Connection) -> None:
        e = make_event(content_hash="h1", weight=1.0, session_id="sess_current")
        execute_merge(conn, "sess_current", [e])
        row = conn.execute("SELECT weight FROM events WHERE content_hash='h1'").fetchone()
        assert row["weight"] == pytest.approx(1.0)


# ── execute_merge — replay idempotency (audit P1) ─────────────────────────────

class TestExecuteMergeReplayIdempotency:
    """A recovered job replays the SAME evidence slice (merge committed, but the
    worker was killed before the ingest cursor advanced). The merge must be a
    no-op on replay — no second ×0.92 decay tick, no extra mention_count bump.
    The receipt is keyed by raw evidence ID and commits with the merge effects.
    """

    def test_replay_same_evidence_is_skipped(self, conn: sqlite3.Connection) -> None:
        ev = store_evidence(conn, "proj1", "sess1", "transcript", b"slice-1")
        first = execute_merge(conn, "sess1", [make_event(content_hash="hx", evidence_id=ev)])
        assert first["inserted"] == 1
        second = execute_merge(conn, "sess1", [make_event(content_hash="hx", evidence_id=ev)])
        assert second == {
            "inserted": 0, "updated": 0, "superseded": 0, "cascaded": 0, "archived": 0,
            "rejected": 0,
        }

    def test_replay_does_not_rebump_mention_count(self, conn: sqlite3.Connection) -> None:
        ev = store_evidence(conn, "proj1", "sess1", "transcript", b"slice-2")
        # Pre-existing cross-session original so the merge folds an echo (+1 mention).
        conn.execute(
            "INSERT INTO events (project_id, session_id, created_at, event_type, "
            "payload, content_hash, weight, mention_count) VALUES "
            "('proj1','sess0',0,'DECISION','{\"description\":\"Use SQLite for local storage\"}',"
            "'hash_a',1.0,1)"
        )
        conn.commit()
        execute_merge(conn, "sess1", [make_event(session_id="sess1", content_hash="hash_a", evidence_id=ev)])
        assert get_row(conn, "hash_a")["mention_count"] == 2
        # Replay the same evidence slice — must not climb to 3.
        execute_merge(conn, "sess1", [make_event(session_id="sess1", content_hash="hash_a", evidence_id=ev)])
        assert get_row(conn, "hash_a")["mention_count"] == 2

    def test_replay_does_not_reapply_decay(self, conn: sqlite3.Connection) -> None:
        ev = store_evidence(conn, "proj1", "sess_new", "transcript", b"slice-3")
        conn.execute(
            "INSERT INTO events (project_id, session_id, created_at, event_type, "
            "payload, content_hash, weight, mention_count) VALUES "
            "('proj1','sess_old',0,'DECISION','{\"description\":\"stale\"}','stale_hash',0.5,1)"
        )
        conn.commit()
        execute_merge(conn, "sess_new", [make_event(content_hash="newh", session_id="sess_new", evidence_id=ev)])
        w1 = conn.execute("SELECT weight FROM events WHERE content_hash='stale_hash'").fetchone()["weight"]
        assert w1 == pytest.approx(0.5 * DECAY_FACTOR)
        # Replay — the ×0.92 decay tick must NOT fire a second time.
        execute_merge(conn, "sess_new", [make_event(content_hash="newh", session_id="sess_new", evidence_id=ev)])
        w2 = conn.execute("SELECT weight FROM events WHERE content_hash='stale_hash'").fetchone()["weight"]
        assert w2 == pytest.approx(w1)

    def test_distinct_evidence_still_merges(self, conn: sqlite3.Connection) -> None:
        """The guard keys on evidence id, not content: a genuinely new evidence
        slice merges normally — it must not be mistaken for a replay."""
        ev1 = store_evidence(conn, "proj1", "sess1", "transcript", b"ev-a")
        ev2 = store_evidence(conn, "proj1", "sess1", "transcript", b"ev-b")
        # Distinct descriptions so the R3 echo guard doesn't fold the second event.
        execute_merge(conn, "sess1", [make_event(
            content_hash="h1", payload={"description": "Use Redis for the cache layer"}, evidence_id=ev1)])
        stats = execute_merge(conn, "sess1", [make_event(
            content_hash="h2", payload={"description": "Use Postgres for durable storage"}, evidence_id=ev2)])
        assert stats["inserted"] == 1

    def test_no_evidence_id_is_not_guarded(self, conn: sqlite3.Connection) -> None:
        """Merges without an evidence id (no durable witness) keep prior behavior:
        the guard is inert, so back-to-back merges still process."""
        execute_merge(conn, "sess1", [make_event(
            content_hash="ng1", payload={"description": "Adopt FastAPI for the gateway"})])
        stats = execute_merge(conn, "sess1", [make_event(
            content_hash="ng2", payload={"description": "Adopt Uvicorn as the ASGI server"})])
        assert stats["inserted"] == 1


# ── execute_merge — transaction and rollback ──────────────────────────────────

class TestExecuteMergeTransaction:
    def test_exception_rolls_back_insert_and_records_failure(self, conn: sqlite3.Connection) -> None:
        event = make_event(content_hash="bad")
        # Fail after the insert so an absent rollback leaves a visible row.
        with patch("cognikernel.delta.merge.find_superseded", side_effect=RuntimeError("boom")):
            with pytest.raises(RuntimeError, match="boom"):
                execute_merge(conn, "sess1", [event])
        assert event.id is None
        assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0
        row = conn.execute("SELECT * FROM extraction_failures").fetchone()
        assert row is not None
        assert row["stage"] == "delta.merge"
        assert "boom" in row["error_message"]

    def test_exception_rolls_back_events_and_archival(self, conn: sqlite3.Connection) -> None:
        from cognikernel.delta.decay import apply_decay_pass

        stale = make_event(
            content_hash="stale", session_id="old", weight=0.052,
            payload={"description": "Use paper invoices for billing"},
        )
        insert_event(conn, stale)
        bad_event = make_event(content_hash="bad")
        def abort_after_decay(*args):
            apply_decay_pass(*args)
            raise RuntimeError("rollback test")

        with patch("cognikernel.delta.merge.apply_decay_pass", side_effect=abort_after_decay):
            with pytest.raises(RuntimeError, match="rollback test"):
                execute_merge(conn, "sess1", [bad_event])
        assert get_row(conn, "bad") is None
        row = get_row(conn, "stale")
        assert (row["weight"], row["archived"], row["archived_at"]) == (0.052, 0, None)
        assert conn.execute("SELECT COUNT(*) FROM session_decay_receipts").fetchone()[0] == 0

        assert execute_merge(conn, "sess1", [bad_event])["archived"] == 1
        row = get_row(conn, "stale")
        assert row["archived_at"] is not None
        assert conn.execute("SELECT COUNT(*) FROM session_decay_receipts").fetchone()[0] == 1

    def test_projection_invalidated_after_merge(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            INSERT INTO state_projections
                (project_id, built_at, event_id_high_water,
                 hard_constraints, ranked_decisions, component_map,
                 graveyard, active_threads, summary)
            VALUES ('proj1', 0, 100, '[]', '[]', '{}', '[]', '[]', '')
            """
        )
        conn.commit()
        execute_merge(conn, "sess1", [make_event()])
        row = conn.execute(
            "SELECT event_id_high_water FROM state_projections WHERE project_id='proj1'"
        ).fetchone()
        assert row["event_id_high_water"] == -1

    def test_event_id_set_on_candidate_after_insert(self, conn: sqlite3.Connection) -> None:
        e = make_event(content_hash="h1")
        assert e.id is None
        execute_merge(conn, "sess1", [e])
        assert e.id is not None and e.id > 0


# ── MAX_EVENT_WEIGHT ───────────────────────────────────────────────────────────────

class TestMaxWeightConstant:
    def test_max_weight_value(self) -> None:
        assert MAX_EVENT_WEIGHT == pytest.approx(5.0)

