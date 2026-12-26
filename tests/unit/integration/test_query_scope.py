"""Delivery boundaries for worker memory across pull, push and explanation."""
from dataclasses import replace

import pytest

from cognikernel.config import Config
from cognikernel.integration.explain_recall import explain_recall, render_explain
from cognikernel.integration.query import (
    find_related_memory, recall_for_prompt, recall_memory, surface_prohibitions_for_edit,
)
from cognikernel.integration.resources import render_section
from cognikernel.integration.session import init_project, session_capture
from cognikernel.model import Event
from cognikernel.storage.connection import get_connection, get_db_path
from cognikernel.storage.events import insert_event
from cognikernel.storage.evidence import store_evidence
from cognikernel.storage.reports import record_report


@pytest.fixture
def project(tmp_path, monkeypatch):
    project = tmp_path / "repo"
    project.mkdir()
    cfg = Config.load(project_path=project)
    pid = init_project(project, config=cfg)
    monkeypatch.setattr("cognikernel.embedding.model.is_ready", lambda: False)
    monkeypatch.setattr("cognikernel.embedding.model.embed_text", lambda text: None)
    monkeypatch.setattr("cognikernel.integration.claim_delivery._checkout", lambda path: ("abc123", True))
    with get_connection(get_db_path(cfg, pid)) as conn:
        yield str(project), pid, cfg, conn


def _worker(conn, pid, worker, text, *, revision="abc123", key="", event_type="DECISION"):
    payload = {"description": text, "swarm_scope": "team", "affected_files": ["cache.py"]}
    cwd = conn.execute("SELECT value FROM meta WHERE key='project_path'").fetchone()[0]
    evidence_id = store_evidence(conn, pid, worker, "jsonl_transcript", text, metadata={
        "swarm_parent": "team", "swarm_cwd": cwd, "head_sha": revision,
    })
    return insert_event(conn, Event(pid, worker, event_type, payload, worker,
                                    evidence_id=evidence_id, decision_key=key, captured_at_sha=revision))


def test_conflicting_workers_qualify_even_a_single_matching_candidate(project, monkeypatch):
    path, pid, cfg, conn = project
    first = _worker(conn, pid, "a", "Redis for shared cache", key="shared cache")
    _worker(conn, pid, "b", "PostgreSQL for shared cache", key="shared cache")
    session_capture(path, "pending", '{"content":"private correction"}', config=cfg)
    query = "Redis"
    data = explain_recall(conn, pid, query, cfg, claim_id=first, project_path=path)
    assert data["claim"]["reason"] == "conflict"
    assert not data["candidates"] and not data["ck1"]["injected"]
    assert data["ck1"]["notice_only"]
    assert "Conflicting worker proposals" in render_explain(data)
    for text in (
        recall_memory(path, query, limit=1),
        find_related_memory(path, query),
        recall_for_prompt(path, query),
        render_section(pid, "decisions", cfg, project_path=path),
    ):
        assert "handoff incomplete" in text and "Conflicting worker proposals" in text, text
        assert "Redis for" not in text and "PostgreSQL for" not in text
        assert "No decisions recorded" not in text and "No stored decisions" not in text
    # The lexical fallback must respect the same exclusions.
    monkeypatch.setattr("cognikernel.storage.fts.fts_enabled", lambda conn: False)
    assert "Conflicting worker proposals" in recall_memory(path, query)
    warning = recall_for_prompt(path, "unrelatedzz")
    tight = replace(cfg, query_injection_max_tokens=(len(warning) + 3) // 4)
    assert warning and recall_for_prompt(path, query, config=tight) == warning


def test_old_workers_cannot_hide_new_dissent_or_retain_credit_on_dirty_checkout(project, monkeypatch):
    path, pid, cfg, conn = project
    text = "Redis rate limit counters pass concurrent gateway instance tests with a shared budget"
    query = "implement rate limit counters for gateway instances"
    for i in range(16):
        _worker(conn, pid, str(i), text, revision="deadbeef")
    current = _worker(conn, pid, "current", text)
    record_report(conn, pid, current, report_id="first", kind="check", origin_id="run1", method_id="pytest")
    first = recall_for_prompt(path, query, session_id="reader")
    assert "checked: 1 method" in first and "abc123" in first, first
    record_report(conn, pid, current, report_id="later", kind="check", origin_id="run2", outcome="dispute")
    data = explain_recall(conn, pid, query, cfg, limit=1, per_axis=1, session_id="reader", project_path=path)
    assert data["ck1"]["injected"] == [current] and data["candidates"][0]["id"] == current
    for result in (
        recall_memory(path, query, limit=1),
        find_related_memory(path, query),
        recall_for_prompt(path, query, session_id="reader"),
        render_section(pid, "decisions", cfg, project_path=path),
        render_explain(data),
    ):
        assert "abc123" in result and "deadbeef" not in result, result
        assert "disputed" in result and "checked:" not in result, result
    clean = _worker(conn, pid, "clean", "invalidation policy tests pass")
    record_report(conn, pid, clean, report_id="pass", kind="check", origin_id="run3", method_id="pytest")
    monkeypatch.setattr("cognikernel.integration.claim_delivery._checkout", lambda path: ("abc123", False))
    dirty = recall_memory(path, "invalidation counters")
    assert "worktree changed" in dirty and "checked:" not in dirty and "disputed" in dirty


def test_withheld_dense_hit_does_not_disable_lexical_fallback(project, monkeypatch):
    path, pid, cfg, conn = project
    worker = _worker(conn, pid, "stale", "Redis cache policy from an old checkout", revision="deadbeef")
    decision = insert_event(conn, Event(pid, "user", "DECISION", {
        "description": "Redis cache policy uses shared invalidation", "authority": "user_stated",
    }, "user-policy"))
    monkeypatch.setattr("cognikernel.embedding.model.warm", lambda: None)
    monkeypatch.setattr("cognikernel.embedding.model.is_ready", lambda: True)
    monkeypatch.setattr("cognikernel.embedding.retrieval.recall", lambda *a, **k: [
        {"id": worker, "event_type": "DECISION", "description": "Redis cache policy from an old checkout", "score": 0.9},
    ])
    monkeypatch.setattr("cognikernel.storage.fts.fts_enabled", lambda _: False)

    result = recall_memory(path, "Redis cache policy", limit=1, config=cfg)
    assert "Redis cache policy uses shared invalidation" in result
    assert "old checkout" not in result and "another revision or checkout" in result
    explanation = explain_recall(conn, pid, "Redis cache policy", cfg, limit=1, project_path=path)
    assert explanation["fallback"] == "legacy lexical scan"
    assert [hit["id"] for hit in explanation["candidates"]] == [decision]
    assert "another revision or checkout" in render_explain(explanation)


def test_pretool_cannot_restate_worker_policy_as_user_authority(project):
    path, pid, cfg, conn = project
    rule = "Never persist customer payment credentials in application log files"
    _worker(conn, pid, "worker", rule, event_type="CONSTRAINT_HARD")
    cfg = replace(cfg, pretool_prohibition_surface_enabled=True)
    assert surface_prohibitions_for_edit(path, rule, config=cfg) == ""
    assert rule not in render_section(pid, "constraints", cfg, project_path=path)
    insert_event(conn, Event(pid, "user", "CONSTRAINT_HARD", {
        "description": rule, "authority": "user_stated",
    }, "user"))
    assert rule in surface_prohibitions_for_edit(path, rule, config=cfg)
    assert render_section(pid, "constraints", cfg, project_path=path).count(rule) == 1
