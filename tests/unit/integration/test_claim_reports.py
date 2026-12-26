"""Swarm fixtures: a report ID identifies a delivery, an origin identifies evidence."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from cognikernel.compression.weights import repetition_factor
from cognikernel.config import Config
from cognikernel.delta.merge import execute_merge
from cognikernel.injection.template import _render_decisions
from cognikernel.integration.cli import main
from cognikernel.integration.query import recall_memory
from cognikernel.integration.session import rebuild_from_raw, session_end
from cognikernel.integration.why import explain_claims
from cognikernel.model import Event, Verification
from cognikernel.storage.connection import get_connection, get_db_path, resolve_project_id
from cognikernel.storage.events import get_events_for_projection, insert_event, set_superseded_by
from cognikernel.storage.evidence import store_evidence
from cognikernel.storage.projections import build_projection, load_or_rebuild, projection_to_events
from cognikernel.storage.reports import record_report, verifications


def claim(session="lead", name="Redis", authority="assistant_decided"):
    return Event(
        "p", session, "DECISION",
        {"description": f"Use {name} for the production cache to reduce request latency.",
         "authority": authority},
        content_hash=name, decision_key="production cache",
    )


@pytest.mark.parametrize("workers", [1, 4, 16])
def test_reports_vs_independent_checks(conn, workers):
    for i in range(workers):
        event = claim(str(i))
        event.evidence_id = store_evidence(conn, "p", str(i), "transcript", f"worker {i}")
        execute_merge(conn, str(i), [event])
    original = explain_claims(conn, "p", "Redis")[0]
    assert original["mention_count"] == len(original["provenance"]) == workers
    assert original["verification"]["status"] == "unknown"
    assert original["importance"]["factors"]["repetition"] == 1
    baseline = load_or_rebuild(conn, "p").ranked_decisions[0]["weight"]
    for i in range(workers):
        record_report(conn, "p", event.id, report_id=f"copy/{i}", kind="repeat", origin_id="brief/7")
    copied = load_or_rebuild(conn, "p").ranked_decisions[0]
    assert copied["verification"]["repeats"] == workers
    assert copied["weight"] == baseline
    for i in range(workers):
        for delivery in ("test", "forward"):
            record_report(conn, "p", event.id, report_id=f"{delivery}/{i}", kind="check",
                          origin_id=f"run/{i}", method_id=f"method/{i}")
    checked = explain_claims(conn, "p", "Redis")[0]
    assert checked["verification"]["checks"] == workers
    assert checked["verification"]["methods"] == workers
    assert checked["verification"]["reproductions"] == 0
    assert checked["verification"]["status"] == ("verified" if workers > 1 else "checked")
    assert len(checked["verification"]["reports"]) == 3 * workers
    assert checked["importance"]["factors"]["repetition"] == repetition_factor(1 + workers)
    assert checked["authority"] == "assistant_decided"
    assert checked["importance"]["weight"] == load_or_rebuild(conn, "p").ranked_decisions[0]["weight"]


def test_overlap_links_methods_transitively_and_retries_cannot_relabel_them(conn):
    eid = insert_event(conn, claim())
    for i, (origin, method) in enumerate([("one", "A"), ("two", "B"), ("one", "B"), ("three", "C")]):
        record_report(conn, "p", eid, report_id=str(i), kind="check", origin_id=origin, method_id=method)
    assert verifications(conn, "p")[eid] == Verification(checks=3, methods=2, reproductions=1)
    with pytest.raises(ValueError, match="different report"):
        record_report(conn, "p", eid, report_id="0", kind="check", origin_id="one", method_id="D")
    with pytest.raises(ValueError, match="Only checks"):
        record_report(conn, "p", eid, report_id="copy", kind="repeat", origin_id="one", method_id="A")


def test_minority_dispute_survives_and_does_not_leak_back_in_time(conn):
    eid = insert_event(conn, claim())
    for i in range(4):
        record_report(conn, "p", eid, report_id=str(i), kind="check", origin_id=f"a{i}", method_id=f"m{i}")
    conn.execute("UPDATE claim_reports SET recorded_at=50")
    conn.commit()
    record_report(conn, "p", eid, report_id="dissent", kind="check", origin_id="b", outcome="dispute")
    early = build_projection(conn, "p", get_events_for_projection(conn, "p"), built_at=51)
    assert projection_to_events(early)[0].verification == Verification(checks=4, methods=4)
    current = projection_to_events(load_or_rebuild(conn, "p"))[0]
    assert current.verification == Verification(checks=4, methods=4, disputes=1)
    assert current.weight < early.ranked_decisions[0]["weight"]
    for ckl in (True, False):
        assert "[disputed]" in _render_decisions([current], ckl_mode=ckl)


def test_delivery_retry_unknown_and_invalid_origins(conn):
    eid = insert_event(conn, claim())
    assert record_report(conn, "p", eid, report_id="delivery", kind="unknown")
    assert not record_report(conn, "p", eid, report_id="delivery", kind="unknown")
    with pytest.raises(ValueError, match="different report"):
        record_report(conn, "p", eid, report_id="delivery", kind="check", origin_id="check")
    for kind, origin in [("check", None), ("repeat", " "), ("unknown", "fake"), ("check", "a\nb")]:
        with pytest.raises(ValueError):
            record_report(conn, "p", eid, report_id="bad", kind=kind, origin_id=origin)
    with pytest.raises(ValueError):
        record_report(conn, "other", eid, report_id="bad", kind="unknown")
    assert verifications(conn, "p") == {eid: Verification(unknown=1)}
    assert not verifications(conn, "other")


def test_report_delivery_retry_requires_the_same_source_occurrence(conn):
    eid = insert_event(conn, claim())
    original = store_evidence(conn, "p", "a", "transcript", "run output")
    other = store_evidence(conn, "p", "b", "transcript", "different output")
    fields = dict(report_id="delivery", kind="check", origin_id="run", method_id="probe")
    assert record_report(conn, "p", eid, source_evidence_id=original, **fields)
    assert not record_report(conn, "p", eid, source_evidence_id=original, **fields)
    for source in (other, None):
        with pytest.raises(ValueError, match="different report"):
            record_report(conn, "p", eid, source_evidence_id=source, **fields)
    assert conn.execute("SELECT source_evidence_id FROM claim_reports").fetchone()[0] == original


def test_concurrent_workers_forward_one_observation(tmp_db):
    with get_connection(tmp_db) as conn:
        eid = insert_event(conn, claim())
        load_or_rebuild(conn, "p")

    def deliver(i):
        with get_connection(tmp_db) as conn:
            return record_report(conn, "p", eid, report_id=f"worker/{i}", kind="check",
                                 origin_id="one-shared-test", method_id="pytest/cache")

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(deliver, list(range(16)) * 2)) == 16
    with get_connection(tmp_db) as conn:
        assert projection_to_events(load_or_rebuild(conn, "p"))[0].verification == Verification(checks=1, methods=1)
        assert conn.execute("SELECT COUNT(*) FROM claim_reports").fetchone()[0] == 16


def test_checks_do_not_transfer_to_another_claim_on_same_topic(conn):
    first = insert_event(conn, claim())
    record_report(conn, "p", first, report_id="old", kind="check", origin_id="test")
    corrected = insert_event(conn, claim("maintainer", "SQLite", "user_stated"))
    records = projection_to_events(load_or_rebuild(conn, "p"))
    assert [r.id for r in records] == [corrected]
    assert records[0].verification == Verification()
    set_superseded_by(conn, first, corrected)
    with pytest.raises(ValueError, match="superseded"):
        record_report(conn, "p", first, report_id="late", kind="check", origin_id="run2")
    assert explain_claims(conn, "p", str(first))[0]["verification"]["checks"] == 1


def test_cli_recall_and_sidecar(tmp_path, monkeypatch, capsys):
    project = tmp_path / "project"
    project.mkdir()
    cfg = Config.load(project_path=project)
    pid = resolve_project_id(project, cfg)
    session_end(project, "s", "We decided to use SQLite for local storage because it requires no external server.",
                config=cfg)
    with get_connection(get_db_path(cfg, pid)) as conn:
        eid = explain_claims(conn, pid, "SQLite")[0]["id"]
    capsys.readouterr()

    def cli(command, *args):
        monkeypatch.setattr("sys.argv", ["cognikernel", command, str(project), str(eid), *args])
        main()
        return capsys.readouterr().out

    cli("report", "--kind", "check", "--origin", "test/a", "--method", "schema-probe", "--report-id", "run/agent")
    assert "1 independent method" in cli("why")
    summary = json.loads(cli("why", "--json"))["claims"][0]["verification"]
    assert summary["checks"] == 1 and summary["reports"][0]["origin_id"] == "test/a"
    recalled = recall_memory(str(project), "SQLite local storage", config=cfg)
    assert "[checked: 1 method]" in recalled and "test/a" not in recalled
    assert summary["reports"][0]["method_id"] == "schema-probe"
    cli("report", "--kind", "check", "--origin", "test/b", "--method", "schema-probe", "--report-id", "rerun")
    assert "[reproduced: 2 checks, 1 method]" in recall_memory(str(project), "SQLite local storage", config=cfg)
    cli("report", "--kind", "check", "--origin", "test/c", "--method", "trace", "--report-id", "trace/1")
    summary = json.loads(cli("why", "--json"))["claims"][0]["verification"]
    assert summary["credit"] == 2 and summary["reproductions"] == 1
    recalled = recall_memory(str(project), "SQLite local storage", config=cfg)
    assert "[verified by 2 independent methods]" in recalled and "schema-probe" not in recalled
    rebuilt = rebuild_from_raw(project, config=cfg)
    with get_connection(Path(rebuilt["sidecar_path"])) as conn:
        assert explain_claims(conn, pid, "SQLite")[0]["verification"] == summary
