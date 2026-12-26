"""Real capture and merge paths with local, disposable host transcripts."""
import json
import subprocess
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from cognikernel.config import Config
from cognikernel.integration import hooks
from cognikernel.integration.codex_sync import sync_codex_rollouts
from cognikernel.integration.session import process_jobs, rebuild_from_raw, render_state, session_capture
from cognikernel.integration.why import explain_claims
from cognikernel.storage.connection import get_connection, get_db_path, resolve_project_id

NODE = "tests/test_cache.py::test_redis"
CLAIM = f"{NODE} passes."
DECISION = "We decided to use Redis for the production cache because it supports shared expiration."


def jsonl(*rows):
    return "".join(json.dumps(r) + "\n" for r in rows)


def item(kind, **fields):
    return {"type": "response_item", "payload": {"type": kind, **fields}}


def call(identifier, command="python -m pytest -v"):
    return item("function_call", name="exec_command", call_id=identifier, arguments=json.dumps({"cmd": command}))


def result(identifier, status="PASSED", node=NODE):
    data = {"output": f"{node} {status} [100%]\n", "exit_code": int(status == "FAILED")}
    return item("function_call_output", call_id=identifier, output=json.dumps(data))


@pytest.fixture
def host(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / ".cognikernel").mkdir()
    (project / ".cognikernel" / "config.toml").write_text(
        "capture_subagents = true\ncodex_sync_enabled = true\n", encoding="utf-8",
    )
    cfg = replace(Config.load(project_path=project), codex_home=tmp_path / "codex")
    (cfg.codex_home / "sessions").mkdir(parents=True)
    pid = resolve_project_id(project, cfg)
    monkeypatch.setattr("cognikernel.delta.merge._store_event_embedding", lambda *args: None)
    return project, cfg, pid


def rollout(host, worker, *records, parent="parent", sha=None):
    project, cfg, _ = host
    path = cfg.codex_home / "sessions" / f"rollout-{worker}.jsonl"
    meta = {"id": worker, "cwd": str(project), "source": {"subagent": {
        "thread_spawn": {"parent_thread_id": parent, "agent_path": "/root/" + worker}}}}
    if sha:
        meta["git"] = {"commit_hash": sha}
    path.write_text(jsonl({"type": "session_meta", "payload": meta}, *records), encoding="utf-8")
    return path


def drain(host, query="test_redis"):
    project, cfg, pid = host
    sync_codex_rollouts(project, cfg)
    assert process_jobs(project, config=cfg)["failed"] == 0
    with get_connection(get_db_path(cfg, pid)) as conn:
        return explain_claims(conn, pid, query)


@pytest.mark.parametrize("order", [("Redis", "PostgreSQL"), ("PostgreSQL", "Redis")])
def test_conflicting_worker_choices_abstain_in_both_orders_until_human_correction(host, capsys, order):
    from cognikernel.integration.cli import _cmd_why
    from cognikernel.integration.query import recall_memory

    project, cfg, _ = host
    for database in order:
        rollout(host, database, item("message", role="assistant",
                                     content=f"We decided to use {database} for the primary datastore."), sha="abc")
        drain(host)
    block = render_state(project, cfg)
    assert "Conflicting worker proposals withheld" in block
    assert all(database not in block for database in order)
    recall = recall_memory(str(project), "primary datastore", config=cfg)
    assert "Conflicting worker proposals withheld" in recall
    assert all(database not in recall for database in order)

    audit = Namespace(project_path=str(project), subject="primary datastore", limit=5, as_json=True)
    _cmd_why(audit)
    decisions = json.loads(capsys.readouterr().out)["claims"]
    assert {row["worker_delivery"]["status"] for row in decisions} == {"conflict"}
    ids = {row["id"] for row in decisions}
    assert all(set(row["worker_delivery"]["siblings"]) == ids - {row["id"]} for row in decisions)

    human = item("message", role="user", content="We decided to use SQLite for the primary datastore.")
    session_capture(project, "human", jsonl(human), cfg, head_sha="abc", evidence_source_type="codex_rollout")
    drain(host)
    rollout(host, "late", item("message", role="assistant",
                               content="We decided to use MongoDB for the primary datastore."), sha="abc")
    drain(host)
    block = render_state(project, cfg)
    assert "SQLite" in block
    assert all(name not in block for name in (*order, "MongoDB"))
    assert "Conflicting worker proposals withheld" not in block


def test_late_old_branch_cannot_hide_current_dissent_and_dirty_files_qualify_checks(host):
    from cognikernel.integration.query import recall_memory

    project, cfg, _ = host

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(project), "-c", "user.name=CogniKernel Tests",
             "-c", "user.email=tests@example.invalid", *args],
            check=True, capture_output=True, text=True, timeout=12,
        ).stdout.strip()

    git("init", "-b", "base")
    source = project / "cache.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "Old cache")
    old = git("rev-parse", "HEAD")
    git("switch", "-c", "new-cache")
    source.write_text("VALUE = 2\n", encoding="utf-8")
    git("commit", "-am", "Change cache")
    current = git("rev-parse", "HEAD")

    answer = item("message", role="assistant", content=CLAIM)
    rollout(host, "current-dissent", call("current"), result("current", "FAILED"), answer, sha=current)
    drain(host)
    rollout(host, "late-from-base", call("old"), result("old"), answer, sha=old)
    drifted = drain(host)
    assert {claim["verification"]["status"] for claim in drifted} == {"checked", "disputed"}

    current_block = render_state(project, cfg)
    assert f"recorded revision {current}" in current_block and "[disputed]" in current_block
    assert "another revision or checkout" in current_block
    assert "[checked" not in current_block and old not in current_block
    current_recall = recall_memory(str(project), "test_redis", config=cfg)
    assert current in current_recall and old not in current_recall
    assert "[disputed]" in current_recall and "[checked" not in current_recall

    git("switch", "base")
    old_block = render_state(project, cfg)
    assert f"recorded revision {old}" in old_block and "[checked" in old_block
    assert current not in old_block
    source.write_text("VALUE = 3\n", encoding="utf-8")
    changed = render_state(project, cfg)
    assert "worktree changed" in changed and "[checked" not in changed
    assert "[checked" not in recall_memory(str(project), "test_redis", config=cfg)


@pytest.mark.parametrize("desktop", [False, True, "quoted-path"])
def test_revision_changing_worker_cannot_attribute_later_checks_to_header(host, desktop):
    project, cfg, _ = host
    answer = item("message", role="assistant", content=CLAIM)
    path = rollout(host, "switching", answer, sha="abc")
    initial, = drain(host)
    assert initial["verification"]["status"] == "unknown"
    git_command = 'git -C "C:/Project With Spaces" switch different' if desktop == "quoted-path" else "git switch different"
    command = (item("custom_tool_call", call_id="switch", name="exec",
                    input="text(await tools.exec_command({cmd:" + json.dumps(git_command) + "}))")
               if desktop else call("switch", "git -C . checkout different"))
    with path.open("a", encoding="utf-8") as f:
        f.write(jsonl(command, result("switch"), call("passed"), result("passed"), answer))
    after, = drain(host)
    assert after["verification"] == initial["verification"]
    assert sync_codex_rollouts(project, cfg)["captured"] == 0


@pytest.mark.parametrize("same_swarm", [True, False])
def test_opposite_test_predictions_are_withheld_without_combining_reports(host, same_swarm):
    from cognikernel.integration.claim_delivery import read_claim_delivery
    from cognikernel.integration.query import recall_memory

    project, cfg, pid = host
    rollout(host, "pass", item("message", role="assistant", content=f"{NODE} passes."), sha="abc")
    rollout(host, "fail", item("message", role="assistant", content=f"./{NODE} failed."),
            sha="abc", parent="parent" if same_swarm else "other")
    claims = drain(host)
    assert len(claims) == 2
    with get_connection(get_db_path(cfg, pid)) as conn:
        deliveries = read_claim_delivery(conn, pid, project)
    ids = {claim["id"] for claim in claims}
    assert all(deliveries[eid].reason == "conflict" and set(deliveries[eid].siblings) == ids - {eid} for eid in ids)
    for block in (render_state(project, cfg), recall_memory(str(project), "test_redis", config=cfg)):
        assert "Conflicting worker proposals withheld" in block
        assert NODE not in block


def test_worker_extraction_keeps_provenance_but_cannot_set_project_state(monkeypatch):
    from cognikernel.extraction.pipeline import SessionMetadata
    from cognikernel.integration.swarm import worker_events
    from cognikernel.model import Event

    def extract(*args, **kwargs):
        return [
            Event("p", "worker", kind, {"description": DECISION, "authority": "user_stated",
                                        "provenance": "pattern"}, "original", decision_key="cache")
            for kind in ("DECISION", "COMPONENT_STATUS", "THREAD_OPEN", "THREAD_CLOSE")
        ]

    monkeypatch.setattr("cognikernel.integration.swarm.extract_session", extract)
    meta = SessionMetadata("p", "worker", 0, 0)
    proposal, = worker_events("codex_rollout", "", meta, "legacy", "parent", "abc", "/repo")
    assert proposal.event_type == "DECISION" and proposal.decision_key == "cache"
    assert proposal.payload["authority"] == "assistant_decided"
    assert proposal.payload["provenance"] == "pattern"
    assert proposal.payload["swarm_scope"] and proposal.content_hash != "original"


def test_identical_worker_captures_preserve_ownership_through_retries(host, caplog):
    project, cfg, pid = host
    raw = jsonl({"type": "assistant", "message": {"content": [{"type": "text", "text": DECISION}]}})

    def capture(worker, parent="lead", **changes):
        options = {"head_sha": "abc", "swarm_parent": parent, "config": cfg, **changes}
        return session_capture(project, worker, raw, **options)

    first = capture("worker-a")
    assert capture("worker-a") == first
    assert capture("worker-b")["evidence_id"] != first["evidence_id"]
    assert capture("worker-a", "different-parent")["rejected"] == "owner_mismatch"
    assert capture("worker-a", head_sha="def")["rejected"] == "owner_mismatch"
    assert capture("worker-a", swarm_parent=None)["rejected"] == "owner_mismatch"
    assert capture("worker-a", evidence_source_type="codex_rollout")["rejected"] == "owner_mismatch"
    assert capture("worker-a", swarm_cwd=str(project.parent))["rejected"] == "invalid_project"
    assert capture("worker-c", config=replace(cfg, capture_subagents=False))["rejected"] == "source_disabled"
    assert capture("lead")["rejected"] == "invalid_worker_scope"

    assert process_jobs(project, config=cfg)["failed"] == 0
    assert capture("worker-a")["job_id"] is None
    assert capture("worker-a", "different-parent")["rejected"] == "owner_mismatch"
    with get_connection(get_db_path(cfg, pid)) as conn:
        rows = conn.execute("SELECT session_id FROM raw_evidence ORDER BY session_id").fetchall()
        assert [row[0] for row in rows] == ["worker-a", "worker-b"]
        claim, = explain_claims(conn, pid, "Redis")
    reports = claim["verification"]["reports"]
    assert {report["worker_id"] for report in reports} == {"worker-a", "worker-b"}
    assert claim["verification"]["checks"] == 0
    assert "different-parent" not in caplog.text and DECISION not in caplog.text


def test_competing_parents_cannot_both_enqueue_one_worker(host):
    project, cfg, pid = host
    raw = jsonl({"type": "assistant", "message": {"role": "assistant", "content": CLAIM}})
    # Set up the store first so the writers race on ownership, rather than schema creation.
    assert process_jobs(project, config=cfg)["failed"] == 0

    def capture(parent):
        return session_capture(project, "worker", raw, config=cfg, swarm_parent=parent)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(capture, ("parent-a", "parent-b")))
    assert sum(result["job_id"] is not None for result in results) == 1
    assert sum(result.get("rejected") == "owner_mismatch" for result in results) == 1
    with get_connection(get_db_path(cfg, pid)) as conn:
        assert conn.execute("SELECT count(*) FROM raw_evidence").fetchone()[0] == 1


def test_codex_multiple_workers_and_retries(host):
    project, cfg, pid = host
    answer = item("message", role="assistant", content=CLAIM)
    rollout(host, "agent-a", call("run1"), result("run1"), answer)
    first, = drain(host)
    rank = first["importance"]["factors"]["repetition"]
    assert rank > 1
    assert first["verification"]["status"] == "checked"

    rollout(host, "agent-b", call("run1"), result("run1"), answer)
    copied, = drain(host)
    v = copied["verification"]
    assert v["status"] == "checked"
    assert (v["checks"], v["methods"], v["reproductions"]) == (1, 1, 0)
    assert len(v["reports"]) == 2
    assert len({r["origin_id"] for r in v["reports"]}) == 1
    assert copied["importance"]["factors"]["repetition"] == rank

    windows_node = NODE.replace("/", "\\")
    rollout(host, "agent-c", call("run2", f"pytest -v {windows_node}"),
            result("run2", node=windows_node), answer)
    claim, = drain(host)
    assert claim["authority"] == "assistant_decided"
    v = claim["verification"]
    assert v["status"] == "reproduced"
    assert (v["checks"], v["methods"], v["reproductions"]) == (2, 1, 1)
    assert len(v["reports"]) == 3
    assert {r["worker_id"] for r in v["reports"]} == {"agent-a", "agent-b", "agent-c"}
    assert len({r["origin_id"] for r in v["reports"]}) == 2
    method = v["reports"][0]["method_id"]
    assert method and all(r["method_id"] == method for r in v["reports"])
    assert claim["importance"]["factors"]["repetition"] == rank
    assert sync_codex_rollouts(project, cfg)["jobs"] == 0
    rebuilt = rebuild_from_raw(project, config=cfg)
    with get_connection(Path(rebuilt["sidecar_path"])) as conn:
        assert explain_claims(conn, pid, "test_redis")[0]["verification"] == claim["verification"]


def test_independent_json_parsers_verify_then_dispute_the_exact_document(host):
    def output(identifier, code, text):
        return item("function_call_output", call_id=identifier,
                    output=json.dumps({"exit_code": code, "output": text}))

    py = "python -m json.tool settings.json"
    node = '''node -e "JSON.parse(require('fs').readFileSync('./settings.json', 'utf8'))"'''
    rollout(host, "python", call("a", py), output("a", 0, "{}"),
            item("message", role="assistant", content="settings.json is valid JSON."))
    rollout(host, "unrelated", call("b", node.replace("settings", "other")), output("b", 0, ""),
            call("c", node), output("c", 1, "Error: ENOENT"))
    first, = drain(host, "settings")
    assert first["verification"]["status"] == "checked"
    rollout(host, "node", call("d", node), output("d", 0, ""))
    checked, = drain(host, "settings")
    v = checked["verification"]
    assert v["status"] == "verified"
    assert v["checks"] == v["methods"] == v["credit"] == 2
    assert {r["method_id"] for r in v["reports"]} == {"node-json", "python-json"}
    rollout(host, "later", call("e", py), output("e", 1, "Expecting value: line 1 column 1 (char 0)"))
    disputed, = drain(host, "settings")
    assert disputed["verification"]["status"] == "disputed"
    assert disputed["verification"]["credit"] == 0


def test_codex_desktop_literal_command_and_dispute(host):
    rollout(host, "first", call("good"), result("good"), item("message", role="assistant", content=CLAIM))
    rollout(host, "second",
            item("custom_tool_call", call_id="bad", name="exec",
                 input='text(await tools.exec_command({cmd:"python -m pytest -v",yield_time_ms:25000}))'),
            item("custom_tool_call_output", call_id="bad", output=[
                {"type": "input_text", "text": json.dumps({"exit_code": 1, "output": f"{NODE} FAILED [100%]"})}
            ]), item("message", role="assistant", content=CLAIM))
    claim, = drain(host)
    assert claim["verification"]["status"] == "disputed"
    assert claim["verification"]["checks"] == claim["verification"]["disputes"] == 1
    assert claim["verification"]["methods"] == 1
    assert claim["verification"]["reproductions"] == 0
    assert len({r["method_id"] for r in claim["verification"]["reports"]}) == 1
    assert claim["importance"]["factors"]["repetition"] == 1


def test_mixed_pytest_failure_reports_each_node_independently(host):
    sibling = "tests/test_cache.py::test_other"
    answer = item("message", role="assistant", content=f"{NODE} passes.\n{sibling} passes.")
    mixed = item("function_call_output", call_id="mixed", output=json.dumps({
        "exit_code": 1, "output": f"{NODE} PASSED [ 50%]\n{sibling} FAILED [100%]",
    }))
    rollout(host, "mixed", call("mixed"), mixed, answer)
    passing, = drain(host, "test_redis")
    failing, = drain(host, "test_other")
    assert passing["verification"]["status"] == "checked"
    assert failing["verification"]["status"] == "disputed"


def test_successful_pytest_exit_does_not_substantiate_failed_node(host):
    output = item("function_call_output", call_id="inconsistent", output=json.dumps({
        "exit_code": 0, "output": f"{NODE} FAILED [100%]",
    }))
    rollout(host, "inconsistent", call("inconsistent"), output,
            item("message", role="assistant", content=CLAIM))
    claim, = drain(host)
    assert claim["verification"]["status"] == "unknown"


def test_failing_quiet_single_node_does_not_substantiate_passing_summary(host):
    output = item("function_call_output", call_id="inconsistent", output=json.dumps({
        "exit_code": 1, "output": "1 passed in 0.7s",
    }))
    rollout(host, "inconsistent", call("inconsistent", f"pytest -q {NODE}"), output,
            item("message", role="assistant", content=CLAIM))
    claim, = drain(host)
    assert claim["verification"]["status"] == "unknown"


@pytest.mark.parametrize("records", [
    [result("missing")],
    [call("a"), result("b")],
    [call("a"), result("a", node="tests/test_cache.py::test_other")],
    [call("a", "pytest -v; echo spoof"), result("a")],
    [call("a"), result("a", "SKIPPED")],
    [call("a"), result("a"), {"type": "event_msg", "payload": {"type": "task_started"}}],
    [item("message", role="assistant", content=f"{NODE} PASSED [100%]")],
])
def test_unproven_claim_never_gains_credit(host, records):
    rollout(host, "worker", *records, item("message", role="assistant", content=CLAIM))
    claim, = drain(host)
    assert claim["verification"]["status"] == "unknown"
    assert claim["verification"]["checks"] == 0


def test_call_and_result_arrive_in_separate_deltas(host):
    path = rollout(host, "worker", call("a"))
    assert not drain(host)
    with path.open("a", encoding="utf-8") as f:
        f.write(jsonl(result("a"), item("message", role="assistant", content=CLAIM)))
    claim, = drain(host)
    assert claim["verification"]["checks"] == 1
    with path.open("a", encoding="utf-8") as f:
        f.write(jsonl(item("message", role="assistant", content=CLAIM)))
    again, = drain(host)
    assert again["verification"] == claim["verification"]

    with path.open("a", encoding="utf-8") as f:
        f.write(jsonl({"type": "event_msg", "payload": {"type": "task_started"}},
                      call("b"), result("b"), item("message", role="assistant", content=CLAIM)))
    rerun, = drain(host)
    v = rerun["verification"]
    assert v["status"] == "reproduced"
    assert (v["checks"], v["methods"], v["reproductions"]) == (2, 1, 1)
    assert len(v["reports"]) == 2
    assert rerun["importance"]["factors"]["repetition"] == claim["importance"]["factors"]["repetition"]


def test_report_source_is_the_occurrence_containing_the_tool_result(host):
    project, cfg, pid = host
    path = rollout(host, "worker", call("a"), result("a"))
    assert not drain(host)
    with get_connection(get_db_path(cfg, pid)) as conn:
        source = conn.execute("SELECT id FROM raw_evidence WHERE session_id='worker'").fetchone()[0]
    with path.open("a", encoding="utf-8") as f:
        f.write(jsonl(item("message", role="assistant", content=CLAIM)))
    claim, = drain(host)
    assert claim["verification"]["status"] == "checked"
    assert claim["verification"]["reports"][0]["source_evidence_id"] == source
    with path.open("a", encoding="utf-8") as f:
        f.write(jsonl(item("message", role="assistant", content=CLAIM)))
    repeated, = drain(host)
    assert repeated["verification"] == claim["verification"]


def test_late_tool_only_worker_matches_exact_scope_and_can_dispute(host):
    rollout(host, "a", item("message", role="assistant", content=CLAIM), sha="abc")
    first, = drain(host)
    rollout(host, "b", call("wrong-swarm"), result("wrong-swarm"), parent="other", sha="abc")
    rollout(host, "c", call("wrong-revision"), result("wrong-revision"), sha="def")
    same, = drain(host)
    assert first["verification"] == same["verification"]
    rollout(host, "d", call("quiet", f"pytest -q {NODE}"),
            item("function_call_output", call_id="quiet",
                 output=json.dumps({"exit_code": 0, "output": "1 passed in 0.7s"})), sha="abc")
    checked, = drain(host)
    assert checked["verification"]["checks"] == 1
    rollout(host, "e", call("failed"), result("failed", "FAILED"), sha="abc")
    disputed, = drain(host)
    assert disputed["verification"]["status"] == "disputed"
    assert disputed["importance"]["factors"]["repetition"] == 1
    assert {r["worker_id"] for r in disputed["verification"]["reports"]} == {"a", "d", "e"}


def test_same_assertion_at_new_commit_starts_separate_observation(host):
    for commit in ("aaa", "bbb"):
        rollout(host, commit, call(commit), result(commit),
                item("message", role="assistant", content=CLAIM), sha=commit)
    claims = drain(host)
    assert {c["commit"]: c["verification"]["checks"] for c in claims} == {"aaa": 1, "bbb": 1}


def test_late_checks_and_copies_cannot_erase_one_dissenting_worker(host):
    project, cfg, pid = host
    answer = item("message", role="assistant", content=CLAIM)
    # Sixteen siblings. Fourteen carry one shared run, one reruns, one dissents.
    for i in range(14):
        rollout(host, f"copy-{i}", call("same"), result("same"), answer, sha="bbb")
    rollout(host, "rerun", call("fresh"), result("fresh"), sha="bbb")
    rollout(host, "dissent", call("failure"), result("failure", "FAILED"), sha="bbb")
    current, = drain(host)
    v = current["verification"]
    assert (v["checks"], v["methods"], v["reproductions"]) == (2, 1, 1)
    assert v["status"] == "disputed" and v["credit"] == 0 and v["disputes"] == 1
    assert len({r["worker_id"] for r in v["reports"]}) == 16

    rollout(host, "older", call("old"), result("old"), answer, sha="aaa")
    rollout(host, "unknown", call("unscoped"), result("unscoped"))
    after = {c["commit"]: c["verification"] for c in drain(host)}
    assert after["aaa"]["status"] == "checked"
    assert after["bbb"] == v

    # Even a direct report write cannot attach a worker's foreign revision
    # or unversioned source to a known revision.
    from cognikernel.storage.reports import record_report

    with get_connection(get_db_path(cfg, pid)) as conn:
        for worker in ("older", "unknown"):
            source = conn.execute("SELECT id FROM raw_evidence WHERE session_id=?", (worker,)).fetchone()[0]
            with pytest.raises(ValueError, match="worker claim scope"):
                record_report(conn, pid, current["id"], report_id=worker, kind="check",
                              origin_id=worker, method_id=worker, source_evidence_id=source)


def test_ordinary_proposals_merge_only_within_recorded_parent_and_revision(host):
    project, cfg, pid = host
    answer = item("message", role="assistant", content=DECISION)
    rollout(host, "a", answer, sha="aaa")
    rollout(host, "b", answer, sha="aaa")
    rollout(host, "c", answer, sha="bbb")
    rollout(host, "d", answer, sha="aaa", parent="other")
    drain(host, "Redis")

    def lineage(conn):
        claims = explain_claims(conn, pid, "Redis", limit=10)
        return sorted((c["commit"], sorted(r["worker_id"] for r in c["verification"]["reports"]))
                      for c in claims)

    expected = [("aaa", ["a", "b"]), ("aaa", ["d"]), ("bbb", ["c"])]
    with get_connection(get_db_path(cfg, pid)) as conn:
        assert lineage(conn) == expected
    rebuilt = rebuild_from_raw(project, config=cfg)
    with get_connection(Path(rebuilt["sidecar_path"])) as conn:
        assert lineage(conn) == expected


def test_pythonpath_scoped_claim_only_counts_matching_reruns(host):
    claim_text = f"This is a hard constraint: {NODE} passes with PYTHONPATH=src."
    rollout(host, "default", call("unscoped"), result("unscoped", "FAILED"))
    rollout(host, "first", call("a", f"PYTHONPATH=src python -m pytest -v {NODE}"), result("a"))
    assert not drain(host)
    rollout(host, "claimant", item("message", role="assistant", content=claim_text))
    first, = drain(host)
    assert first["verification"]["status"] == "checked"
    rollout(host, "second", call("b", f"$env:PYTHONPATH='src'; python -m pytest -v {NODE}"), result("b"))
    final, = drain(host)
    v = final["verification"]
    assert v["status"] == "reproduced"
    assert (v["checks"], v["methods"], v["reproductions"], v["disputes"]) == (2, 1, 1, 0)
    assert final["importance"]["factors"]["repetition"] == first["importance"]["factors"]["repetition"]


def test_earlier_tool_only_workers_reproduce_only_within_scope(host):
    rollout(host, "other-parent", call("x"), result("x", "FAILED"), parent="other", sha="abc")
    rollout(host, "other-sha", call("y"), result("y", "FAILED"), sha="def")
    rollout(host, "other-node", call("z"),
            result("z", "FAILED", node="tests/test_cache.py::test_other"), sha="abc")
    rollout(host, "observer", call("good"), result("good"), sha="abc")
    rollout(host, "rerun", call("again"), result("again", node=f"./{NODE}"), sha="abc")
    assert not drain(host)
    rollout(host, "claimant", item("message", role="assistant", content=CLAIM), sha="abc")
    claim, = drain(host)
    v = claim["verification"]
    assert v["status"] == "reproduced"
    assert (v["checks"], v["methods"], v["reproductions"]) == (2, 1, 1)
    assert {r["worker_id"] for r in v["reports"]} == {"claimant", "observer", "rerun"}


@pytest.mark.parametrize("support", [False, True])
def test_earlier_tool_only_worker_keeps_its_identity_and_dissent(host, support):
    rollout(host, "observer", call("bad"), result("bad", "FAILED"))
    assert not drain(host)
    records = [call("good"), result("good")] if support else []
    rollout(host, "claimant", *records, item("message", role="assistant", content=CLAIM))
    claim, = drain(host)
    v = claim["verification"]
    assert v["status"] == "disputed"
    assert v["checks"] == v["methods"] == int(support)
    assert (v["reproductions"], v["disputes"]) == (0, 1)
    dissent, = [r for r in v["reports"] if r["outcome"] == "dispute"]
    assert dissent["worker_id"] == "observer"
    assert claim["importance"]["factors"]["repetition"] == 1


def test_other_workdir_does_not_verify_the_current_checkout(host):
    rollout(host, "claimant", item("message", role="assistant", content=CLAIM))
    drain(host)
    other = item("function_call", name="exec_command", call_id="elsewhere",
                 arguments=json.dumps({"cmd": "pytest -v", "workdir": "../sibling"}))
    rollout(host, "observer", other, result("elsewhere"))
    claim, = drain(host)
    assert claim["verification"]["status"] == "unknown"
    assert claim["verification"]["checks"] == 0


def test_disabled_and_internal_reviews_are_ignored(host):
    project, cfg, _ = host
    rollout(host, "worker", item("message", role="assistant", content=CLAIM))
    path = cfg.codex_home / "sessions" / "rollout-internal.jsonl"
    path.write_text(jsonl({"type": "session_meta", "payload": {
        "cwd": str(project), "source": {"subagent": {"other": "guardian"}}}}))
    assert sync_codex_rollouts(project, replace(cfg, capture_subagents=False))["jobs"] == 0
    assert sync_codex_rollouts(project, cfg)["jobs"] == 1


def test_claude_uses_child_file_and_inherited_brief_is_not_user_authority(host, monkeypatch):
    project, cfg, pid = host
    parent = project / "parent.jsonl"
    parent.write_text(jsonl({"type": "user", "message": {"content": "We decided to adopt PostgreSQL."}}))
    for worker in ("worker1", "worker2"):
        child = project / f"{worker}.jsonl"
        child.write_text(jsonl(
            {"type": "user", "uuid": worker, "message": {"content": DECISION}},
            {"type": "assistant", "message": {"content": [{"type": "text", "text": DECISION}]}},
        ))
        payload = {"session_id": "parent", "cwd": str(project), "agent_id": worker,
                   "transcript_path": str(parent), "agent_transcript_path": str(child)}
        monkeypatch.setattr(hooks, "_read_payload", lambda: payload)
        hooks.subagent_stop_main()
    claim, = drain(host, "Redis")
    assert claim["authority"] == "assistant_decided"
    assert claim["verification"]["repeats"] == 2
    assert claim["verification"]["methods"] == claim["verification"]["reproductions"] == 0
    assert claim["importance"]["factors"]["repetition"] == 1
    assert len({r["origin_id"] for r in claim["verification"]["reports"]}) == 1
    with get_connection(get_db_path(cfg, pid)) as conn:
        assert not explain_claims(conn, pid, "PostgreSQL")


def test_claude_bash_and_read_are_scoped_to_matching_claim(host, monkeypatch):
    project, _, _ = host
    child = project / "worker.jsonl"
    child.write_text(jsonl(
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "a", "name": "Bash", "input": {"command": "pytest -v"}},
            {"type": "tool_use", "id": "b", "name": "Read", "input": {"file_path": "brief.md"}},
        ]}},
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "b", "content": DECISION},
            {"type": "tool_result", "tool_use_id": "a", "content": f"{NODE} PASSED [100%]"},
        ]}},
        {"type": "assistant", "message": {"content": [
            {"type": "text", "text": CLAIM + "\n" + DECISION},
        ]}},
    ))
    monkeypatch.setattr(hooks, "_read_payload", lambda: {
        "agent_transcript_path": str(child), "cwd": str(project), "session_id": "lead", "agent_id": "worker",
    })
    hooks.subagent_stop_main()
    checked, = [c for c in drain(host) if c["description"].startswith(NODE)]
    copied, = drain(host, "Redis")
    assert checked["verification"]["checks"] == 1
    assert checked["verification"]["methods"] == 1
    assert checked["verification"]["reports"][0]["method_id"]
    assert copied["verification"]["status"] == "repeated"
    assert copied["verification"]["checks"] == 0


def test_claude_mixed_revision_transcript_keeps_only_prior_prefix(host, monkeypatch):
    project, cfg, pid = host
    child = project / "worker.jsonl"
    answer = {"type": "assistant", "message": {"content": [{"type": "text", "text": CLAIM}]}}
    child.write_text(jsonl(answer))
    monkeypatch.setattr(hooks, "_read_payload", lambda: {
        "agent_transcript_path": str(child), "cwd": str(project),
        "session_id": "lead", "agent_id": "worker",
    })
    hooks.subagent_stop_main()
    initial, = drain(host)
    with child.open("a", encoding="utf-8") as stream:
        stream.write(jsonl({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "switch", "name": "Bash",
             "input": {"command": "git switch another-branch"}},
        ]}}, answer))
    hooks.subagent_stop_main()
    after, = drain(host)
    assert after["verification"] == initial["verification"]
    with get_connection(get_db_path(cfg, pid)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM raw_evidence WHERE session_id='worker'").fetchone()[0] == 1
