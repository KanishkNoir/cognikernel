"""The cached projection can be current while transcript processing is incomplete."""
from __future__ import annotations

import json
from argparse import Namespace

import pytest

from cognikernel.config import Config
from cognikernel.integration.cli import _cmd_show, _cmd_why
from cognikernel.integration.handoff import HANDOFF_INCOMPLETE, read_handoff
from cognikernel.integration.session import init_project, process_jobs, render_state, session_capture, session_end
from cognikernel.storage.connection import get_connection, get_db_path
from cognikernel.storage.evidence import store_evidence
from cognikernel.storage.jobs import ack_stage, enqueue_extraction, fail_job
from cognikernel.storage.projections import needs_rebuild, rebuild_projection


def test_handoff_checks_each_capture_and_keeps_project_coverage_separate(conn):
    cfg = Config()
    empty = read_handoff(conn, "empty", cfg, check_projection=False)
    assert empty.status == "missing_coverage" and not empty.counts
    assert empty.excluded_sources == ("codex_rollout", "subagent_transcripts")

    def add(actor, project="p"):
        return store_evidence(conn, project, actor, "transcript", "synthetic text")

    # Lower evidence IDs can still have gaps after newer captures complete.
    add("untracked")
    for state in ("queued", "claimed", "running", "partial", "retryable_failure", "skipped_policy", "dead_lettered"):
        eid = add(state)
        job = enqueue_extraction(conn, "p", state, eid, "extract.transcript")
        conn.execute("UPDATE extraction_jobs SET state=? WHERE id=?", (state, job))
        conn.commit()

    eid = add("merged")
    job = enqueue_extraction(conn, "p", "merged", eid, "extract.transcript")
    conn.execute("INSERT INTO evidence_merge_receipts(evidence_id) VALUES (?)", (eid,))
    conn.commit()
    ack_stage(conn, job, "MERGED")

    eid = add("completed")
    job = enqueue_extraction(conn, "p", "completed", eid, "extract.transcript")
    conn.execute("INSERT INTO evidence_merge_receipts(evidence_id) VALUES (?)", (eid,))
    conn.commit()
    ack_stage(conn, job, "COMPLETED")
    add("unrelated", project="q")
    store_evidence(conn, "p", "git-change", "git_diff", "ignored")

    rebuild_projection(conn, "p")
    status = read_handoff(conn, "p", cfg)
    assert status.projection == "current"
    assert status.status == "failed"
    assert status.counts == {
        "missing_coverage": 1, "pending": 5, "excluded": 1, "failed": 1,
        "committed_unacknowledged": 1, "ready": 1,
    }
    assert "synthetic text" not in status.notice()
    assert read_handoff(conn, "q", cfg).counts == {"missing_coverage": 1}


@pytest.mark.parametrize(("first", "correction"), [("SQLite", "Postgres"), ("Postgres", "SQLite")])
def test_render_and_audit_warn_until_queued_correction_is_ready(tmp_path, capsys, first, correction):
    project = tmp_path / "project"
    project.mkdir()
    cfg = Config.load(project_path=project)
    pid = init_project(project, cfg)
    db = get_db_path(cfg, pid)
    session_end(project, "initial", f"We decided to use {first} for the primary datastore.", cfg)
    assert HANDOFF_INCOMPLETE not in render_state(project, cfg)
    queued = session_capture(
        project, "correction", f"We decided to use {correction} for the primary datastore instead of {first}.",
        cfg, evidence_source_type="transcript",
    )
    with get_connection(db) as conn:
        assert not needs_rebuild(conn, pid)

    prior = render_state(project, cfg)
    assert prior.startswith(HANDOFF_INCOMPLETE)
    assert first in prior and correction not in prior
    args = Namespace(project_path=str(project), subject="primary datastore", limit=3, as_json=True)
    _cmd_show(args)
    assert json.loads(capsys.readouterr().out)["handoff"]["projection"] == "current"
    _cmd_why(args)
    assert json.loads(capsys.readouterr().out)["handoff"]["status"] == "pending"

    with get_connection(db) as conn:
        fail_job(conn, queued["job_id"], "TRANSIENT", "synthetic-private failure")
    assert "await processing" in render_state(project, cfg)
    assert process_jobs(project, config=cfg)["processed"] == 1
    _cmd_why(args)
    assert json.loads(capsys.readouterr().out)["handoff"]["status"] == "ready"
    current = render_state(project, cfg)
    assert HANDOFF_INCOMPLETE not in current and correction in current
    assert "synthetic-private failure" not in current


def test_empty_merge_receipt_requires_final_ack_in_same_read_snapshot(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    cfg = Config.load(project_path=project)
    pid = init_project(project, cfg)
    db = get_db_path(cfg, pid)
    queued = session_capture(project, "empty", "OK.\n", cfg, evidence_source_type="transcript")
    with get_connection(db) as writer, get_connection(db) as reader:
        rebuild_projection(writer, pid)
        writer.execute("INSERT INTO evidence_merge_receipts(evidence_id) VALUES (?)", (queued["evidence_id"],))
        writer.commit()
        reader.execute("BEGIN")
        assert read_handoff(reader, pid, cfg).status == "committed_unacknowledged"
        ack_stage(writer, queued["job_id"], "COMPLETED")
        assert read_handoff(reader, pid, cfg).status == "committed_unacknowledged"
        reader.commit()
        assert read_handoff(reader, pid, cfg).status == "ready"
        assert writer.execute("SELECT count(*) FROM events").fetchone()[0] == 0


def test_dead_lettered_capture_remains_failed_even_with_merge_receipt(conn):
    cfg = Config()
    for actor in ("failed", "awaiting-ack"):
        eid = store_evidence(conn, "p", actor, "transcript", "synthetic text")
        job = enqueue_extraction(conn, "p", actor, eid, "extract.transcript")
        conn.execute("INSERT INTO evidence_merge_receipts(evidence_id) VALUES (?)", (eid,))
        conn.commit()
        ack_stage(conn, job, "MERGED")
        if actor == "failed":
            conn.execute("UPDATE extraction_jobs SET state='dead_lettered' WHERE id=?", (job,))
            conn.commit()

    status = read_handoff(conn, "p", cfg, check_projection=False)
    assert status.status == "failed"
    assert status.counts == {"failed": 1, "committed_unacknowledged": 1}
    assert "1 capture(s) failed" in status.notice()
    assert "1 capture(s) merged and await final acknowledgement" in status.notice()
