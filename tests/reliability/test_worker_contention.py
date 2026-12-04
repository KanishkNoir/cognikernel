"""Concurrent workers must not double-process or corrupt state (audit, integration).

The single-flight lock (one worker per project) is the defense against a worker
storm piling onto the same SQLite file. This drives it under real concurrency:
two workers racing on a project with queued jobs must process every job exactly
once, with no exceptions and no duplicate events.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

from cognikernel.storage.connection import get_connection


def test_empty_claim_retries_when_work_remains(project, jsonl, monkeypatch):
    from cognikernel.integration.session import process_jobs, session_capture
    from cognikernel.storage import jobs

    capture = session_capture(project.path, "queued", jsonl(1), config=project.cfg)
    claim = jobs.claim_next_job
    first_attempt = True

    def lose_first_claim(*args, **kwargs):
        nonlocal first_attempt
        if first_attempt:
            first_attempt = False
            return None
        return claim(*args, **kwargs)

    monkeypatch.setattr(jobs, "claim_next_job", lose_first_claim)
    summary = process_jobs(project.path, config=project.cfg)
    assert summary["processed"] == 1 and summary["failed"] == 0
    with get_connection(project.db) as conn:
        assert jobs.get_job(conn, capture["job_id"]).state == "completed"


def test_aged_live_lock_blocks_other_workers(project):
    from cognikernel.integration.session import _acquire_worker_lock, process_jobs

    owner = _acquire_worker_lock(project.pid, project.cfg.cognikernel_dir)
    assert owner is not None
    try:
        old = time.time() - 3600
        os.utime(project.cfg.cognikernel_dir / "locks" / f"worker-{project.pid}.lock", (old, old))
        assert process_jobs(project.path, config=project.cfg)["skipped"] is True
    finally:
        owner.close()

    replacement = _acquire_worker_lock(project.pid, project.cfg.cognikernel_dir)
    assert replacement is not None
    try:
        owner.close()
        assert _acquire_worker_lock(project.pid, project.cfg.cognikernel_dir) is None
    finally:
        replacement.close()


def test_killed_worker_releases_lock_and_replays_unfinished_job(project, jsonl, tmp_path):
    from cognikernel.integration.session import process_jobs, session_capture
    from cognikernel.storage.cursors import get_cursor
    from cognikernel.storage.jobs import get_job

    capture = session_capture(project.path, "killed", jsonl(5), config=project.cfg)
    marker = tmp_path / "merge-committed"
    code = """
import sys
from pathlib import Path
from threading import Event
from cognikernel.integration.session import process_jobs
from cognikernel.storage import jobs

ack_stage = jobs.ack_stage
def pause_after_merge(conn, job_id, stage, **kwargs):
    ack_stage(conn, job_id, stage, **kwargs)
    if stage == "MERGED":
        Path(sys.argv[2]).touch()
        Event().wait()
jobs.ack_stage = pause_after_merge
process_jobs(sys.argv[1])
"""
    child = subprocess.Popen([sys.executable, "-c", code, project.path, str(marker)])
    try:
        deadline = time.monotonic() + 30
        while not marker.exists() and child.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert marker.exists(), "worker did not reach the committed merge"
        with get_connection(project.db) as conn, conn:
            conn.execute(
                "UPDATE extraction_jobs SET claimed_at=1, updated_at=1 WHERE id=?",
                (capture["job_id"],),
            )
        session_capture(project.path, "killed", jsonl(5), config=project.cfg)
        assert process_jobs(project.path, config=project.cfg)["skipped"] is True
        with get_connection(project.db) as conn:
            job = get_job(conn, capture["job_id"])
            assert (job.state, job.stage) == ("running", "MERGED")
            assert get_cursor(conn, project.pid, "killed") is None
            before = conn.execute("SELECT id, weight, mention_count FROM events ORDER BY id").fetchall()
            assert before
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=15)

    contenders = [None, None]

    def drain(index):
        contenders[index] = process_jobs(project.path, config=project.cfg)

    workers = [threading.Thread(target=drain, args=(i,)) for i in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=30)
    assert all(result is not None for result in contenders)
    assert sum(result["processed"] for result in contenders) == 1
    with get_connection(project.db) as conn:
        assert get_job(conn, capture["job_id"]).state == "completed"
        assert get_cursor(conn, project.pid, "killed").last_evidence_id == capture["evidence_id"]
        assert conn.execute("SELECT id, weight, mention_count FROM events ORDER BY id").fetchall() == before


def test_aged_inline_job_keeps_its_owner_during_worker_drain(project, jsonl, monkeypatch):
    from cognikernel.integration import session
    from cognikernel.storage.jobs import get_job

    process = session._process_extraction_job

    def drain_while_inline_is_running(db_path, project_path, config, job, *, completed_ref):
        if completed_ref == "session_end":
            with get_connection(db_path) as conn, conn:
                conn.execute("UPDATE extraction_jobs SET updated_at=1 WHERE id=?", (job.id,))
            session.session_capture(project_path, "queued", jsonl(5), config=config)
            assert session.process_jobs(project_path, config=config)["processed"] == 1
            with get_connection(db_path) as conn:
                running = get_job(conn, job.id)
                assert running.state == "running"
                assert running.claimed_by == f"inline-{os.getpid()}"
        return process(db_path, project_path, config, job, completed_ref=completed_ref)

    monkeypatch.setattr(session, "_process_extraction_job", drain_while_inline_is_running)
    result = session.session_end(
        project.path, "inline", "We decided to use SQLite for the invoice archive.", config=project.cfg,
    )
    with get_connection(project.db) as conn:
        assert get_job(conn, result["job_id"]).state == "completed"


class TestWorkerContention:
    def test_two_racing_workers_process_each_job_once(self, project, jsonl) -> None:
        from cognikernel.integration.session import process_jobs, session_capture

        # Three distinct sessions => three independent queued jobs.
        for i in range(3):
            session_capture(project.path, f"sess-{i}", jsonl(5))

        results: list = []
        errors: list = []

        def _run() -> None:
            try:
                results.append(process_jobs(project.path))
            except Exception as exc:  # a worker must never crash the process
                errors.append(exc)

        threads = [threading.Thread(target=_run) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)

        assert not errors, f"worker(s) raised: {errors}"
        assert all(not t.is_alive() for t in threads), "a worker hung"

        # Exactly-once across both workers: every job is processed exactly once,
        # never twice. (We deliberately do NOT assert the second worker observed a
        # held lock — on a fast runner worker A can drain all three and release
        # before B even attempts, so B legitimately finds an empty queue. The real
        # invariant is the outcome below, not the interleaving.)
        total_processed = sum(r.get("processed", 0) for r in results)
        assert total_processed == 3, f"expected 3 jobs processed once, got {total_processed}"

        # The queue is fully drained and no duplicate events were minted.
        with get_connection(project.db) as conn:
            remaining = conn.execute(
                "SELECT COUNT(*) FROM extraction_jobs WHERE state IN ('queued','claimed','running')"
            ).fetchone()[0]
            dup = conn.execute(
                "SELECT COUNT(*) FROM ("
                "  SELECT content_hash FROM events GROUP BY project_id, content_hash "
                "  HAVING COUNT(*) > 1)"
            ).fetchone()[0]
        assert remaining == 0, f"{remaining} jobs left unprocessed"
        assert dup == 0, "duplicate (project_id, content_hash) events were minted"
