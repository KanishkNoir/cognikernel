"""Check merge timing through SQLite contention and the normal worker."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
from threading import Event
import time

import pytest

from cognikernel.config import Config
from cognikernel.delta.merge import execute_merge
from cognikernel.integration.session import process_jobs, session_capture, session_end
from cognikernel.storage.connection import get_connection
from cognikernel.storage.evidence import store_evidence


def _records(directory):
    return [json.loads(line) for path in directory.glob("merge-timing-*.jsonl")
            for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("times_out", [False, True])
def test_merge_diagnostics_measures_real_lock_acquisition(conn, tmp_db, tmp_path, times_out):
    evidence = store_evidence(conn, "p", "s", "transcript", "fixture transcript")
    ready, acquiring, release = Event(), Event(), Event()

    def hold_writer():
        with get_connection(tmp_db) as writer, writer:
            writer.execute("BEGIN IMMEDIATE")
            ready.set()
            assert acquiring.wait(5)
            if times_out:
                assert release.wait(5)
            else:
                time.sleep(0.12)

    logs = tmp_path / "timing"
    if times_out:
        conn.execute("PRAGMA busy_timeout = 25")
    with ThreadPoolExecutor(max_workers=1) as pool:
        holder = pool.submit(hold_writer)
        try:
            assert ready.wait(5)
            conn.set_trace_callback(lambda sql: acquiring.set() if sql == "BEGIN IMMEDIATE" else None)
            if times_out:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    execute_merge(conn, "s", [], evidence_id=evidence, diagnostics_dir=logs)
            else:
                execute_merge(conn, "s", [], evidence_id=evidence, diagnostics_dir=logs)
        finally:
            release.set()
            conn.set_trace_callback(None)
        holder.result(timeout=5)

    row, = _records(logs)
    assert row["merge_ms"] >= row["lock_acquire_ms"]
    if times_out:
        assert row["outcome"] == "failed"
        assert row["lock_acquire_ms"] >= 15
        assert row["lock_hold_ms"] is None
        assert conn.execute("SELECT COUNT(*) FROM evidence_merge_receipts").fetchone()[0] == 0
    else:
        assert row["outcome"] == "committed"
        assert row["lock_acquire_ms"] >= 80
        assert row["lock_hold_ms"] >= 0


def test_merge_diagnostics_opt_in_applies_to_inline_and_worker(project, jsonl):
    session_end(project.path, "private-session-a", "Use SQLite for the invoice archive.", config=project.cfg)
    assert not _records(project.cfg.logs_dir)
    config_path = Path(project.path) / ".cognikernel" / "config.toml"
    config_path.parent.mkdir(exist_ok=True)
    config_path.write_text("merge_diagnostics = true\n", encoding="utf-8")
    cfg = Config.load(project_path=project.path)
    assert cfg.merge_diagnostics
    session_end(project.path, "private-session-b", "Preserve customer invoices for seven years.", config=cfg)
    session_capture(project.path, "private-session-c", jsonl(2), config=cfg)
    assert process_jobs(project.path, config=cfg)["processed"] == 1

    rows = _records(cfg.logs_dir)
    assert len(rows) == 2
    for row in rows:
        assert row["outcome"] == "committed"
        assert row["lock_acquire_ms"] >= 0
        assert row["lock_hold_ms"] >= 0
        assert all(value is None or isinstance(value, (int, float))
                   for key, value in row.items() if key != "outcome")


def test_merge_diagnostics_handles_existing_transaction_replay_and_write_failure(conn, tmp_path):
    evidence = store_evidence(conn, "p", "s", "transcript", "fixture")
    logs = tmp_path / "timing"
    conn.execute("BEGIN IMMEDIATE")
    execute_merge(conn, "s", [], evidence_id=evidence, diagnostics_dir=logs)
    execute_merge(conn, "s", [], evidence_id=evidence, diagnostics_dir=logs)
    inherited, replay = _records(logs)
    assert inherited["outcome"] == "committed"
    assert inherited["lock_acquire_ms"] is inherited["lock_hold_ms"] is None
    assert replay["outcome"] == "replayed"

    bad_destination = tmp_path / "not-a-directory"
    bad_destination.touch()
    another = store_evidence(conn, "p", "s", "transcript", "another fixture")
    execute_merge(conn, "s", [], evidence_id=another, diagnostics_dir=bad_destination)
    assert conn.execute("SELECT 1 FROM evidence_merge_receipts WHERE evidence_id=?", (another,)).fetchone()
