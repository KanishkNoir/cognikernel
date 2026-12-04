"""Worker crash → replay must not corrupt state (audit P1 / #58, integration level).

The unit test (tests/unit/delta/test_merge.py) proves execute_merge's guard in
isolation. This drives the REAL worker: the same evidence is processed a second
time through claim -> slice -> extract -> merge. Without the merge receipt a
re-merge would inflate mention_count (the re-run lands under a different
session, a cross-session restatement) and re-apply decay; the guard must make it
a no-op while the job still completes.

A fresh queued job for the same evidence is the faithful trigger: enqueue is
INSERT-OR-IGNORE keyed on (project, session, evidence), so a new session id
yields a genuinely re-processable job pointing at already-merged evidence — which
is exactly what the recovery paths (recover_orphaned_jobs / dead-letter replay)
hand the worker after a crash in the merge->cursor window.
"""
from __future__ import annotations

import json
import sqlite3

import pytest

from cognikernel.config import EXPECTED_SCHEMA_VERSION
from cognikernel.storage.connection import get_connection, get_readonly_connection
from cognikernel.storage.jobs import enqueue_extraction, fail_job, get_job
from cognikernel.storage.migrations import NewerSchemaError


def _user_line(text: str) -> str:
    return json.dumps({"type": "user", "message": {"content": text}}) + "\n"


@pytest.mark.parametrize("operation", ["capture", "worker", "doctor", "doctor-strict"])
def test_newer_store_is_untouched_by_older_runtime(project, operation, capsys) -> None:
    from argparse import Namespace

    from cognikernel.integration.cli import _cmd_doctor
    from cognikernel.integration.session import process_jobs, session_capture

    session_capture(project.path, "queued", _user_line("Use Postgres for records."), config=project.cfg)
    newer = EXPECTED_SCHEMA_VERSION + 1
    with get_connection(project.db) as conn:
        with conn:
            conn.execute("UPDATE meta SET value=? WHERE key='schema_version'", (str(newer),))
        conn.execute("PRAGMA journal_mode=DELETE")
    before = project.db.read_bytes()

    if operation.startswith("doctor"):
        strict = operation == "doctor-strict"
        args = Namespace(project_path=project.path, strict=strict)
        if strict:
            with pytest.raises(SystemExit) as exc:
                _cmd_doctor(args)
            assert exc.value.code == 1
        else:
            _cmd_doctor(args)
        output = capsys.readouterr()
        diagnostic = output.err if strict else output.out
        assert f"schema v{newer}" in diagnostic
        assert f"v{EXPECTED_SCHEMA_VERSION}" in diagnostic
        assert "DEGRADED" in diagnostic
    else:
        with pytest.raises(RuntimeError, match="newer than this runtime supports"):
            if operation == "capture":
                session_capture(project.path, "new", _user_line("Use Parquet for exports."), config=project.cfg)
            else:
                process_jobs(project.path, config=project.cfg)

    assert project.db.read_bytes() == before
    assert not project.db.with_name(project.db.name + "-wal").exists()
    with get_readonly_connection(project.db) as conn:
        assert [tuple(row) for row in conn.execute(
            "SELECT session_id, state FROM extraction_jobs",
        )] == [("queued", "queued")]


def test_worker_rechecks_schema_before_writing_after_extraction(project, monkeypatch) -> None:
    from cognikernel.integration import session

    capture = session.session_capture(
        project.path, "queued", _user_line("We decided to use Postgres for records."), config=project.cfg,
    )
    real_extract = session._extract_evidence

    def extract_and_advance_schema(conn, *args, **kwargs):
        extracted = real_extract(conn, *args, **kwargs)
        assert not conn.in_transaction
        with get_connection(project.db) as writer, writer:
            writer.execute(
                "UPDATE meta SET value=? WHERE key='schema_version'",
                (str(EXPECTED_SCHEMA_VERSION + 1),),
            )
        return extracted

    monkeypatch.setattr(session, "_extract_evidence", extract_and_advance_schema)
    with pytest.raises(NewerSchemaError, match="newer than this runtime supports"):
        session.process_jobs(project.path, config=project.cfg)
    with get_readonly_connection(project.db) as conn:
        assert get_job(conn, capture["job_id"]).state == "claimed"
        assert conn.execute("SELECT COUNT(*) FROM extraction_job_acks").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM evidence_merge_receipts").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0


@pytest.mark.parametrize("inline", [False, True])
def test_capture_rolls_back_when_queue_registration_fails(project, inline) -> None:
    from cognikernel.integration.session import process_jobs, session_capture, session_end
    from cognikernel.storage.evidence import load_evidence

    def capture():
        decision = "We decided to use SQLite for the invoice archive."
        if inline:
            return session_end(project.path, "s", decision, config=project.cfg, git_diff="test diff")
        return session_capture(
            project.path, "s", _user_line(decision), config=project.cfg, git_diff="test diff"
        )

    # The inline path also records an OBSERVED acknowledgement before extracting.
    table = "extraction_job_acks" if inline else "extraction_jobs"
    with get_connection(project.db) as conn:
        conn.execute(
            f"CREATE TRIGGER fail_capture BEFORE INSERT ON {table} "
            "BEGIN SELECT RAISE(ABORT, 'injected capture failure'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="injected capture failure"):
        capture()
    with get_connection(project.db) as conn:
        for table in ("raw_evidence", "extraction_jobs", "extraction_job_acks"):
            assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
        conn.execute("DROP TRIGGER fail_capture")

    result = capture()
    if not inline:
        assert process_jobs(project.path, config=project.cfg)["processed"] == 1
    with get_connection(project.db) as conn:
        assert get_job(conn, result["job_id"]).state == "completed"
        transcript = load_evidence(conn, result["evidence_id"])
        diff = load_evidence(conn, transcript.metadata["git_diff_evidence_id"])
        assert diff.content == b"test diff"


def test_manual_replay_runs_the_failed_delta_with_its_capture_context(project, monkeypatch, capsys) -> None:
    import sys

    from cognikernel.integration.cli import main
    from cognikernel.integration.session import process_jobs, session_capture
    from cognikernel.storage.cursors import get_cursor

    prefix = "".join(_user_line(f"Status update {i}") for i in range(26))
    failed_raw = prefix + _user_line("We decided to use SQLite for the invoice archive.")
    latest_raw = prefix + _user_line("Status update 26") + _user_line("Status update 27")
    head = "a" * 40
    diff = "diff --git a/archive.py b/archive.py\n"
    session_capture(project.path, "s", prefix, config=project.cfg)
    assert process_jobs(project.path, config=project.cfg)["processed"] == 1
    failed = session_capture(project.path, "s", failed_raw, config=project.cfg, git_diff=diff, head_sha=head)
    assert failed["delta_mode"]
    with get_connection(project.db) as conn:
        fail_job(conn, failed["job_id"], "POISON_INPUT", "simulated failure")
    latest = session_capture(project.path, "s", latest_raw, config=project.cfg)
    assert process_jobs(project.path, config=project.cfg)["processed"] == 1

    from cognikernel.extraction import pipeline

    original_extract = pipeline.extract_session

    def check_replay_input(transcript, meta, git_diff=None, **kwargs):
        assert "Status update 5\n" not in transcript
        assert "Status update 6\n" in transcript
        assert "Status update 27" not in transcript
        assert git_diff == diff
        events = original_extract(transcript, meta, git_diff=git_diff, **kwargs)
        assert events
        return events

    monkeypatch.setattr(pipeline, "extract_session", check_replay_input)
    monkeypatch.setattr(sys, "argv", ["cognikernel", "failures", project.path, "--replay", str(failed["job_id"])])
    main()
    output = capsys.readouterr().out
    _, replayed, result_json = output.partition(f'Replayed job {failed["job_id"]} — re-ran extraction.\n')
    assert replayed
    result = json.loads(result_json)
    assert result["job_id"] == failed["job_id"]
    assert result["evidence_id"] == failed["evidence_id"]
    with get_connection(project.db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM extraction_jobs").fetchone()[0] == 3
        assert get_job(conn, failed["job_id"]).state == "completed"
        assert get_cursor(conn, project.pid, "s").last_evidence_id == latest["evidence_id"]
        anchors = conn.execute("SELECT DISTINCT captured_at_sha, evidence_id FROM events").fetchall()
        assert [tuple(row) for row in anchors] == [(head, failed["evidence_id"])]


def test_interleaved_worker_sessions_each_apply_decay_once(project) -> None:
    from cognikernel.delta.decay import DECAY_FACTOR
    from cognikernel.integration.session import process_jobs, session_capture
    from cognikernel.model import Event
    from cognikernel.storage.events import insert_event

    weights = {
        "DECISION": 0.06,
        "CONSTRAINT_HARD": 0.04,
        "APPROACH_ABANDONED_DO_NOT_RETRY": 0.04,
    }
    with get_connection(project.db) as conn:
        for event_type, weight in weights.items():
            insert_event(conn, Event(
                project.pid, "older", event_type, {"description": "Preserve the invoice archive"},
                event_type, weight=weight,
            ))

    updates = [
        ("A", "We decided to use SQLite for the invoice archive."),
        ("B", "We decided to deploy the frontend to a staging server."),
        ("A", "We decided to use SQLite for the invoice archive.\n"
              "We decided to write billing summaries as JSON."),
    ]
    for session, text in updates:
        capture = session_capture(
            project.path, session, text, config=project.cfg, evidence_source_type="transcript",
        )
        assert capture["job_id"] is not None
        assert process_jobs(project.path, config=project.cfg)["processed"] == 1

    with get_connection(project.db) as conn:
        rows = conn.execute(
            "SELECT event_type, weight, archived, archived_at FROM events WHERE session_id='older'"
        ).fetchall()
        assert len(rows) == len(weights)
        for row in rows:
            assert row["weight"] == pytest.approx(weights[row["event_type"]] * DECAY_FACTOR**2)
            assert (row["archived"], row["archived_at"]) == (0, None)


def test_worker_retry_after_a_rejected_merge_keeps_one_verdict(project, monkeypatch) -> None:
    from cognikernel.integration.session import process_jobs, session_capture, session_end
    from cognikernel.model import Event
    from cognikernel.storage import jobs
    from cognikernel.storage.quality_telemetry import get_rule_counts

    session_end(project.path, "before", "We decided to use SQLite.", config=project.cfg)
    job_id = session_capture(project.path, "rejected", _user_line("fixture"), config=project.cfg)["job_id"]
    original_ack = jobs.ack_stage

    def interrupt_after_merge(conn, job_id, stage, **kwargs):
        if stage == "MERGED":
            raise RuntimeError("interrupted after merge")
        original_ack(conn, job_id, stage, **kwargs)

    def rejected_candidate(transcript, meta, **kwargs):
        return [Event(
            meta.project_id, meta.session_id, "CONSTRAINT_HARD",
            {"description": "Pick up the last task as if the break never happened."}, "rejected",
        )]

    with monkeypatch.context() as patch:
        patch.setattr("cognikernel.extraction.pipeline.extract_session", rejected_candidate)
        patch.setattr(jobs, "ack_stage", interrupt_after_merge)
        assert process_jobs(project.path, config=project.cfg, max_jobs=1)["failed"] == 1

    with get_connection(project.db) as conn:
        assert get_job(conn, job_id).state == "retryable_failure"
        assert get_rule_counts(conn, project.pid) == [{"rule_id": "D4", "total": 1}]

    session_end(project.path, "between", "We decided to use Redis for caching.", config=project.cfg)
    before_retry = _event_stats(project.db)
    monkeypatch.setattr("cognikernel.extraction.pipeline.extract_session", rejected_candidate)
    assert process_jobs(project.path, config=project.cfg)["processed"] == 1

    assert _event_stats(project.db) == before_retry
    with get_connection(project.db) as conn:
        assert get_job(conn, job_id).state == "completed"
        assert get_rule_counts(conn, project.pid) == [{"rule_id": "D4", "total": 1}]


def test_equal_delta_bytes_keep_each_sessions_own_evidence_chain(project) -> None:
    from cognikernel.integration.session import process_jobs, session_capture
    from cognikernel.storage.cursors import get_cursor
    from cognikernel.storage.evidence import load_evidence, load_full_transcript

    roots = {
        "a": _user_line("We decided to use PostgreSQL for the accounting ledger."),
        "b": _user_line("We decided to use Redis for the recommendation cache."),
    }
    delta = _user_line("We decided to export a summary at the end of each day.")
    for session_id, root in roots.items():
        session_capture(project.path, session_id, root, config=project.cfg)
    assert process_jobs(project.path, config=project.cfg)["processed"] == 2

    captures = {}
    for session_id, root in roots.items():
        captures[session_id] = session_capture(
            project.path, session_id, root + delta, config=project.cfg
        )
        assert captures[session_id]["delta_mode"]
        # Retrying before the cursor has advanced reuses the same job.
        assert session_capture(
            project.path, session_id, root + delta, config=project.cfg
        ) == captures[session_id]
    assert process_jobs(project.path, config=project.cfg)["processed"] == 2

    with get_connection(project.db) as conn:
        for session_id, root in roots.items():
            capture = captures[session_id]
            cursor = get_cursor(conn, project.pid, session_id)
            assert cursor.last_evidence_id == capture["evidence_id"]
            assert load_evidence(conn, cursor.last_evidence_id).session_id == session_id
            assert load_full_transcript(conn, cursor.last_evidence_id) == (root + delta).encode()
            assert get_job(conn, capture["job_id"]).state == "completed"
        assert captures["a"]["evidence_id"] != captures["b"]["evidence_id"]


def test_capture_recovers_from_a_legacy_cursor_pointing_to_another_session(project) -> None:
    from cognikernel.integration.session import process_jobs, session_capture
    from cognikernel.storage.cursors import compute_anchor, get_cursor, save_cursor
    from cognikernel.storage.evidence import load_full_transcript

    other = _user_line("We decided to use PostgreSQL for the accounting ledger.")
    raw = _user_line("We decided to use Redis for the recommendation cache.")
    capture = session_capture(project.path, "other", other, config=project.cfg)
    assert process_jobs(project.path, config=project.cfg)["processed"] == 1
    with get_connection(project.db) as conn:
        save_cursor(
            conn, project.pid, "current", 1, compute_anchor(raw.splitlines(), 1),
            last_evidence_id=capture["evidence_id"],
        )
        conn.commit()

    recovered = session_capture(project.path, "current", raw, config=project.cfg)
    assert recovered["evidence_id"] is not None
    assert recovered["delta_mode"] is False
    assert process_jobs(project.path, config=project.cfg)["processed"] == 1
    with get_connection(project.db) as conn:
        cursor = get_cursor(conn, project.pid, "current")
        assert cursor.last_evidence_id == recovered["evidence_id"]
        assert load_full_transcript(conn, cursor.last_evidence_id) == raw.encode()


def test_reversed_decision_replaces_earlier_direction_in_recall(project) -> None:
    from cognikernel.integration.query import recall_memory
    from cognikernel.integration.session import process_jobs, session_capture

    first = "We decided to migrate the billing queue from Redis to Postgres."
    second = "We decided to migrate the billing queue from Postgres to Redis."
    for session_id, description in (("old", first), ("new", second)):
        session_capture(project.path, session_id, _user_line(description), config=project.cfg)
        assert process_jobs(project.path, config=project.cfg)["processed"] == 1

    with get_connection(project.db) as conn:
        old, new = conn.execute(
            "SELECT id, superseded_by, mention_count FROM events ORDER BY id"
        ).fetchall()
        assert old["superseded_by"] == new["id"]
        assert old["mention_count"] == new["mention_count"] == 1
    recalled = recall_memory(project.path, "billing queue", config=project.cfg)
    assert second in recalled
    assert first not in recalled


def _event_stats(db) -> tuple[int, int, float]:
    with get_connection(db) as conn:
        row = conn.execute(
            "SELECT COUNT(*) c, COALESCE(SUM(mention_count),0) m, "
            "COALESCE(SUM(weight),0.0) w FROM events"
        ).fetchone()
    return row["c"], row["m"], round(row["w"], 6)


class TestCrashReplayNoDrift:
    def test_replayed_evidence_does_not_drift(self, project, jsonl) -> None:
        from cognikernel.integration.session import process_jobs, session_capture

        raw = jsonl(8)
        job_id = session_capture(project.path, "sess-orig", raw)["job_id"]
        assert job_id is not None
        assert process_jobs(project.path)["processed"] >= 1

        baseline = _event_stats(project.db)
        assert baseline[0] > 0, "first pass should have created events"

        # Re-queue the SAME evidence as a fresh job (new session) — the state a
        # recovered worker replays after a crash in the merge->cursor window.
        with get_connection(project.db) as conn:
            evidence_id = get_job(conn, job_id).evidence_id
            replay_job = enqueue_extraction(
                conn, project.pid, "sess-replay", evidence_id, "extract.transcript"
            )
        assert replay_job != job_id, "expected a genuinely new queued job"

        replay_summary = process_jobs(project.path)

        # The merge re-ran but the provenance guard made it a no-op: no extra
        # events, no inflated mention_count, no second decay tick.
        assert _event_stats(project.db) == baseline, "crash-replay drifted"
        # And the worker still made forward progress (job completes, no failures).
        assert replay_summary["processed"] >= 1
        assert replay_summary["failed"] == 0
        with get_connection(project.db) as conn:
            assert get_job(conn, replay_job).state == "completed"

    def test_timeout_dead_letter_replay_does_not_drift(self, project, jsonl) -> None:
        """The auto-replay route: a TIMEOUT dead-letter (process-killed) replayed by
        process_jobs must also not double-apply its merge."""
        from cognikernel.integration.session import process_jobs, session_capture

        job_id = session_capture(project.path, "sess-orig", jsonl(6))["job_id"]
        assert process_jobs(project.path)["processed"] >= 1
        baseline = _event_stats(project.db)

        with get_connection(project.db) as conn:
            evidence_id = get_job(conn, job_id).evidence_id
            dl_job = enqueue_extraction(
                conn, project.pid, "sess-dl", evidence_id, "extract.transcript"
            )
        with get_connection(project.db) as conn:
            for _ in range(3):  # max_attempts -> dead_lettered
                fail_job(conn, dl_job, "TIMEOUT", "simulated kill")
            assert get_job(conn, dl_job).state == "dead_lettered"

        summary = process_jobs(project.path)
        assert summary["replayed"] >= 1
        assert _event_stats(project.db) == baseline
        with get_connection(project.db) as conn:
            assert get_job(conn, dl_job).state == "completed"


class TestCrashReplayPreservesHeadSha:
    """T-103 (#13): captured_at_sha must survive a crash+replay cycle exactly
    like every other event field the provenance guard already protects — a
    replay that silently dropped or altered it would make future drift
    detection trust a commit anchor that was never actually re-verified.
    """

    def test_replayed_evidence_keeps_the_original_sha(self, project, jsonl) -> None:
        from cognikernel.integration.session import process_jobs, session_capture

        sha = "d" * 40
        raw = jsonl(6)
        job_id = session_capture(project.path, "sess-orig", raw, head_sha=sha)["job_id"]
        assert job_id is not None
        assert process_jobs(project.path)["processed"] >= 1

        with get_connection(project.db) as conn:
            shas_before = [
                r["captured_at_sha"]
                for r in conn.execute("SELECT captured_at_sha FROM events").fetchall()
            ]
        assert shas_before, "first pass should have created events"
        assert all(s == sha for s in shas_before)

        # Re-queue the SAME evidence as a fresh job — the crash-recovery path.
        # Its raw_evidence row (and therefore its metadata.head_sha) is
        # untouched; only a NEW job is queued against it.
        with get_connection(project.db) as conn:
            evidence_id = get_job(conn, job_id).evidence_id
            replay_job = enqueue_extraction(
                conn, project.pid, "sess-replay", evidence_id, "extract.transcript"
            )
        replay_summary = process_jobs(project.path)
        assert replay_summary["failed"] == 0

        with get_connection(project.db) as conn:
            shas_after = [
                r["captured_at_sha"]
                for r in conn.execute("SELECT captured_at_sha FROM events").fetchall()
            ]
        # The provenance guard makes the replay a no-op (proven by
        # TestCrashReplayNoDrift above) — same events, same shas, not lost,
        # not overwritten by a NULL, not duplicated onto a second row.
        assert shas_after == shas_before
