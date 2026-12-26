"""Integration layer — high-level orchestration used by the CLI and external callers."""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from cognikernel import __version__
from cognikernel.config import Config
from cognikernel.storage.connection import (
    ProjectResolution,
    get_connection,
    get_db_path,
    get_readonly_connection,
    project_paths_equivalent,
    project_scope_paths,
    resolve_project,
    resolve_project_id,
)
from cognikernel.storage.migrations import (
    NewerSchemaError,
    read_schema_version,
    require_supported_schema,
    run_migrations,
)
from cognikernel.storage.projections import Projection

if TYPE_CHECKING:
    import sqlite3

    from cognikernel.integration.handoff import HandoffStatus
    from cognikernel.storage.events import Event
    from cognikernel.storage.evidence import RawEvidence
    from cognikernel.storage.jobs import ExtractionJob

_log = logging.getLogger("cognikernel.integration")


def init_project(
    project_path: str | Path,
    config: Config | None = None,
) -> str:
    """Create and migrate the DB for a project. Idempotent. Returns project_id."""
    config = config or Config.load(project_path=project_scope_paths(project_path)[0])
    resolved = resolve_project(project_path, config)
    project_id = resolved.project_id
    db_path = get_db_path(config, project_id)
    with get_connection(db_path) as conn, conn:
        run_migrations(conn)
        conn.executemany(
            """
            INSERT INTO meta (key, value) VALUES (?, ?)
            ON CONFLICT (key) DO UPDATE SET value=excluded.value
            WHERE meta.value != excluded.value
            """,
            [
                ("project_path", resolved.project_path),
                ("project_registration", "identity" if config.project_identity else "path"),
            ],
        )
    _log.info("init_project.done", extra={"project_id": project_id, "db": str(db_path)})
    return project_id


def session_end(
    project_path: str | Path,
    session_id: str,
    transcript: str,
    config: Config | None = None,
    git_diff: str | None = None,
    evidence_content: str | bytes | None = None,
    evidence_source_type: str = "transcript",
    evidence_source_path: str = "",
    head_sha: str | None = None,
    *,
    swarm_parent: str | None = None,
    swarm_cwd: str | None = None,
) -> dict[str, Any]:
    """Extract events from *transcript* and merge them into the project DB.

    Returns a stats dict with keys: extracted, inserted, updated,
    superseded, cascaded, archived.
    """
    from cognikernel.delta.supersede_xenc import set_diagnostics_dir

    config = config or Config.load(project_path=project_path)
    set_diagnostics_dir(config.cognikernel_dir)
    project_id = resolve_project_id(project_path, config)
    db_path = get_db_path(config, project_id)
    content = transcript if evidence_content is None else evidence_content
    # The plain-text API also accepts opaque evidence alongside its prose.
    extraction_transcript = None
    if (
        isinstance(content, bytes)
        and evidence_source_type not in {"jsonl_transcript", "codex_rollout"}
        and content.decode("utf-8", errors="replace") != transcript
    ):
        extraction_transcript = transcript
    capture, job = _capture_extraction(
        db_path, project_id, session_id, content, evidence_source_type,
        evidence_source_path, git_diff, head_sha,
        swarm_parent=swarm_parent, swarm_cwd=swarm_cwd or project_path,
        config=config, project_path=project_path, inline=True, extraction_transcript=extraction_transcript,
    )
    if job is None:
        return {
            "extracted": 0, "inserted": 0, "updated": 0,
            "superseded": 0, "cascaded": 0, "archived": 0,
            **capture,
        }

    stats = _process_extraction_job(db_path, project_path, config, job, completed_ref="session_end")
    _log.info("session_end.done", extra={"session_id": session_id, **stats})
    return stats


def json_like_stats(stats: dict[str, Any]) -> str:
    import json

    return json.dumps(stats, sort_keys=True, separators=(",", ":"))


def session_capture(
    project_path: str | Path,
    session_id: str,
    raw_jsonl: str,
    config: Config | None = None,
    git_diff: str | None = None,
    evidence_source_type: str = "jsonl_transcript",
    evidence_source_path: str = "",
    head_sha: str | None = None,
    *,
    resolved_project: ProjectResolution | None = None,
    swarm_parent: str | None = None,
    swarm_cwd: str | None = None,
) -> dict[str, Any]:
    """Store the capture and enqueue its extraction without running the worker."""
    config = config or Config.load(project_path=project_path)
    resolved_project = resolved_project or resolve_project(project_path, config)
    project_id = resolved_project.project_id
    db_path = get_db_path(config, project_id)
    stats, _ = _capture_extraction(
        db_path, project_id, session_id, raw_jsonl, evidence_source_type,
        evidence_source_path, git_diff, head_sha,
        swarm_parent=swarm_parent, swarm_cwd=swarm_cwd or project_path,
        config=config, project_path=project_path,
    )
    if not stats.get("rejected"):
        _log.info("session_capture.done", extra={"session_id": session_id, **stats})
    return stats


def _capture_extraction(
    db_path: Path,
    project_id: str,
    session_id: str,
    content: str | bytes,
    source_type: str,
    source_path: str,
    git_diff: str | None,
    head_sha: str | None,
    *,
    config: Config,
    project_path: str | Path,
    swarm_parent: str | None = None,
    swarm_cwd: str | Path | None = None,
    inline: bool = False,
    extraction_transcript: str | None = None,
) -> tuple[dict[str, Any], ExtractionJob | None]:
    from cognikernel.storage.cursors import get_cursor, slice_storage_delta
    from cognikernel.integration.capture_scope import (
        MAX_TRANSCRIPT_BYTES, codex_cwd_matches_project, project_allowed, reject_capture, valid_actor_id,
    )
    from cognikernel.storage.evidence import matches_capture_owner, store_evidence
    from cognikernel.storage.jobs import ack_stage, enqueue_extraction, get_job, recover_orphaned_jobs

    def rejected(reason: str):
        reject_capture("session", reason)
        return {"job_id": None, "evidence_id": None, "delta_mode": False, "rejected": reason}, None

    metadata: dict[str, Any] = {}
    if swarm_parent is not None:
        if not config.capture_subagents or (source_type == "codex_rollout" and not config.codex_sync_enabled):
            return rejected("source_disabled")
        if (source_type not in {"jsonl_transcript", "codex_rollout"}
                or not valid_actor_id(session_id) or not valid_actor_id(swarm_parent)
                or session_id == swarm_parent or not swarm_cwd
                or (head_sha is not None and not valid_actor_id(head_sha))):
            return rejected("invalid_worker_scope")
        if len(content if isinstance(content, bytes) else content.encode("utf-8")) > MAX_TRANSCRIPT_BYTES:
            return rejected("transcript_too_large")
        try:
            if not project_paths_equivalent(swarm_cwd, project_path):
                if source_type == "codex_rollout":
                    target = resolve_project(project_path, config, read_only=True)
                    allowed = codex_cwd_matches_project(str(swarm_cwd), project_path, config, target, child=True)
                else:
                    allowed = project_allowed(swarm_cwd, bound=project_path)
                if not allowed:
                    return rejected("invalid_project")
            metadata["swarm_cwd"] = project_scope_paths(swarm_cwd)[0]
        except (OSError, ValueError, RuntimeError):
            return rejected("invalid_project")
        metadata["swarm_parent"] = swarm_parent
    if head_sha:
        metadata["head_sha"] = head_sha

    raw = content.decode("utf-8", errors="replace") if isinstance(content, bytes) else content
    with get_connection(db_path) as conn:
        run_migrations(conn)
        recover_orphaned_jobs(
            conn, _pid_alive, project_id=project_id,
            stale_after_ms=(5 if inline else 30) * 60 * 1000,
        )
        job = None
        with conn:
            # Check queued evidence before deduplication or a cursor can hide
            # a collision. Hold the write lock through enqueue for new owners.
            conn.execute("BEGIN IMMEDIATE")
            if not matches_capture_owner(conn, project_id, session_id, source_type, metadata):
                return rejected("owner_mismatch")
            cursor = get_cursor(conn, project_id, session_id, source_type=source_type)
            if extraction_transcript is not None:
                cursor = None  # Opaque evidence cannot supply a transcript prefix.
            delta, is_delta, has_new = slice_storage_delta(raw, cursor)
            if not has_new:
                return {"job_id": None, "evidence_id": None, "delta_mode": False}, None
            prev_id = cursor.last_evidence_id if is_delta and cursor is not None else None
            metadata["chain_delta"] = is_delta
            if extraction_transcript is not None:
                metadata["extraction_transcript"] = extraction_transcript
            if git_diff:
                metadata["git_diff_evidence_id"] = store_evidence(
                    conn, project_id, session_id, "git_diff", git_diff,
                    metadata={"for_session": session_id}, commit=False,
                )
            evidence_id = store_evidence(
                conn, project_id, session_id, source_type, delta if is_delta else content,
                source_path=source_path, metadata=metadata, prev_evidence_id=prev_id, commit=False,
            )
            job_id = enqueue_extraction(
                conn, project_id, session_id, evidence_id, "extract.transcript", commit=False,
            )
            if inline:
                queued = get_job(conn, job_id)
                if queued.state not in {"claimed", "running", "completed"}:
                    ack_stage(
                        conn, job_id, "OBSERVED", output_ref=f"raw_evidence:{evidence_id}",
                        claimant=f"inline-{os.getpid()}", commit=False,
                    )
                    job = queued
    return {"job_id": job_id, "evidence_id": evidence_id, "delta_mode": is_delta}, job


@dataclass
class _ExtractedEvidence:
    evidence: RawEvidence
    candidates: list[Event]
    git_diff: str | None
    line_count: int
    anchor: str
    policy: dict[str, Any] | None
    worker_transcript: str | None


def _extract_evidence(
    conn: sqlite3.Connection,
    evidence_id: int,
    project_path: str | Path,
    config: Config,
    *,
    job: ExtractionJob | None = None,
) -> _ExtractedEvidence:
    from cognikernel.extraction.pipeline import SessionMetadata, extract_session
    from cognikernel.extraction.transcript import transcript_from_source
    from cognikernel.storage.cursors import slice_jsonl_for_extraction
    from cognikernel.storage.evidence import load_evidence, load_full_transcript

    evidence = load_evidence(conn, evidence_id)
    if evidence is None:
        raise ValueError(f"Evidence {evidence_id} is missing from raw_evidence")
    if not isinstance(evidence.metadata, dict):
        raise ValueError(f"Evidence {evidence_id} has invalid metadata")
    if job and (job.project_id != evidence.project_id or (
            "swarm_parent" in evidence.metadata and job.session_id != evidence.session_id)):
        raise ValueError("Extraction job does not own its evidence")
    content = evidence.content.decode("utf-8", errors="replace")
    if evidence.prev_evidence_id is not None:
        raw = load_full_transcript(conn, evidence_id).decode("utf-8", errors="replace")
        delta = content
    else:
        raw = evidence.metadata.get("extraction_transcript", content)
        delta = None
    extraction_slice, line_count, anchor = slice_jsonl_for_extraction(raw, None, captured_delta=delta)

    git_diff = None
    git_id = evidence.metadata.get("git_diff_evidence_id")
    if git_id is not None:
        git_evidence = load_evidence(conn, int(git_id))
        if (
            git_evidence is None or git_evidence.source_type != "git_diff"
            or git_evidence.project_id != evidence.project_id
        ):
            raise ValueError(f"Evidence {evidence_id} references missing or invalid Git diff {git_id}")
        git_diff = git_evidence.content.decode("utf-8", errors="replace")

    meta = SessionMetadata(
        # Older stores could enqueue jobs in different sessions for one raw row.
        project_id=job.project_id if job is not None else evidence.project_id,
        session_id=job.session_id if job is not None else evidence.session_id,
        started_at=evidence.captured_at,
        ended_at=evidence.captured_at,
        project_root=str(Path(project_path).resolve()),
    )
    worker_transcript = None
    if "swarm_parent" in evidence.metadata:
        from cognikernel.integration.swarm import worker_events

        # Extract only the new assistant turns. Pair tool replies with calls
        # from the full evidence chain, including calls in an earlier delta.
        candidates = worker_events(
            evidence.source_type, extraction_slice, meta, config.extractor,
            evidence.metadata["swarm_parent"], evidence.metadata.get("head_sha"),
            evidence.metadata.get("swarm_cwd"),
        )
        worker_transcript = raw
    else:
        transcript = transcript_from_source(evidence.source_type, extraction_slice)
        candidates = extract_session(transcript, meta, git_diff=git_diff, extractor=config.extractor)
    for event in candidates:
        event.evidence_id = evidence_id
        event.captured_at_sha = evidence.metadata.get("head_sha")
    policy = None
    if meta.extraction_policy is not None:
        policy = {
            "version": 1,
            "cognikernel_version": __version__,
            "input_format": evidence.source_type,
            "extractor": meta.extraction_policy,
        }
    return _ExtractedEvidence(evidence, candidates, git_diff, line_count, anchor, policy, worker_transcript)


def _merge_extracted_evidence(
    conn: sqlite3.Connection,
    extracted: _ExtractedEvidence,
    project_path: str | Path,
    config: Config,
    *,
    project_id: str,
    session_id: str,
) -> dict[str, Any]:
    from cognikernel.delta.merge import execute_merge

    return execute_merge(
        conn, session_id, extracted.candidates,
        embed_events=config.embedding_enabled,
        use_cross_encoder=config.cross_encoder_supersession,
        ground=build_grounding_context(conn, project_id, project_path),
        evidence_id=extracted.evidence.id,
        evidence_policy=extracted.policy,
        diagnostics_dir=config.logs_dir if config.merge_diagnostics else None,
    )


def _process_extraction_job(
    db_path: Path,
    project_path: str | Path,
    config: Config,
    job: ExtractionJob,
    *,
    completed_ref: str,
) -> dict[str, Any]:
    from cognikernel.storage.cursors import get_cursor, save_cursor
    from cognikernel.storage.jobs import ack_stage, fail_job

    try:
        with get_connection(db_path) as conn:
            extracted = _extract_evidence(conn, job.evidence_id, project_path, config, job=job)
            # Extraction can spend time in a model. Recheck the version before
            # the first write on this connection.
            require_supported_schema(read_schema_version(conn))
            parsed_ref = f"events:{len(extracted.candidates)}"
            ack_stage(conn, job.id, "PARSED", output_ref=parsed_ref)
            ack_stage(conn, job.id, "CLASSIFIED", output_ref=parsed_ref)
            stats = _merge_extracted_evidence(
                conn, extracted, project_path, config, project_id=job.project_id, session_id=job.session_id,
            )
            if extracted.worker_transcript is not None:
                from cognikernel.integration.swarm import capture_reports

                # Retry even after a committed merge. Stable report IDs let
                # replay finish a crash between the receipt and this ack.
                capture_reports(conn, extracted.evidence, extracted.worker_transcript)
            ack_stage(conn, job.id, "MERGED", output_ref=json_like_stats(stats))
            # Replayed or late jobs must leave a newer cursor in place.
            if "extraction_transcript" not in extracted.evidence.metadata:
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    latest = get_cursor(
                        conn, job.project_id, job.session_id, source_type=extracted.evidence.source_type,
                    )
                    if latest is None or (extracted.line_count, job.evidence_id) >= (
                        latest.last_line_count, latest.last_evidence_id or 0,
                    ):
                        save_cursor(
                            conn, job.project_id, job.session_id,
                            extracted.line_count, extracted.anchor, last_evidence_id=job.evidence_id,
                        )
            _update_symbol_graph(
                conn, job.project_id, str(project_path), extracted.git_diff, session_id=job.session_id,
            )
            ack_stage(conn, job.id, "PROJECTED", output_ref="projection:invalidated")
            ack_stage(conn, job.id, "COMPLETED", output_ref=completed_ref)
    except NewerSchemaError:
        raise
    except Exception as exc:
        with get_connection(db_path) as conn:
            try:
                fail_job(conn, job.id, "EXTRACTOR_BUG", str(exc))
            except Exception:
                pass
        raise

    return {
        **stats,
        "extracted": len(extracted.candidates),
        "evidence_id": job.evidence_id,
        "job_id": job.id,
        "delta_mode": extracted.evidence.prev_evidence_id is not None,
    }


def _worker_log(project_id: str, msg: str, *, log_dir: Path | None = None) -> None:
    """Append a line to the worker log. Workers run detached with stdout/stderr
    on DEVNULL — without this, every failure is invisible (gamma post-mortem F2)."""
    try:
        log_dir = log_dir if log_dir is not None else Config.load().logs_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(log_dir / f"worker-{project_id}.log", "a", encoding="utf-8") as f:
            f.write(f"{stamp} {msg}\n")
    except Exception:
        pass


def _pid_alive(pid: int) -> bool:
    """Check process liveness conservatively when the OS denies inspection."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle.restype = wintypes.BOOL
        synchronize = 0x00100000
        handle = kernel.OpenProcess(synchronize, False, pid)
        if not handle:
            # ERROR_INVALID_PARAMETER indicates that the PID no longer exists.
            return ctypes.get_last_error() != 87
        try:
            # A signaled process handle means the process has exited.
            return kernel.WaitForSingleObject(handle, 0) != 0
        finally:
            kernel.CloseHandle(handle)

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _acquire_worker_lock(
    project_id: str,
    cognikernel_dir: Path | None = None,
) -> BinaryIO | None:
    """Try to hold the project's worker lock until the returned file is closed."""
    import errno

    base = cognikernel_dir if cognikernel_dir is not None else (Path.home() / ".cognikernel")
    lock_dir = base / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock = (lock_dir / f"worker-{project_id}.lock").open("a+b")
    # Keep the same file for all contenders. Unlinking would let a second
    # worker lock a replacement file while the first still owns the old file.
    try:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        lock.close()
        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
            return None
        raise
    return lock


def process_jobs(
    project_path: str | Path,
    config: Config | None = None,
    max_jobs: int = 50,
    time_budget_s: float | None = None,
) -> dict[str, Any]:
    """Claim and process all queued extraction jobs for a project.

    This is the processing half of the I4 decoupled pipeline. It runs either in
    the long-lived MCP server's queue-drainer thread or as an explicit CLI worker.
    Processes jobs in oldest-first order and advances the ingest cursor after
    each successful merge.

    Hardened after the gamma post-mortem:
    - single-flight lock (one worker per project; extra spawns exit immediately)
    - startup retried on a locked DB instead of crashing silently
    - claim loop survives a race-lost claim (re-checks the queue, doesn't exit)
    - only TIMEOUT dead-letters are auto-replayed (poison jobs stay dead)
    - git diffs persisted by capture are loaded and passed through
    - the cursor never moves backwards

    Returns summary stats: {"processed": int, "failed": int, "replayed": int,
    "skipped": bool} — skipped=True means another worker held the lock.
    """
    import json as _json
    from functools import partial

    from cognikernel.storage.jobs import (
        DRAIN_CLAIMANT_PREFIX,
        WORKER_STALE_AFTER_MS,
        claim_next_job,
        list_jobs,
        recover_orphaned_jobs,
        replay_dead_letter,
    )

    config = config or Config.load(project_path=project_path)
    from cognikernel.delta.supersede_xenc import set_diagnostics_dir
    set_diagnostics_dir(config.cognikernel_dir)
    project_id = resolve_project_id(project_path, config)
    db_path = get_db_path(config, project_id)
    claimant = f"{DRAIN_CLAIMANT_PREFIX}{os.getpid()}"
    worker_log = partial(_worker_log, project_id, log_dir=config.logs_dir)
    processed = failed = replayed = 0

    lock = _acquire_worker_lock(project_id, cognikernel_dir=config.cognikernel_dir)
    if lock is None:
        worker_log(f"{claimant} exit: another worker holds the lock")
        return {"processed": 0, "failed": 0, "replayed": 0, "skipped": True}

    try:
        # Startup: a long-running merge elsewhere can hold the write lock briefly.
        # Retry instead of crashing — a crashed worker leaves jobs queued forever.
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                with get_connection(db_path) as conn:
                    run_migrations(conn)
                    recover_orphaned_jobs(
                        conn, _pid_alive, project_id=project_id,
                        owns_drain=True, stale_after_ms=WORKER_STALE_AFTER_MS,
                    )
                    # Auto-replay ONLY process-killed jobs (failure_class TIMEOUT).
                    # POISON_INPUT / EXTRACTOR_BUG dead-letters need a human or a
                    # code fix — resurrecting them forever masks real bugs.
                    dead_jobs = list_jobs(conn, project_id, state="dead_lettered", limit=max_jobs)
                    for dj in dead_jobs:
                        if dj.failure_class != "TIMEOUT":
                            continue
                        try:
                            replay_dead_letter(conn, dj.id)
                            replayed += 1
                        except Exception:
                            pass
                last_exc = None
                break
            except NewerSchemaError as exc:
                worker_log(f"{claimant} stopped: {exc}")
                raise
            except Exception as exc:
                last_exc = exc
                worker_log(f"{claimant} startup attempt {attempt + 1} failed: {exc}")
                time.sleep(2.0 * (attempt + 1))
        if last_exc is not None:
            worker_log(f"{claimant} giving up after 3 startup attempts")
            return {"processed": 0, "failed": 0, "replayed": replayed, "skipped": False}

        worker_log(f"{claimant} started (replayed {replayed} TIMEOUT dead-letters)")

        started_at = time.monotonic()
        budget = max_jobs
        while budget > 0:
            budget -= 1
            if time_budget_s is not None and (time.monotonic() - started_at) >= time_budget_s:
                worker_log(f"{claimant} time budget {time_budget_s}s exhausted — exiting "
                                        f"(remaining jobs stay queued for the next drain)")
                break
            try:
                with get_connection(db_path) as conn:
                    job = claim_next_job(conn, "extract.transcript", claimant, project_id=project_id)
                    if job is None:
                        # A lost claim race can leave another runnable job queued.
                        try:
                            remaining = conn.execute(
                                "SELECT COUNT(*) FROM extraction_jobs "
                                "WHERE state IN ('queued','retryable_failure') "
                                "AND job_category='extract.transcript' AND project_id=?",
                                (project_id,),
                            ).fetchone()[0]
                        except Exception:
                            break
            except NewerSchemaError:
                raise
            except Exception as exc:
                worker_log(f"{claimant} claim failed: {exc}")
                time.sleep(1.0)
                continue
            if job is None:
                if remaining == 0:
                    break
                time.sleep(0.3)
                continue

            try:
                stats = _process_extraction_job(db_path, project_path, config, job, completed_ref="process_jobs")
                processed += 1
                worker_log(f"{claimant} job={job.id} done: {json_like_stats(stats)}")
            except NewerSchemaError:
                raise
            except Exception as exc:
                failed += 1
                worker_log(f"{claimant} job={job.id} FAILED: {exc}")

    finally:
        lock.close()

    summary = {"processed": processed, "failed": failed, "replayed": replayed, "skipped": False}
    worker_log(f"{claimant} exit: {_json.dumps(summary)}")
    _log.info("process_jobs.done", extra=summary)
    return summary


def replay_job(
    project_path: str | Path,
    job_id: int,
    config: Config | None = None,
) -> dict[str, Any]:
    """Run the original evidence and complete its dead-lettered job in place."""
    from cognikernel.delta.supersede_xenc import set_diagnostics_dir
    from cognikernel.storage.jobs import ack_stage, get_job, replay_dead_letter

    config = config or Config.load(project_path=project_path)
    set_diagnostics_dir(config.cognikernel_dir)
    project_id = resolve_project_id(project_path, config)
    db_path = get_db_path(config, project_id)

    with get_connection(db_path) as conn, conn:
        run_migrations(conn)
        # Keep the revived job unavailable to the queue worker during replay.
        conn.execute("BEGIN IMMEDIATE")
        job = get_job(conn, job_id)
        if job.state != "dead_lettered":
            raise ValueError(
                f"job {job_id} is not dead-lettered (state={job.state!r}); "
                "only dead-lettered jobs can be replayed"
            )
        if conn.execute("SELECT 1 FROM raw_evidence WHERE id=?", (job.evidence_id,)).fetchone() is None:
            raise ValueError(
                f"evidence_id={job.evidence_id} referenced by job {job_id} "
                "is missing from raw_evidence"
            )
        replay_dead_letter(conn, job_id, commit=False)
        ack_stage(
            conn, job_id, "OBSERVED", output_ref=f"raw_evidence:{job.evidence_id}",
            claimant=f"inline-{os.getpid()}", commit=False,
        )

    return _process_extraction_job(db_path, project_path, config, job, completed_ref="session_end")


def get_projection(
    project_path: str | Path,
    config: Config | None = None,
) -> Projection:
    """Return the current (possibly rebuilt) Projection for *project_path*."""
    return get_projection_with_handoff(project_path, config)[0]


def _read_handoff_projection(
    conn: sqlite3.Connection, project_id: str, project_path: str | Path, config: Config,
) -> tuple[Projection, HandoffStatus]:
    """Prepare the projection, then begin the read snapshot for memory delivery."""
    from cognikernel.integration.claim_delivery import qualify_projection, read_claim_delivery
    from cognikernel.integration.handoff import read_handoff
    from cognikernel.storage.projections import load_projection, needs_rebuild, rebuild_projection

    if needs_rebuild(conn, project_id):
        rebuild_projection(conn, project_id)
    # A capture or merge can land during rebuild. Read the projection and
    # its status together, without upgrading a read lock to rebuild.
    conn.execute("BEGIN")
    projection = load_projection(conn, project_id)
    if projection is None:
        projection = Projection(project_id=project_id, built_at=0, event_id_high_water=-1)
    deliveries = read_claim_delivery(conn, project_id, project_path)
    return qualify_projection(projection, deliveries), read_handoff(conn, project_id, config)


def get_projection_with_handoff(
    project_path: str | Path, config: Config | None = None,
) -> tuple[Projection, HandoffStatus]:
    """Read the saved projection with the state of its underlying captures."""
    config = config or Config.load(project_path=project_path)
    project_id = resolve_project_id(project_path, config)
    with get_connection(get_db_path(config, project_id)) as conn, conn:
        run_migrations(conn)
        return _read_handoff_projection(conn, project_id, project_path, config)


def _carried_thread_label(active_thread: "Event | None", order: dict, labels: dict[str, str]) -> str:
    """"S1 · 09-11" when the active thread was opened before the most recent session, else "".

    Labels on changed values were removed: they tagged a handful of lines across 60
    project stores and never showed an effect in the micro benchmark
    (research/benchmarking/micro/results_2026-09-13b.md).
    """
    if active_thread is None or active_thread.session_id not in order or active_thread.session_id not in labels:
        return ""
    latest = max(position.position for position in order.values())
    return labels[active_thread.session_id] if order[active_thread.session_id].position < latest else ""


def _active_thread_reserve(thread: "Event | None", label: str = "") -> int:
    """Tokens the Active thread section will cost once rendered, or 0.

    Measured from the rendered section, NOT from `estimate_tokens`: the two
    cover different field sets. `estimate_tokens` counts description, rationale,
    path and affected_files; `_render_active_thread` emits description, state,
    next_steps and four lines of scaffolding. Their only overlap is description,
    so `estimate_tokens` both undershoots (missing state/next_steps/headers) and
    overcharges (rationale/path) on the same event. `count_tokens_accurate` is
    the counter the render backstop uses, so this reserve is exact.
    """
    if thread is None:
        return 0
    # Imported inside the function, matching this module's existing style:
    # render_state imports every injection module lazily (session.py:635-641),
    # and integration/resources.py imports session — a module-level import of
    # injection.template here risks a cycle.
    from cognikernel.injection.template import _render_active_thread, count_tokens_accurate
    return count_tokens_accurate(_render_active_thread([thread], label=label))


def render_state(
    project_path: str | Path,
    config: Config | None = None,
    session_id: str | None = None,
) -> str:
    """Return the rendered injection block — what would be prepended to the LLM system prompt.

    When `session_id` is provided (the SessionStart hook passes it), the events
    that actually rendered are recorded in the render ledger (channel 'block')
    so CK-1 can skip what this session already has in context. Fail-open: a
    ledger error never affects the returned block.
    """
    from cognikernel.compression.greedy import greedy_fill
    from cognikernel.compression.token_count import count_tokens
    from cognikernel.injection.ordering import make_injection_context, select_active_thread
    from cognikernel.injection.template import render_with_budget_enforcement_ex
    from cognikernel.storage import symbol_files as sf
    from cognikernel.storage.projections import projection_to_events
    from cognikernel.storage.sections import THREAD_TYPES
    from cognikernel.symbols.store import load_symbol_nodes, load_symbol_edges
    from cognikernel.symbols.projection import compress_to_skeleton

    config = config or Config.load(project_path=project_path)
    project_id = resolve_project_id(project_path, config)
    db_path = get_db_path(config, project_id)

    with get_connection(db_path) as conn, conn:
        run_migrations(conn)
        projection, handoff = _read_handoff_projection(conn, project_id, project_path, config)
        events = projection_to_events(projection)
        session_count: int = conn.execute(
            """
            SELECT COUNT(DISTINCT session_id)
            FROM (
                SELECT session_id FROM extraction_jobs WHERE project_id = ?
                UNION
                SELECT session_id FROM events WHERE project_id = ?
            )
            """,
            (project_id, project_id),
        ).fetchone()[0]
        nodes = load_symbol_nodes(conn, project_id)
        edges = load_symbol_edges(conn, project_id)
        # Phase B-2: read symbol_files for truthful skeleton header.
        coverage = sf.coverage_stats(conn, project_id)
        refresh = sf.most_recent_refresh(conn, project_id)
        # The carried thread's session label is context; a failure renders the
        # block without it rather than failing the render.
        try:
            from cognikernel.storage.provenance import session_labels, session_order

            order = session_order(conn, project_id)
            sess_labels = session_labels(conn, project_id)
        except Exception as exc:
            logging.getLogger("cognikernel.session").warning("session labels unavailable: %s", exc)
            order, sess_labels = {}, {}

    project_name = Path(project_path).resolve().name
    notice = "\n".join(part for part in (handoff.notice(), projection.claim_review) if part)
    budget = config.token_budget
    if notice:
        budget = max(0, budget - count_tokens(notice + "\n\n"))
    hot_files = _compute_hot_files(events)
    # Only one thread can ever render (template._render_active_thread takes
    # threads[0]), so the rest are pure cost: they consume budget, and every
    # surviving one was recorded in the render ledger as verbatim-exposed,
    # which suppresses it from CK-1 for the whole session despite never having
    # been shown. Select first, reserve the rendered cost, exclude the rest.
    active_thread = select_active_thread(events)
    thread_label = _carried_thread_label(active_thread, order, sess_labels)
    reserve = _active_thread_reserve(active_thread, thread_label)
    # This drops EVERY THREAD_OPEN from the fill, not just the loser(s); only
    # `active_thread` (the select_active_thread winner) is appended back
    # below. A thread whose authority routes it to pending_confirmations
    # (assistant_answer_to_user_question — ordering.py:86-92) makes
    # select_active_thread return None for it, so such a thread now never
    # reaches the renderer at all, where previously it could still render in
    # the pending-confirmation section. Unreachable today: the only producer
    # of that authority is windowing.py:359, hard-wired to
    # event_type="CONSTRAINT_SOFT", which is never a THREAD_OPEN.
    candidates = [e for e in events if e.event_type not in THREAD_TYPES]
    selected = greedy_fill(candidates, budget, reserved_tokens=reserve)
    if active_thread is not None:
        # Appended, not left in the fill: the renderer treats the active thread
        # as undroppable (template.py:489, :506), but greedy_fill would happily
        # evict a high-authority/low-weight thread by weight. Position carries
        # no meaning — partition_events re-buckets and re-sorts (ordering.py:108-114),
        # and template.py:139 exempts threads from the structural/dedup pass.
        selected.append(active_thread)
    hot_paths = _compute_hot_weights(events)
    skeleton = compress_to_skeleton(
        nodes, edges,
        budget_tokens=config.skeleton_budget,
        hot_paths=hot_paths,
    )

    ctx = make_injection_context(
        events=selected,
        project_name=project_name,
        session_number=session_count,
        total_sessions=session_count,
        state_version=1,
        token_budget=budget,
    )
    ctx.hot_files = hot_files
    ctx.skeleton = skeleton
    ctx.ckl_mode = config.ckl_mode
    ctx.ckl_v2 = config.ckl_v2
    # J7.2: section caps track the configured budget proportionally so a
    # larger block grows every section, not just the greedy tail.
    ctx.section_budgets = config.section_budgets.scaled(budget)
    # Phase B trust signals — only carried through to the renderer.
    ctx.hook_policy = config.hook_policy
    ctx.tool_guidance = config.tool_guidance
    ctx.retry_window_seconds = config.deny_retry_window_seconds
    ctx.skeleton_coverage = coverage
    ctx.skeleton_refresh = refresh
    ctx.thread_label = thread_label
    block, survivors = render_with_budget_enforcement_ex(ctx)
    if session_id:
        try:
            from cognikernel.storage.render_ledger import record_rendered
            with get_connection(db_path) as conn:
                record_rendered(
                    conn, project_id, session_id,
                    (e.id for e in survivors if e.id is not None),
                    "block",
                )
        except Exception:
            pass  # ledger is observability, never load-bearing
    if notice:
        return f"{notice}\n\n{block}" if block else notice
    return block


@dataclass
class _RebuildSnapshot:
    evidence_count: int
    rows: dict[int, dict[str, Any]] = field(default_factory=dict)
    selected_ids: list[int] = field(default_factory=list)
    reports: list[sqlite3.Row] = field(default_factory=list)
    observations: list[sqlite3.Row] = field(default_factory=list)


def rebuild_from_raw(
    project_path: str | Path,
    since_evidence_id: int = 0,
    dry_run: bool = False,
    config: Config | None = None,
) -> dict[str, Any]:
    """Re-extract selected captures into a separate database under current policy.

    The source is read-only. A partial rebuild copies older dependencies so
    the selected captures can be reconstructed, and only extracts captures
    above the cutoff. Historical evidence is copied with its original IDs.
    """
    from tempfile import TemporaryDirectory

    from cognikernel.delta.supersede_xenc import set_diagnostics_dir

    config = config or Config.load(project_path=project_path)
    set_diagnostics_dir(config.cognikernel_dir)
    project_id = resolve_project_id(project_path, config, read_only=True)
    db_path = config.projects_dir / f"{project_id}.db"
    sidecar_path = db_path.with_name(db_path.name + ".rebuild")

    snapshot = _read_rebuild_evidence(db_path, project_id, since_evidence_id, dry_run)
    summary = {
        "sidecar_path": str(sidecar_path),
        "evidence_count": snapshot.evidence_count,
        "since_evidence_id": since_evidence_id,
    }
    if dry_run:
        return {"dry_run": True, **summary}

    db_path.parent.mkdir(parents=True, exist_ok=True)
    total_extracted = total_inserted = total_updated = errors = 0
    sessions_seen: set[str] = set()

    with TemporaryDirectory(dir=db_path.parent, prefix=".rebuild-") as staging_dir:
        staged_path = Path(staging_dir) / sidecar_path.name
        with get_connection(staged_path) as conn:
            run_migrations(conn)
            with conn:
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('rebuild_source', ?)",
                    (str(db_path),),
                )
                conn.executemany(
                    """
                    INSERT INTO raw_evidence
                        (id, project_id, session_id, source_type, source_path, captured_at,
                         content_sha256, content_encoding, content_blob,
                         original_size_bytes, stored_size_bytes, metadata,
                         llm_extractor_version, prev_evidence_id)
                    VALUES (:id, :project_id, :session_id, :source_type, :source_path, :captured_at,
                            :content_sha256, :content_encoding, :content_blob,
                            :original_size_bytes, :stored_size_bytes, :metadata,
                            :llm_extractor_version, :prev_evidence_id)
                    """,
                    snapshot.rows.values(),
                )

            for evidence_id in snapshot.selected_ids:
                row = snapshot.rows[evidence_id]
                if row["source_type"] in {"git_diff", "tool_payload"}:
                    continue
                session_id = row["session_id"]
                try:
                    extracted = _extract_evidence(conn, evidence_id, project_path, config)
                    stats = _merge_extracted_evidence(
                        conn, extracted, project_path, config, project_id=project_id, session_id=session_id,
                    )
                    _update_symbol_graph(
                        conn, project_id, str(project_path), extracted.git_diff, session_id=session_id,
                    )
                    total_extracted += len(extracted.candidates)
                    total_inserted += stats.get("inserted", 0)
                    total_updated += stats.get("updated", 0)
                    sessions_seen.add(session_id)
                except Exception as exc:
                    _log.warning("rebuild.evidence_failed: evidence %s: %s", evidence_id, exc)
                    errors += 1

            # Replay can assign new event IDs and use a later occurrence as
            # the primary evidence. Keep the original report only when the
            # same claim identity is linked to one of its original captures.
            # This also preserves reports on rebuilt historical claims.
            with conn:
                conn.executemany(
                    """INSERT INTO swarm_observations
                       (scope, node, origin_id, source_evidence_id, passed, pythonpath_src, method_id)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    snapshot.observations,
                )
                restored = conn.executemany(
                    """INSERT INTO claim_reports(event_id, report_id, origin_id, kind, outcome, recorded_at,
                                                 source_evidence_id, method_id)
                       SELECT e.id, ?, ?, ?, ?, ?, ?, ? FROM events e
                       WHERE e.project_id=? AND e.event_type=? AND e.content_hash=?
                         AND json_extract(e.payload, '$.swarm_scope') IS ?
                         AND (json_extract(e.payload, '$.swarm_scope') IS NULL OR e.captured_at_sha IS ?)
                         AND EXISTS (
                             SELECT 1 FROM json_each(?) AS original
                             WHERE original.value=e.evidence_id OR EXISTS (
                                 SELECT 1 FROM event_provenance p
                                 WHERE p.event_id=e.id AND p.raw_evidence_id=original.value
                             )
                         )""",
                    snapshot.reports,
                ).rowcount

            # Publish a self-contained database with all WAL changes applied.
            conn.execute("PRAGMA journal_mode=DELETE")

        if any(sidecar_path.with_name(sidecar_path.name + suffix).exists() for suffix in ("-wal", "-shm")):
            raise RuntimeError(f"Close existing connections to the rebuild sidecar before replacing {sidecar_path}")
        staged_path.replace(sidecar_path)

    result = {
        **summary,
        "dependency_count": len(snapshot.rows) - snapshot.evidence_count,
        "sessions_processed": len(sessions_seen),
        "total_extracted": total_extracted,
        "total_inserted": total_inserted,
        "total_updated": total_updated,
        "reports_restored": restored,
        "reports_unmatched": len(snapshot.reports) - restored,
        "errors": errors,
    }
    _log.info("rebuild.done", extra={"project_id": project_id, **result})
    return result


def _read_rebuild_evidence(
    db_path: Path,
    project_id: str,
    since_evidence_id: int,
    dry_run: bool,
) -> _RebuildSnapshot:
    import json

    if not db_path.is_file():
        return _RebuildSnapshot(0)

    with get_readonly_connection(db_path) as conn:
        conn.execute("BEGIN")  # All selected rows and dependencies share a snapshot.
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='raw_evidence'").fetchone():
            return _RebuildSnapshot(0)
        if dry_run:
            count = conn.execute(
                "SELECT COUNT(*) FROM raw_evidence WHERE project_id=? AND id>?",
                (project_id, since_evidence_id),
            ).fetchone()[0]
            return _RebuildSnapshot(count)

        rows = {
            row["id"]: dict(row)
            for row in conn.execute(
                "SELECT * FROM raw_evidence WHERE project_id=? AND id>? ORDER BY id",
                (project_id, since_evidence_id),
            )
        }
        snapshot = _RebuildSnapshot(len(rows), rows, list(rows))
        _read_rebuild_reports(conn, snapshot, project_id, since_evidence_id)
        pending = list(rows.values())
        checked_ids = set(rows)
        while pending:
            row = pending.pop()
            # Legacy stores can predate either column.
            row.setdefault("prev_evidence_id", None)
            row.setdefault("llm_extractor_version", "")
            git_id = None
            try:
                metadata = json.loads(row["metadata"])
                if isinstance(metadata, dict) and metadata.get("git_diff_evidence_id") is not None:
                    git_id = int(metadata["git_diff_evidence_id"])
            except (ValueError, TypeError, OverflowError):
                pass  # The extraction pass reports invalid records by evidence ID.
            for dependency_id in (row["prev_evidence_id"], git_id):
                if dependency_id is None or dependency_id in checked_ids:
                    continue
                checked_ids.add(dependency_id)
                dependency = conn.execute(
                    "SELECT * FROM raw_evidence WHERE project_id=? AND id=?",
                    (project_id, dependency_id),
                ).fetchone()
                if dependency is not None:
                    rows[dependency_id] = dict(dependency)
                    pending.append(rows[dependency_id])

        _read_rebuild_observations(conn, snapshot, project_id)

    return snapshot


def _read_rebuild_reports(
    conn: sqlite3.Connection, snapshot: _RebuildSnapshot, project_id: str, since_evidence_id: int,
) -> None:
    # Read-only sources include release stores without reports, and the
    # experimental layouts that predate source or method IDs.
    columns = {r[1] for r in conn.execute("PRAGMA table_info(claim_reports)")}
    if not columns:
        return
    source = "r.source_evidence_id" if "source_evidence_id" in columns else "NULL"
    method = "r.method_id" if "method_id" in columns else "NULL"
    snapshot.reports = conn.execute(
        f"""WITH occurrences AS (
                SELECT e.id AS event_id, e.evidence_id AS evidence_id
                FROM events e JOIN raw_evidence s ON s.id=e.evidence_id
                WHERE e.project_id=:project AND s.project_id=:project AND s.id > :cutoff
                UNION
                SELECT p.event_id, p.raw_evidence_id
                FROM event_provenance p JOIN raw_evidence s ON s.id=p.raw_evidence_id
                WHERE s.project_id=:project AND s.id > :cutoff
            ), selected AS (
                SELECT event_id, json_group_array(evidence_id) AS evidence_ids
                FROM occurrences GROUP BY event_id
            )
            SELECT r.report_id, r.origin_id, r.kind, r.outcome, r.recorded_at,
                   {source} AS source_evidence_id, {method}, e.project_id, e.event_type, e.content_hash,
                   json_extract(e.payload, '$.swarm_scope'), e.captured_at_sha, selected.evidence_ids
            FROM claim_reports r JOIN events e ON e.id=r.event_id
            JOIN selected ON selected.event_id=e.id
            WHERE e.project_id=:project""",
        {"project": project_id, "cutoff": since_evidence_id},
    ).fetchall()
    # A tool-only worker can supply the sole contradiction before the
    # selected claim arrives. Copy its evidence as a dependency, without
    # extracting older claims in a partial rebuild.
    for report in snapshot.reports:
        source_id = report["source_evidence_id"]
        if source_id is not None and source_id not in snapshot.rows:
            row = conn.execute(
                "SELECT * FROM raw_evidence WHERE project_id=? AND id=?", (project_id, source_id),
            ).fetchone()
            if row is None:
                raise ValueError(f"Missing report evidence {source_id} in project {project_id}")
            snapshot.rows[source_id] = dict(row)


def _read_rebuild_observations(conn: sqlite3.Connection, snapshot: _RebuildSnapshot, project_id: str) -> None:
    import json

    columns = {r[1] for r in conn.execute("PRAGMA table_info(swarm_observations)")}
    if columns:
        method = "o.method_id" if "method_id" in columns else "NULL"
        snapshot.observations = conn.execute(
            f"""SELECT o.scope, o.node, o.origin_id, o.source_evidence_id,
                       o.passed, o.pythonpath_src, {method}
                FROM swarm_observations o JOIN raw_evidence s ON s.id=o.source_evidence_id
                JOIN json_each(?) AS copied ON copied.value=s.id
                WHERE s.project_id=?""",
            (json.dumps(list(snapshot.rows)), project_id),
        ).fetchall()


def _update_symbol_graph(
    conn,
    project_id: str,
    project_path: str,
    git_diff: str | None,
    session_id: str = "",
) -> None:
    """Parse changed files and upsert symbol graph + symbol_files (C1).

    Errors are logged, never raised. Passes `project_path` so apply_symbol_update
    populates `symbol_files` rows — necessary for the first-session walk where
    no PostToolUse hook fired but the next session's strict-mode gate needs
    file-level authority for every scanned file.
    """
    try:
        from cognikernel.symbols.extractor import build_symbol_update
        from cognikernel.symbols.store import (
            apply_symbol_update,
            prune_out_of_scope_symbols,
        )
        from cognikernel.extraction.git_augment import parse_diff

        changed_files = parse_diff(git_diff) if git_diff else []
        update = build_symbol_update(project_id, project_path, changed_files)
        apply_symbol_update(
            conn,
            update,
            project_path=project_path,
            session_id=session_id,
            last_action="scan",
        )
        # Retire nodes for paths that should never have been scanned. Without
        # this, tightening the scan rules only affects NEW nodes and existing
        # graphs keep spending the skeleton budget on vendored trees forever.
        removed = prune_out_of_scope_symbols(conn, project_id, project_path)
        if removed:
            _log.info("symbol_graph.pruned", extra={"paths_removed": removed})
    except Exception as exc:
        _log.warning("symbol_graph.update_failed", extra={"error": str(exc)})


def _compute_hot_files(
    events: list,
    min_mentions: int = 2,
) -> list[tuple[str, int, str]]:
    """Aggregate COMPONENT_STATUS events by path, return paths with total_mentions >= min_mentions.

    Defensively drops bare-basename paths (e.g. ``env.py``) — these are
    extractor noise that conflicts with the prefixed canonical form
    (``alembic/env.py``). New extractions filter at insertion time
    (see ``extraction/file_mentions.py``); this filter protects projects
    whose DB already contains pre-fix bare-basename rows.
    """
    from collections import defaultdict
    from cognikernel.utils.paths import is_bare_basename
    files: dict = defaultdict(lambda: {"mentions": 0, "intent": ""})
    for e in events:
        if e.event_type != "COMPONENT_STATUS":
            continue
        path = e.payload.get("path", "")
        if not path or is_bare_basename(path):
            continue
        files[path]["mentions"] += e.mention_count or 1
        if not files[path]["intent"]:
            intent = e.payload.get("intent", "")
            if intent and intent != path:
                files[path]["intent"] = intent
    return sorted(
        [(p, d["mentions"], d["intent"]) for p, d in files.items()
         if d["mentions"] >= min_mentions],
        key=lambda x: -x[1],
    )


def _compute_hot_weights(events: list, alpha: float = 0.15) -> dict[str, float]:
    """Per-file hotness for `compress_to_skeleton`'s graded hot bonus, in (0, 1].

    `_compute_hot_files` above answers a different question (what to show in
    the "Most active files" display list) and keeps its own hard
    `min_mentions` cliff and flat weighting for that purpose unchanged. This
    function answers "how much should this file's ranking score be boosted,
    relative to every other candidate" — a continuous signal, not a gate.

    A flat set-membership bonus (the previous scoring input) saturates: once
    several files clear a threshold they all get the identical boost,
    discriminating nothing between them, and files with only one recent
    mention this session were invisible even when that mention is the most
    relevant thing in the project right now (measured directly: a file
    genuinely edited in the newest session, cited once, lost its rank-order
    to a file edited two sessions earlier and cited twice, because the old
    scheme could see the count but not the recency).

    Recency is measured in session ordinals, not wall-clock time — sessions
    are minutes apart in a testing burst and days apart in real use, and a
    wall-clock half-life tuned for one regime misbehaves in the other.
    Reuses the same hyperbolic recency/logarithmic repetition primitives
    already used for event-weight ranking (compression/weights.py) rather
    than inventing a second decay law.
    """
    from collections import defaultdict

    from cognikernel.compression.recency import recency_factor
    from cognikernel.compression.weights import repetition_factor
    from cognikernel.utils.paths import is_bare_basename

    status_events = [e for e in events if e.event_type == "COMPONENT_STATUS"]
    if not status_events:
        return {}

    # Session ordinals by first appearance, chronological — same convention as
    # storage/projections.py::_apply_composite_weights, computed independently
    # here since that ordinal is never persisted onto the Event objects
    # themselves (last_mentioned_session defaults to 0 off the projection path
    # this function is called from — confirmed empirically, not assumed).
    first_seen: dict[str, int] = {}
    for e in status_events:
        prior = first_seen.get(e.session_id)
        if prior is None or e.created_at < prior:
            first_seen[e.session_id] = e.created_at
    session_order = sorted(first_seen, key=lambda sid: first_seen[sid])
    session_ord = {sid: i + 1 for i, sid in enumerate(session_order)}
    current_session = len(session_ord)

    raw: dict[str, float] = defaultdict(float)
    for e in status_events:
        path = e.payload.get("path", "")
        if not path or is_bare_basename(path):
            continue
        sessions_ago = max(0, current_session - session_ord.get(e.session_id, current_session))
        raw[path] += repetition_factor(e.mention_count or 1) * recency_factor(sessions_ago, alpha=alpha)

    peak = max(raw.values(), default=0.0) or 1.0
    return {path: v / peak for path, v in raw.items()}


def build_grounding_context(conn, project_id: str, project_path):
    """Assemble the path inventory the quality gate grounds component events against.

    Built ONCE per merge from data already reachable — the symbol store plus a
    project walk — so a per-event check is a set lookup with no I/O. Adding the
    parameter to execute_merge is not the same as supplying it; without this
    call site the gate's grounding branch never runs, which is exactly how the
    gate itself sat dead in persist_events.

    Never raises: on any failure it returns an empty context, and an empty
    context is treated by the gate as "cannot verify" rather than "nothing is
    real" (see _admit_inner) — otherwise a brand-new project with no inventory
    would have every component event downgraded.
    """
    from pathlib import Path

    from cognikernel.quality.gate import GroundingContext

    known: set[str] = set()
    try:
        rows = conn.execute(
            "SELECT DISTINCT path FROM symbol_nodes WHERE project_id = ?",
            (project_id,),
        ).fetchall()
        known.update(p for (p,) in rows if p)
    except Exception as exc:
        _log.debug("grounding.symbol_load_failed", extra={"error": str(exc)})

    suffixes: frozenset[str] = frozenset()
    try:
        from cognikernel.symbols.extractor import (
            EXTRACTABLE_SUFFIXES,
            _discover_project_paths,
        )

        known.update(_discover_project_paths(Path(project_path)))
        # Bound the inventory's authority to the languages it actually walks.
        # Without this, a real internal/db/pool.go is absent for a reason that
        # has nothing to do with existing, and every component event in a
        # Go/Rust/Java project gets downgraded off the block.
        suffixes = EXTRACTABLE_SUFFIXES
    except Exception as exc:
        _log.debug("grounding.walk_failed", extra={"error": str(exc)})

    return GroundingContext(frozenset(known), suffixes)
