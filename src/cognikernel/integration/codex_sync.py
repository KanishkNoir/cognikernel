"""Pull Codex CLI session memory into the shared store (Sprint L / L2).

Codex records local sessions as rollout JSONL
under ``~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl`` whose ``session_meta`` header
carries the working directory. This module scans those rollouts, keeps the ones
whose ``cwd`` maps to a given project, and feeds each through the *same*
``session_capture`` path Claude Code uses — so the entire delta/dedup/idempotency
machinery applies unchanged and re-scanning is a cheap no-op.

Driven at the handoff boundary (Claude's SessionStart, or ``cognikernel codex-sync``),
this is what closes the Codex -> Claude half of the cross-platform loop. It never
raises: a missing dir, an unreadable file, or a malformed rollout degrades to
"captured nothing", logged at WARNING.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Iterator
from pathlib import Path, PureWindowsPath
from typing import Any, TextIO

from cognikernel.config import Config
from cognikernel.extraction.jsonl_converter import iter_jsonl_objects
from cognikernel.integration.capture_scope import (
    MAX_TRANSCRIPT_BYTES, codex_cwd_matches_project, reject_capture, valid_actor_id,
)
from cognikernel.storage.connection import (
    project_paths_equivalent,
    project_scope_paths,
    resolve_project,
)

_log = logging.getLogger("cognikernel.codex_sync")

# Bytes-ish prefix read per rollout for the cwd check. The session_meta header is
# normally line 1; 64K covers ordering tolerance without paying a full read of
# every large rollout on every SessionStart just to discover it's another
# project's session.
_HEADER_PREFIX_CHARS = 64 * 1024


def codex_sessions_root(config: Config | None = None) -> Path:
    """Resolve the Codex sessions directory: config override, $CODEX_HOME, else ~/.codex."""
    if config is not None and config.codex_home is not None:
        home = Path(config.codex_home)
    else:
        env = os.environ.get("CODEX_HOME")
        home = Path(env) if env else Path.home() / ".codex"
    return home / "sessions"


def _header_lines(stream: TextIO) -> Iterator[str]:
    remaining = _HEADER_PREFIX_CHARS
    for _ in range(5):
        line = stream.readline(remaining)
        if not line:
            break
        remaining -= len(line)
        yield line


def _read_session_meta(stream: TextIO) -> dict[str, Any] | None:
    """Return the session_meta payload (cwd, id, ...) from the first lines, or None.

    The header is normally line 1; scan a small prefix to be tolerant of ordering.
    """
    for obj in iter_jsonl_objects(_header_lines(stream)):
        if obj.get("type") == "session_meta" and isinstance(obj.get("payload"), dict):
            return obj["payload"]
    return None


def _actors(meta: dict[str, Any], config: Config) -> tuple[str, str | None] | None:
    """A delegated thread must never fall back to main-session authority."""
    source = meta.get("source")
    thread = meta.get("thread_source")
    if thread in ("guardian_review", "review") or source in ("guardian_review", "review"):
        reject_capture("codex", "internal_review")
        return None
    if ((source is not None and not isinstance(source, (str, dict)))
            or (isinstance(source, str) and not valid_actor_id(source))
            or (thread is not None and not valid_actor_id(thread))):
        reject_capture("codex", "invalid_source")
        return None

    worker = meta.get("id")
    if not valid_actor_id(worker):
        reject_capture("codex", "missing_or_invalid_actor")
        return None
    # Ordinary CLI rollouts may lack source altogether. A subagent hint
    # alone is insufficient to prove the parent, even with a session_id.
    if not isinstance(source, dict):
        if (thread == "subagent" or source == "subagent"
                or any(meta.get(k) is not None for k in (
                    "parent_thread_id", "agent_role", "agent_nickname", "agent_id", "subagent",
                )) or meta.get("agent_path") not in (None, "/root")):
            reject_capture("codex", "missing_spawn")
            return None
        return worker, None

    child = source.get("subagent")
    spawn = child.get("thread_spawn") if isinstance(child, dict) else None
    if not isinstance(spawn, dict) or set(source) != {"subagent"} or set(child) != {"thread_spawn"}:
        reject_capture("codex", "invalid_spawn")
        return None
    if not config.capture_subagents:
        reject_capture("codex", "subagents_disabled")
        return None
    parent = spawn.get("parent_thread_id")
    if (not valid_actor_id(parent) or parent == worker
            or meta.get("parent_thread_id", parent) != parent):
        reject_capture("codex", "missing_or_invalid_parent")
        return None
    git = meta.get("git")
    if git is not None:
        if not isinstance(git, dict):
            reject_capture("codex", "invalid_revision")
            return None
        commit = git.get("commit_hash")
        if commit is not None and (not isinstance(commit, str) or not re.fullmatch("[a-fA-F0-9]{1,64}", commit)):
            reject_capture("codex", "invalid_revision")
            return None
    return worker, parent


def _worker_changes_revision(payload: dict[str, Any]) -> bool:
    """The session header cannot identify the revision after a Git mutation."""
    from cognikernel.integration.swarm import _codex_command, git_revision_change

    if payload.get("type") == "function_call" and payload.get("name") == "exec_command":
        arguments = payload.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                return False
        command = arguments.get("cmd") if isinstance(arguments, dict) else None
    elif payload.get("type") == "custom_tool_call" and payload.get("name") == "exec":
        # Decode the literal Desktop invocation first so quoted paths are
        # recognized. For other orchestration, inspect the recorded input too.
        if git_revision_change(_codex_command(payload, None)):
            return True
        command = payload.get("input")
    else:
        return False
    return git_revision_change(command)


def _single_scope(text: str, header: dict[str, Any], cwd: str, *, worker: bool = False) -> bool:
    """Reject stitched rollouts, changed headers and turns from another checkout."""
    seen = False
    for entry in iter_jsonl_objects(text.splitlines()):
        payload = entry.get("payload")
        if entry.get("type") == "session_meta":
            if seen or payload != header:
                return False
            seen = True
        elif entry.get("type") == "turn_context":
            if not isinstance(payload, dict):
                return False
            turn_cwd = payload.get("cwd", cwd)
            if not _valid_cwd(turn_cwd) or not project_paths_equivalent(turn_cwd, cwd):
                return False
        elif (worker and entry.get("type") == "response_item" and isinstance(payload, dict)
              and _worker_changes_revision(payload)):
            # There is no trusted per-call HEAD in the rollout. Do not assign
            # new evidence to the session's earlier revision, even if it later
            # returns to that revision. An already captured prefix stays valid.
            return False
    return seen


def _valid_cwd(value: object) -> bool:
    if not isinstance(value, str) or not value.isprintable() or value.strip() != value:
        return False
    return value.startswith("/") or PureWindowsPath(value).is_absolute()


def sync_codex_rollouts(
    project_path: str | Path,
    config: Config | None = None,
    *,
    scan_window_days: int | None = None,
    spawn_worker: bool = False,
) -> dict[str, Any]:
    """Capture Codex rollouts belonging to *project_path* into its store.

    Returns {"scanned", "matched", "captured", "jobs", "enabled"}. Fail-open:
    any error is swallowed (logged) and reflected as a partial/zero result.
    """
    stats: dict[str, Any] = {"scanned": 0, "matched": 0, "captured": 0, "jobs": 0, "enabled": True}
    try:
        config = config or Config.load(project_path=project_scope_paths(project_path)[0])
        if not config.codex_sync_enabled:
            stats["enabled"] = False
            return stats

        root = codex_sessions_root(config)
        if not root.is_dir():
            return stats
        sessions = root.resolve(strict=True)
        if sessions != root.parent.resolve(strict=True) / "sessions":
            reject_capture("codex", "invalid_sessions_root")
            return stats

        window_days = scan_window_days if scan_window_days is not None else config.codex_scan_window_days
        cutoff = time.time() - window_days * 86400 if window_days and window_days > 0 else 0.0
        target = resolve_project(project_path, config)
        matches_by_cwd: dict[tuple[str, bool], bool] = {}

        # Imported lazily: session_capture lives in the integration layer alongside
        # us, but keeping the import local avoids a heavy import at module load.
        from cognikernel.integration.session import session_capture

        for rollout in sorted(root.rglob("rollout-*.jsonl")):
            try:
                path = rollout.resolve(strict=True)
                if not path.is_relative_to(sessions) or not path.is_file():
                    reject_capture("codex", "invalid_rollout_path")
                    continue
                if cutoff and path.stat().st_mtime < cutoff:
                    continue
                stats["scanned"] += 1
                # Header check on a bounded prefix; the full (possibly large)
                # rollout is read only once the cwd actually matches.
                with path.open(encoding="utf-8-sig") as f:
                    meta = _read_session_meta(f)
                    if not meta:
                        reject_capture("codex", "missing_header")
                        continue
                    cwd = meta.get("cwd")
                    if not _valid_cwd(cwd):
                        reject_capture("codex", "invalid_cwd")
                        continue
                    actors = _actors(meta, config)
                    if actors is None:
                        continue
                    session_id, parent = actors
                    key = (cwd, parent is not None)
                    if key not in matches_by_cwd:
                        matches_by_cwd[key] = codex_cwd_matches_project(
                            cwd, project_path, config, target, child=parent is not None,
                        )
                    if not matches_by_cwd[key]:
                        continue
                    # Reuse the open descriptor so replacing a path cannot
                    # transfer a matching header to an unrelated transcript.
                    if os.fstat(f.fileno()).st_size > MAX_TRANSCRIPT_BYTES:
                        reject_capture("codex", "transcript_too_large")
                        continue
                    f.seek(0)
                    text = f.read(MAX_TRANSCRIPT_BYTES + 1)
                    if f.tell() > MAX_TRANSCRIPT_BYTES:
                        reject_capture("codex", "transcript_too_large")
                        continue
                if not _single_scope(text, meta, cwd, worker=parent is not None):
                    reject_capture("codex", "mixed_scope")
                    continue
                git = meta.get("git")
                commit = git.get("commit_hash") if isinstance(git, dict) else None
                stats["matched"] += 1
                result = session_capture(
                    target.project_path,
                    session_id=session_id,
                    raw_jsonl=text,
                    config=config,
                    evidence_source_type="codex_rollout",
                    evidence_source_path=str(path),
                    resolved_project=target,
                    swarm_parent=parent,
                    swarm_cwd=cwd if parent else None,
                    head_sha=commit if isinstance(commit, str) and re.fullmatch("[a-fA-F0-9]{1,64}", commit) else None,
                )
                if result.get("job_id") is not None:
                    stats["captured"] += 1
                    stats["jobs"] += 1
            except Exception:  # one bad rollout must not abort the scan
                reject_capture("codex", "rollout_failed")
                continue

        if spawn_worker and stats["jobs"] > 0:
            _spawn_worker(project_scope_paths(project_path)[0])

        _log.info("codex_sync.done", extra=stats)
        return stats
    except Exception:
        reject_capture("codex", "scan_failed")
        return stats


def _spawn_worker(project_path: str | Path) -> None:
    """Best-effort detached worker drain (mirror of the capture command's spawn)."""
    try:
        import subprocess
        import sys

        subprocess.Popen(
            [sys.executable, "-m", "cognikernel", "process-jobs", str(project_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
        )
    except Exception:
        _log.warning("codex_sync.spawn_failed")
