"""Pull Codex CLI session memory into the shared store (Sprint L / L2).

Codex has no Stop-hook equivalent, but it records every session as a rollout JSONL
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

import logging
import os
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from typing import Any, TextIO

from cognikernel.config import Config
from cognikernel.extraction.jsonl_converter import iter_jsonl_objects
from cognikernel.storage.connection import (
    ProjectResolution,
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

        window_days = scan_window_days if scan_window_days is not None else config.codex_scan_window_days
        cutoff = time.time() - window_days * 86400 if window_days and window_days > 0 else 0.0
        target = resolve_project(project_path, config)
        matches_by_cwd: dict[str, bool] = {}

        # Imported lazily: session_capture lives in the integration layer alongside
        # us, but keeping the import local avoids a heavy import at module load.
        from cognikernel.integration.session import session_capture

        for rollout in sorted(root.rglob("rollout-*.jsonl")):
            try:
                if cutoff and rollout.stat().st_mtime < cutoff:
                    continue
                stats["scanned"] += 1
                # Header check on a bounded prefix; the full (possibly large)
                # rollout is read only once the cwd actually matches.
                with open(rollout, encoding="utf-8", errors="replace") as f:
                    meta = _read_session_meta(f)
                if not meta:
                    continue
                cwd = meta.get("cwd")
                if not isinstance(cwd, str) or not (cwd.startswith("/") or PureWindowsPath(cwd).is_absolute()):
                    continue
                if cwd not in matches_by_cwd:
                    matches_by_cwd[cwd] = _cwd_matches_project(cwd, project_path, config, target)
                if not matches_by_cwd[cwd]:
                    continue
                stats["matched"] += 1
                text = rollout.read_text(encoding="utf-8", errors="replace")
                session_id = str(meta.get("id") or rollout.stem)
                result = session_capture(
                    target.project_path,
                    session_id=session_id,
                    raw_jsonl=text,
                    config=config,
                    evidence_source_type="codex_rollout",
                    evidence_source_path=str(rollout),
                    resolved_project=target,
                )
                if result.get("job_id") is not None:
                    stats["captured"] += 1
                    stats["jobs"] += 1
            except Exception as exc:  # one bad rollout must not abort the scan
                _log.warning("codex_sync.rollout_failed", extra={"file": str(rollout), "error": repr(exc)})
                continue

        if spawn_worker and stats["jobs"] > 0:
            _spawn_worker(project_scope_paths(project_path)[0])

        _log.info("codex_sync.done", extra=stats)
        return stats
    except Exception as exc:
        _log.warning("codex_sync.failed", extra={"error": repr(exc)})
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
    except Exception as exc:
        _log.warning("codex_sync.spawn_failed", extra={"error": repr(exc)})


def _cwd_matches_project(
    cwd: str,
    project_path: str | Path,
    config: Config,
    target: ProjectResolution,
) -> bool:
    if project_paths_equivalent(cwd, project_path):
        return True

    paths = project_scope_paths(cwd)
    if not config.project_identity and not any(
        project_paths_equivalent(path, target.project_path) for path in paths
    ):
        return False

    # Use the target's store directory as the default lookup. A candidate
    # checkout can provide its own settings up to its nearest store or Git root.
    lookup_config = replace(config, project_identity=None) if config.project_identity else config
    candidate = resolve_project(cwd, lookup_config, read_only=True)
    registered = (lookup_config.projects_dir / f"{candidate.project_id}.db").is_file()
    for owner in paths:
        owner_path = Path(owner)
        if owner_path.is_absolute() and (owner_path / ".cognikernel" / "config.toml").is_file():
            cwd_config = Config.load(project_path=owner_path)
            return (
                project_paths_equivalent(cwd_config.projects_dir, config.projects_dir)
                and resolve_project(cwd, cwd_config, read_only=True).project_id == target.project_id
            )
        if registered and owner == candidate.project_path:
            break

    if config.project_identity:
        # A global explicit identity applies even when the checkout has no config.
        global_config = Config.load()
        return (
            project_paths_equivalent(global_config.projects_dir, config.projects_dir)
            and global_config.project_identity == config.project_identity
        )
    return candidate.project_id == target.project_id
