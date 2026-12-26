"""In-process hook entrypoints (CK-6a).

Single home for the logic behind CogniKernel's Claude Code hooks, so each can be
invoked two ways with *identical* behavior:
  - ``python -m cognikernel hook-<event>`` — path-portable; what ``cognikernel init`` writes.
  - the thin ``scripts/cognikernel_*_hook.py`` shims — back-compat for older settings.json.

Every entrypoint is FAIL-OPEN: read stdin, do the work, print the hook's stdout
protocol if any, swallow all exceptions so a hook never blocks Claude. Heavy
imports stay lazy (inside the functions) so the hot path — ``hook-pretool`` on
every Read — pays only for what it uses, never the extraction/symbol stack.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

_REINJECT_SOURCES = frozenset({"startup", "resume", "compact", "clear"})

# Fail-open is the contract (a hook must never block Claude), but a swallowed
# exception that leaves no trace is indistinguishable from "nothing happened" —
# the silence-reads-as-success failure mode (audit P3). Log the swallow at WARNING
# with the traceback so a degraded hook is greppable; never re-raise.
_log = logging.getLogger("cognikernel.hooks")


def _log_swallowed(hook: str, exc: BaseException) -> None:
    """Record a fail-open swallow without ever raising from the logger itself."""
    try:
        _log.warning("hook.%s_swallowed_error: %s", hook, exc, exc_info=True)
    except Exception:
        pass


# ── shared helpers ────────────────────────────────────────────────────────────


def _read_payload(strip_bom: bool = False) -> dict:
    try:
        if strip_bom:
            raw = sys.stdin.buffer.read().decode("utf-8-sig", errors="replace")
        else:
            raw = sys.stdin.read()
        return json.loads(raw) if raw.strip() else {}
    except Exception:
        return {}


def _find_project_root(file_path: Path) -> Path | None:
    """Walk up to 12 parents for a dir containing .claude/settings.json."""
    current = file_path.resolve().parent if file_path.is_absolute() else file_path.parent
    home = Path.home().resolve()
    for _ in range(12):
        if current == home:
            return None  # The global Claude settings do not own project memory.
        if (current / ".claude" / "settings.json").exists():
            return current
        parent = current.parent
        if parent == current:
            break
        current = parent
    return None


def _tool_scope(payload: dict, target: str = "", *, directory: bool = False) -> tuple[Path, Path] | None:
    """Resolve tool paths relative to the host cwd, never to a different store."""
    from dataclasses import replace
    from cognikernel.config import Config
    from cognikernel.storage.connection import resolve_project

    try:
        cwd = payload.get("cwd")
        if not isinstance(cwd, str) or not Path(cwd).is_absolute():
            return None
        cwd_path = Path(cwd).resolve()
        if not cwd_path.is_dir() or not isinstance(target, str):
            return None
        bound = os.environ.get("COGNIKERNEL_PROJECT_PATH")
        if bound:
            root = Path(bound).resolve()
        else:
            # An unbound legacy hook may be used by a standalone project with
            # a store but no Claude configuration in its checkout.
            local_config = Config.load(project_path=cwd_path)
            registered = resolve_project(cwd_path, local_config, read_only=True)
            if (local_config.projects_dir / f"{registered.project_id}.db").is_file():
                root = Path(registered.project_path).resolve()
            else:
                root = _find_project_root(cwd_path / "_") or cwd_path
        if not root.is_dir() or not cwd_path.is_relative_to(root):
            return None
        path = (cwd_path / target).resolve()
        if not path.is_relative_to(root):
            return None

        config = Config.load(project_path=root)
        lookup = replace(config, project_identity=None) if config.project_identity else config
        # Check both cwd and target, including non-Git projects and a new file's
        # existing or future parent directory. Nested registrations own their data.
        root_id = resolve_project(root, lookup, read_only=True).project_id
        for start in (cwd_path, path if directory or path.is_dir() else path.parent):
            for candidate in (start, *start.parents):
                if candidate == root:
                    break
                if not candidate.is_relative_to(root):
                    return None
                if ((candidate / ".git").exists()
                        or (candidate / ".cognikernel" / "config.toml").is_file()
                        or (candidate / ".claude" / "settings.json").is_file()):
                    return None
                if candidate.is_dir():
                    project = resolve_project(candidate, lookup, read_only=True)
                    if (project.project_id != root_id
                            and (lookup.projects_dir / f"{project.project_id}.db").is_file()):
                        return None
        return root, path
    except (OSError, ValueError, RuntimeError):
        return None


def _pretool(decision: str, *, reason: str | None = None, context: str | None = None) -> None:
    out: dict = {"hookEventName": "PreToolUse", "permissionDecision": decision}
    if reason is not None:
        out["permissionDecisionReason"] = reason
    if context is not None:
        out["additionalContext"] = context
    print(json.dumps({"hookSpecificOutput": out}))


_HOOK_TIMEOUT_S = 3.0  # per-prompt budget; fail-open on breach


def _injection_project(cwd: object) -> str | None:
    """Use the same project for SessionStart and later prompt handoffs."""
    from cognikernel.integration.capture_scope import project_allowed, reject_capture

    if not isinstance(cwd, str) or not cwd or not project_allowed(cwd):
        reject_capture("claude", "invalid_project")
        return None
    return os.environ.get("COGNIKERNEL_PROJECT_PATH") or cwd


# ── UserPromptSubmit — query-time injection (CK-1) ────────────────────────────


def user_prompt_submit_main() -> None:
    """Inject a short memory snippet alongside the user's prompt (CK-1).

    When enabled, forward any incomplete handoff notice even if no claims
    match. Otherwise an empty recall stays silent. The hook runs on every
    prompt, so readiness and retrieval share the same time budget.
    """
    import threading

    try:
        payload = _read_payload()
        prompt = payload.get("prompt", "")
        if not prompt:
            return
        cwd = _injection_project(payload.get("cwd"))
        if not cwd:
            return

        from cognikernel.config import Config
        config = Config.load(project_path=cwd)
        if not config.query_time_injection:
            return

        from cognikernel.integration.query import recall_for_prompt
        session_id = payload.get("session_id") or None
        # Hard budget (audit P1). A `with ThreadPoolExecutor()` block joins the
        # worker on exit (shutdown(wait=True)), AND the executor registers an
        # atexit handler that joins all worker threads at interpreter shutdown —
        # so even shutdown(wait=False) would not let the hook *process* exit while
        # a recall is stalled on a write lock (up to busy_timeout=30s). The 3s
        # result-timeout was therefore fiction. Use a daemon thread instead: it is
        # abandoned on timeout and never joined at exit, so the hook always returns
        # within budget. recall is read-only; the orphaned reader dies with the
        # process and any uncommitted CK-1 ledger write rolls back harmlessly.
        result: dict[str, str] = {"snippet": ""}

        def _recall() -> None:
            try:
                result["snippet"] = recall_for_prompt(
                    cwd, prompt, config=config, session_id=session_id
                ) or ""
            except Exception:
                result["snippet"] = ""

        worker = threading.Thread(target=_recall, daemon=True)
        worker.start()
        worker.join(timeout=_HOOK_TIMEOUT_S)
        snippet = result["snippet"]  # "" if the worker is still running (timed out)

        if not snippet:
            return  # silence — print nothing, exit 0

        print(json.dumps({
            "hookSpecificOutput": {
                "hookEventName": "UserPromptSubmit",
                "additionalContext": snippet,
            }
        }))
    except Exception as exc:
        _log_swallowed("user_prompt_submit", exc)  # never block the user


# ── SubagentStop — subagent memory capture (CK-4) ─────────────────────────────


def _claude_project_allowed(cwd: object) -> bool:
    from cognikernel.integration.capture_scope import project_allowed

    return (isinstance(cwd, str) and Path(cwd).is_absolute()
            and Path(cwd).is_dir() and project_allowed(cwd))


def _claude_transcript(payload: dict, project: Path, session: str, worker: str | None) -> tuple[Path, str] | None:
    """Check the exact host-supplied file once. Never search sibling project histories."""
    from cognikernel.integration.capture_scope import MAX_TRANSCRIPT_BYTES

    field = "agent_transcript_path" if worker else "transcript_path"
    supplied = payload.get(field)
    if not isinstance(supplied, str) or not Path(supplied).is_absolute():
        return None
    path = Path(supplied).resolve(strict=True)
    if not path.is_file() or path.stat().st_nlink != 1:
        return None
    if worker:
        if path.name not in (f"{worker}.jsonl", f"agent-{worker}.jsonl") or path.stem == session:
            return None
        parent = payload.get("transcript_path")
        if parent is not None and (not isinstance(parent, str) or not Path(parent).is_absolute()
                                   or Path(parent).resolve() == path):
            return None
    elif path.name != f"{session}.jsonl":
        return None

    # A host profile can contain unrelated workspaces. Validate the directory
    # layout and require corroborating project metadata inside that transcript.
    profile = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    projects = (profile / "projects").resolve()
    in_profile = path.is_relative_to(projects)
    if in_profile:
        parts = path.relative_to(projects).parts
        if worker:
            if len(parts) != 4 or parts[1:] != (session, "subagents", f"agent-{worker}.jsonl"):
                return None
            if parent is not None and Path(parent).resolve() != projects / parts[0] / f"{session}.jsonl":
                return None
        elif len(parts) != 2:
            return None
    elif not path.is_relative_to(project):
        return None

    with path.open("rb") as stream:
        data = stream.read(MAX_TRANSCRIPT_BYTES + 1)
    if len(data) > MAX_TRANSCRIPT_BYTES:
        return None
    # Preserve the newline normalization used by the original read_text
    # capture path so a retry of a Windows transcript keeps its digest.
    raw = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    saw_cwd = saw_message = False
    for line in raw.splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            return None
        if "cwd" in record:
            cwd = record["cwd"]
            if not isinstance(cwd, str) or not Path(cwd).is_absolute() or Path(cwd).resolve() != project:
                return None
            saw_cwd = True
        if any(record.get(key, session) != session for key in ("sessionId", "session_id", "parentSessionId")):
            return None
        if any(record.get(key, worker) != worker for key in ("agentId", "agent_id")):
            return None
        if "isSidechain" in record and record["isSidechain"] is not bool(worker):
            return None
        if worker and record.get("type") == "assistant" and isinstance(record.get("message"), dict):
            from cognikernel.integration.swarm import git_revision_change

            content = record["message"].get("content")
            if isinstance(content, list):
                for block in content:
                    if (isinstance(block, dict) and block.get("type") == "tool_use"
                            and block.get("name") == "Bash" and isinstance(block.get("input"), dict)
                            and git_revision_change(block["input"].get("command"))):
                        return None
        if record.get("type") in ("user", "assistant") and isinstance(record.get("message"), dict):
            saw_message = True
    if not saw_message or (in_profile and not saw_cwd):
        return None
    return path, raw


def subagent_stop_main() -> None:
    """Only a SubagentStop with a distinct child and parent can enqueue worker evidence."""
    from cognikernel.integration.capture_scope import reject_capture, valid_actor_id

    try:
        payload = _read_payload()
        cwd = payload.get("cwd")
        if not _claude_project_allowed(cwd):
            return reject_capture("claude", "invalid_project")
        from cognikernel.config import Config
        project = os.environ.get("COGNIKERNEL_PROJECT_PATH") or cwd
        config = Config.load(project_path=project)
        if not config.capture_subagents:
            return
        session = payload.get("session_id")
        worker = payload.get("agent_id")
        if (payload.get("hook_event_name", "SubagentStop") != "SubagentStop"
                or not valid_actor_id(session) or not valid_actor_id(worker) or session == worker):
            return reject_capture("claude", "invalid_worker_identity")
        child = _claude_transcript(payload, Path(cwd).resolve(), session, worker)
        if child is None:
            return reject_capture("claude", "invalid_worker_transcript")
        path, raw = child
        from cognikernel.integration.session import session_capture
        session_capture(project, worker, raw, config=config, evidence_source_type="jsonl_transcript",
                        evidence_source_path=str(path), swarm_parent=session, swarm_cwd=cwd)
    except Exception:
        # Exceptions from JSON parsing, paths or storage may contain private data.
        reject_capture("claude", "worker_capture_failed")


# ── PostToolUse:Grep — cache grep results (CK-3a) ─────────────────────────────


def posttool_grep_main() -> None:
    """Store Grep results in grep_cache (CK-3a).

    PostToolUse:Grep fires after the tool completes; we cache the result so the
    PreToolUse:Grep path can serve repeat identical searches from the DB. Enabled
    only when grep_cache_enabled = True. Never raises — fail-open.
    """
    payload = _read_payload(strip_bom=True)
    if payload.get("tool_name") != "Grep":
        return
    tool_input = payload.get("tool_input", {})
    pattern = tool_input.get("pattern", "")
    if not pattern:
        return
    path_filter = tool_input.get("path", "") or ""
    glob_filter = tool_input.get("glob", "") or ""
    result_text = payload.get("tool_response", "") or payload.get("tool_result", "") or ""
    if not isinstance(result_text, str):
        result_text = json.dumps(result_text)
    try:
        from cognikernel.config import Config
        from cognikernel.storage.connection import get_connection, get_db_path, resolve_project_id
        from cognikernel.storage.grep_cache import store_grep_result
        from cognikernel.storage.migrations import run_migrations

        # Project-aware load (M5): grep_cache_enabled is documented as a
        # per-project key; loading only the global file made the overlay dead.
        scope = _tool_scope(payload, path_filter, directory=True)
        if scope is None:
            return
        project_root, path = scope
        path_filter = path.relative_to(project_root).as_posix() if path != project_root else ""
        cfg = Config.load(project_path=project_root)
        if not cfg.grep_cache_enabled:
            return
        project_id = resolve_project_id(project_root, cfg)
        db_path = get_db_path(cfg, project_id)
        if not db_path.exists():
            return
        with get_connection(db_path) as conn:
            run_migrations(conn)
            store_grep_result(conn, project_id, pattern, path_filter, glob_filter, result_text)
    except Exception:
        pass


# ── SessionStart ──────────────────────────────────────────────────────────────


def session_start_main() -> None:
    from cognikernel.integration.capture_scope import reject_capture

    try:
        payload = _read_payload()
        if payload.get("source", "") not in _REINJECT_SOURCES:
            return
        cwd = _injection_project(payload.get("cwd"))
        if not cwd:
            return

        # Sprint L: the handoff boundary. Before building the block, capture any
        # Codex CLI sessions for this project so a Claude session opened after Codex
        # work carries those decisions. Enqueue-only (fast); extraction drains via
        # the Stop hook / MCP background drainer, and the block's pending-notice +
        # recall affordance cover anything not yet extracted. Fully fail-open.
        try:
            from cognikernel.integration.codex_sync import sync_codex_rollouts
            sync_codex_rollouts(cwd)
        except Exception:
            reject_capture("codex", "session_start_sync_failed")

        from cognikernel.integration.session_start import handle_session_start
        context = handle_session_start(cwd, session_id=payload.get("session_id") or None)
        if not context:
            return
        print(json.dumps({
            "hookSpecificOutput": {
                "hookEventName": "SessionStart",
                "additionalContext": context,
            }
        }))

        # Kick the embedding model load in the background — NEVER block session
        # start on the multi-minute cold download. Backfill any vector-less events
        # only when the model is already resident (is_ready) so this stays O(ms);
        # on a cold start the long-lived MCP server completes the download and a
        # later `cognikernel warm` / extraction backfills. recall / per-prompt injection
        # stay correct throughout via the deterministic lexical fallback.
        try:
            from cognikernel.embedding.model import is_ready, warm
            warm()
            if cwd and is_ready():
                from cognikernel.config import Config as _Cfg
                from cognikernel.embedding.backfill import backfill_embeddings
                from cognikernel.storage.connection import (
                    get_connection as _gc,
                    get_db_path as _gd,
                    resolve_project_id as _rpid,
                )
                from cognikernel.storage.migrations import run_migrations as _rm
                _cfg = _Cfg.load(project_path=cwd)
                _pid = _rpid(cwd, _cfg)
                _db = _gd(_cfg, _pid)
                if _db.exists():
                    with _gc(_db) as _conn:
                        _rm(_conn)
                        backfill_embeddings(_conn, _pid)
        except Exception:
            pass
    except Exception:
        reject_capture("claude", "session_start_failed")


# ── PreToolUse (Read gate + optional Grep cache) ──────────────────────────────


def pretool_main() -> None:
    try:
        payload = _read_payload(strip_bom=True)
    except Exception:
        _pretool("allow")
        return
    tool_name = payload.get("tool_name", "")
    if tool_name == "Read":
        _pretool_read(payload)
    elif tool_name == "Grep":
        _pretool_grep(payload)
    elif tool_name in ("Write", "Edit", "MultiEdit"):
        _pretool_edit(payload)
    else:
        _pretool("allow")


def _is_partial_read(tool_input: dict) -> bool:
    """True when a Read targets a slice (offset/limit), not the whole file.

    Partial reads are exempt from the gate AND from read-cache recording: the
    re-read denial's premise ("the content is in your context") does not hold
    for a slice, and a recorded slice would wrongly deny the later read of the
    rest of a large file.
    """
    return tool_input.get("offset") is not None or tool_input.get("limit") is not None


def _pretool_read(payload: dict) -> None:
    tool_input = payload.get("tool_input", {})
    file_path = tool_input.get("file_path", "")
    session_id = payload.get("session_id", "")
    if not file_path:
        _pretool("allow")
        return
    if _is_partial_read(tool_input):
        _pretool("allow")
        return
    try:
        from cognikernel.config import Config
        from cognikernel.integration.lookup import decide_pretool_read
        from cognikernel.storage.connection import get_connection, get_db_path, resolve_project_id
        from cognikernel.storage.migrations import run_migrations

        scope = _tool_scope(payload, file_path)
        if scope is None:
            _pretool("allow")
            return
        project_root, target = scope
        file_path = str(target)

        config = Config.load(project_path=project_root)
        project_id = resolve_project_id(str(project_root), config)
        db_path = get_db_path(config, project_id)
        if not db_path.exists():
            _pretool("allow")
            return

        retry_window_ms = config.deny_retry_window_seconds * 1000
        with get_connection(db_path) as conn:
            run_migrations(conn)
            decision = decide_pretool_read(
                conn,
                project_id=project_id,
                session_id=session_id or "__unknown__",
                file_path=file_path,
                project_path=str(project_root),
                policy=config.hook_policy,
                retry_window_ms=retry_window_ms,
            )

        if decision.is_deny:
            _pretool("deny", reason=decision.message)
        elif decision.outcome_hint == "body_needed_retry":
            _pretool("allow", context=(
                "[CogniKernel] body-needed retry granted — record this read in your "
                "context; the next attempt to re-read this file will be denied."
            ))
        else:
            _pretool("allow")
    except Exception:
        traceback.print_exc(file=sys.stderr)
        _pretool("allow")


def _edit_diff_text(tool_name: str, tool_input: dict) -> str:
    """The new code a Write/Edit/MultiEdit is about to write — the surface a
    prohibition would be violated on. Empty when nothing new is being written."""
    if tool_name == "Write":
        return tool_input.get("content", "") or ""
    if tool_name == "Edit":
        return tool_input.get("new_string", "") or ""
    if tool_name == "MultiEdit":
        edits = tool_input.get("edits", []) or []
        return "\n".join(
            e.get("new_string", "") for e in edits if isinstance(e, dict)
        )
    return ""


def _pretool_edit(payload: dict) -> None:
    """K2 — JIT bind at the action point. ALWAYS allows; on a prohibition match
    it attaches an advisory `additionalContext` reminding the agent of the prior
    decision. Fail-open: any error → plain allow, never a deny."""
    tool_name = payload.get("tool_name", "")
    tool_input = payload.get("tool_input", {}) or {}
    file_path = tool_input.get("file_path", "")
    session_id = payload.get("session_id", "")
    diff_text = _edit_diff_text(tool_name, tool_input)
    if not diff_text.strip():
        _pretool("allow")
        return
    try:
        from cognikernel.config import Config
        from cognikernel.integration.query import surface_prohibitions_for_edit

        scope = _tool_scope(payload, file_path)
        if scope is None:
            _pretool("allow")
            return
        project_root, target = scope
        file_path = str(target) if file_path else ""
        config = Config.load(project_path=project_root)
        context = surface_prohibitions_for_edit(
            str(project_root),
            diff_text,
            file_path=file_path,
            config=config,
            session_id=session_id or "__unknown__",
        )
        if context:
            _pretool("allow", context=context)
        else:
            _pretool("allow")
    except Exception:
        traceback.print_exc(file=sys.stderr)
        _pretool("allow")


def _pretool_grep(payload: dict) -> None:
    tool_input = payload.get("tool_input", {})
    cwd = payload.get("cwd", "")
    pattern = tool_input.get("pattern", "")
    if not pattern or not cwd:
        _pretool("allow")
        return
    path_filter = tool_input.get("path", "") or ""
    glob_filter = tool_input.get("glob", "") or ""
    try:
        from cognikernel.config import Config
        from cognikernel.storage.connection import get_connection, get_db_path, resolve_project_id
        from cognikernel.storage.grep_cache import lookup_grep_result
        from cognikernel.storage.migrations import run_migrations

        # Project-aware load (M5): must see the same overlay the PostToolUse
        # storage path sees, or the cache is written but never served.
        scope = _tool_scope(payload, path_filter, directory=True)
        if scope is None:
            _pretool("allow")
            return
        project_root, path = scope
        path_filter = path.relative_to(project_root).as_posix() if path != project_root else ""
        cfg = Config.load(project_path=project_root)
        if not cfg.grep_cache_enabled:
            _pretool("allow")
            return
        project_id = resolve_project_id(project_root, cfg)
        db_path = get_db_path(cfg, project_id)
        if not db_path.exists():
            _pretool("allow")
            return
        with get_connection(db_path) as conn:
            run_migrations(conn)
            cached = lookup_grep_result(conn, project_id, pattern, path_filter, glob_filter)
        if cached is not None:
            _pretool("deny", reason=(
                f"[CogniKernel grep-cache] Pattern `{pattern}` matched "
                f"{path_filter or '(all)'} — cached result:\n\n{cached}"
            ))
        else:
            _pretool("allow")
    except Exception:
        traceback.print_exc(file=sys.stderr)
        _pretool("allow")


# ── PostToolUse (Write/Edit/MultiEdit → symbol graph + write_session_cache) ───


def posttool_main() -> None:
    payload = _read_payload(strip_bom=True)
    tool_name = payload.get("tool_name", "")
    if tool_name not in ("Write", "Edit", "MultiEdit"):
        return
    tool_input = payload.get("tool_input", {})
    file_path = tool_input.get("file_path", "")
    session_id = payload.get("session_id", "")
    if not file_path:
        return
    scope = _tool_scope(payload, file_path)
    if scope is None:
        return
    project_path, abs_path = scope
    if not abs_path.exists():
        return
    try:
        from cognikernel.config import Config
        from cognikernel.extraction.git_augment import FileChange
        from cognikernel.storage.connection import get_connection, get_db_path, resolve_project_id
        from cognikernel.storage.migrations import run_migrations
        from cognikernel.symbols.extractor import build_symbol_update
        from cognikernel.symbols.store import apply_symbol_update

        config = Config.load(project_path=project_path)
        project_id = resolve_project_id(project_path, config)
        db_path = get_db_path(config, project_id)
        if not db_path.exists():
            return
        rel_path = str(abs_path.relative_to(Path(project_path).resolve())).replace("\\", "/")
        changed_files = [FileChange(path=rel_path, change_type="modified", lines_changed=0)]
        update = build_symbol_update(project_id, str(project_path), changed_files)
        with get_connection(db_path) as conn:
            run_migrations(conn)
            apply_symbol_update(
                conn, update,
                project_path=str(project_path),
                session_id=session_id,
                last_action=tool_name,
            )
            if session_id:
                from cognikernel.storage import write_cache as wc
                wc.record_write(conn, project_id, session_id, rel_path, action=tool_name)
            if config.grep_cache_enabled:
                from cognikernel.storage.grep_cache import invalidate_project_cache
                invalidate_project_cache(conn, project_id, changed_path=rel_path)
    except Exception as exc:
        _log_swallowed("posttool", exc)  # posttool hook must never block Claude


# ── PostToolUse (Read → read_session_cache) ───────────────────────────────────


def posttool_read_main() -> None:
    payload = _read_payload(strip_bom=True)
    if payload.get("tool_name") != "Read":
        return
    tool_input = payload.get("tool_input", {})
    file_path = tool_input.get("file_path", "")
    session_id = payload.get("session_id", "")
    if not file_path or not session_id:
        return
    if _is_partial_read(tool_input):
        return  # slices don't establish "this file is in context"
    try:
        from cognikernel.config import Config
        from cognikernel.integration.lookup import resolve_post_read_outcome
        from cognikernel.storage import read_cache as rc
        from cognikernel.storage.connection import get_connection, get_db_path, resolve_project_id
        from cognikernel.storage.migrations import run_migrations
        from cognikernel.utils.paths import canonicalize_path

        scope = _tool_scope(payload, file_path)
        if scope is None:
            return
        project_root, target = scope
        file_path = str(target)
        config = Config.load(project_path=project_root)
        project_id = resolve_project_id(str(project_root), config)
        db_path = get_db_path(config, project_id)
        if not db_path.exists():
            return
        canonical = canonicalize_path(file_path, str(project_root))
        if not canonical:
            return
        retry_window_ms = config.deny_retry_window_seconds * 1000
        with get_connection(db_path) as conn:
            run_migrations(conn)
            outcome = resolve_post_read_outcome(
                conn,
                project_id=project_id,
                session_id=session_id,
                canonical_path=canonical,
                retry_window_ms=retry_window_ms,
            )
            rc.record_read(conn, project_id, session_id, canonical, outcome=outcome)
    except Exception:
        traceback.print_exc(file=sys.stderr)


# ── Stop (session-end extraction) ─────────────────────────────────────────────


def _warn(msg: str) -> None:
    print(msg, file=sys.stderr)


def _capture_head_sha(project_dir: str) -> str:
    """`git rev-parse HEAD`, for events.captured_at_sha (T-103 / #13).

    Returns '' (never None, to match the other git_diff_content-style
    accumulators in stop_main) whenever there is no sha to anchor to — no
    work tree, or a repo with zero commits (`rev-parse HEAD` then fails with
    "ambiguous argument 'HEAD'"). Both are the ORDINARY, expected case and
    stay silent, exactly like the git-diff call beside this one: no sha is
    not a failure.

    An exception (git missing, a timeout, a permission error) is a genuine
    anomaly and DOES warn — a silently missing sha here must not read the
    same as "there was no commit" (DoD #4).
    """
    try:
        result = subprocess.run(
            ["git", "-C", project_dir, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
        return ""
    except Exception:
        _warn("cognikernel hook-stop: git rev-parse HEAD failed unexpectedly "
              "(captured_at_sha will be missing for this session)")
        return ""


def stop_main() -> None:
    from cognikernel.integration.capture_scope import reject_capture, valid_actor_id

    try:
        payload = _read_payload()
        session_id = payload.get("session_id")
        project_dir = payload.get("cwd")
        if not _claude_project_allowed(project_dir):
            return reject_capture("claude", "invalid_project")
        if (payload.get("hook_event_name", "Stop") != "Stop" or not valid_actor_id(session_id)
                or payload.get("agent_id") is not None or payload.get("agent_transcript_path") is not None):
            return reject_capture("claude", "invalid_parent_identity")
        project_path = Path(project_dir).resolve()
        transcript = _claude_transcript(payload, project_path, session_id, None)
        if transcript is None:
            return reject_capture("claude", "invalid_parent_transcript")
        jsonl_path, raw = transcript
    except Exception:
        return reject_capture("claude", "parent_capture_failed")

    git_diff_content = ""
    try:
        git_result = subprocess.run(
            ["git", "-C", project_dir, "diff", "HEAD~1..HEAD", "--stat", "-p"],
            capture_output=True, text=True, timeout=30,
        )
        if git_result.returncode == 0 and git_result.stdout.strip():
            git_diff_content = git_result.stdout
    except Exception:
        pass

    head_sha = _capture_head_sha(project_dir)

    # I4/I7c: capture only stores evidence and enqueues work. Extraction runs in
    # the long-lived MCP server's background drainer, which retains the ONNX
    # encoders between jobs; a Stop-hook drain would cold-load them on every turn.
    cmd = [
        sys.executable, "-m", "cognikernel", "capture",
        os.environ.get("COGNIKERNEL_PROJECT_PATH") or str(project_path),
        str(jsonl_path), "--stdin", "--session-id", session_id, "--no-spawn",
    ]
    if head_sha:
        cmd += ["--head-sha", head_sha]
    git_diff_file = None
    if git_diff_content:
        try:
            git_diff_file = tempfile.NamedTemporaryFile(
                mode="w", suffix=".diff", delete=False, encoding="utf-8"
            )
            git_diff_file.write(git_diff_content)
            git_diff_file.close()
            cmd += ["--git-diff", git_diff_file.name]
        except Exception:
            git_diff_file = None
    try:
        # Pass the validated snapshot. The host may append to or replace the
        # transcript before the bounded capture subprocess starts.
        result = subprocess.run(cmd, input=raw.encode("utf-8"), capture_output=True, timeout=15)
        if result.returncode != 0:
            reject_capture("claude", "parent_capture_failed")
    except subprocess.TimeoutExpired:
        reject_capture("claude", "parent_capture_timeout")
    except Exception:
        reject_capture("claude", "parent_capture_failed")
    finally:
        if git_diff_file is not None:
            try:
                Path(git_diff_file.name).unlink(missing_ok=True)
            except Exception:
                pass

    # No synchronous drain here: it would start a fresh process and cold-load
    # the extraction models. The long-lived MCP drainer processes queued work.
