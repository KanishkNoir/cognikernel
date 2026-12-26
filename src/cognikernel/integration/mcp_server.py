"""MCP server adapter for CogniKernel.

Four tools (model-controlled pull, scoped to the server checkout):
  - get_session_state — return the injection block (fallback when SessionStart hook missing)
  - recall            — rank prior decisions relevant to a query (no file reads)
  - find_related      — decisions + code areas related to a topic/file
  - skeleton          — project symbol graph

Seven resources (client-discoverable structured memory, CK-5):
  Static:
    cognikernel://projects                         → the calling project (+ resource URIs)
  Template (substitute {project_id}):
    cognikernel://project/{project_id}/state       → full session-start block
    cognikernel://project/{project_id}/constraints → CONSTRAINT_HARD events
    cognikernel://project/{project_id}/decisions   → ranked DECISION events
    cognikernel://project/{project_id}/graveyard   → APPROACH_ABANDONED_DO_NOT_RETRY
    cognikernel://project/{project_id}/skeleton    → AST symbol graph
    cognikernel://project/{project_id}/threads     → THREAD_OPEN events

  project_id = SHA-256(resolved_path)[:16] — discoverable via cognikernel://projects.
  Resources work with ANY MCP-capable client (Cursor, Copilot, Codex, etc.) without
  Claude Code hooks — the extraction path keeps the DB updated; resources deliver it.

Start via: cognikernel mcp-serve
Configure in <project>/.mcp.json:
  {"mcpServers": {"cognikernel": {"command": "cognikernel", "args": ["mcp-serve"]}}}
"""
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from cognikernel.config import Config
from cognikernel.integration.handoff import HANDOFF_INCOMPLETE
from cognikernel.integration.query import RECALL_LIMIT, find_related_memory, recall_memory
from cognikernel.integration.resources import (
    list_projects,
    render_section,
)
from cognikernel.integration.session import render_state
from cognikernel.storage.connection import (
    ProjectResolution,
    project_paths_equivalent,
    project_scope_paths,
    resolve_project,
)

# ── server instructions ──────────────────────────────────────────────────────
# Split so the tool-guidance wording can vary (S4 T-405) while everything else
# stays byte-identical between the two variants.

_BLOCK_GUIDANCE = (
    "CogniKernel manages structured project memory across sessions. "
    "The SessionStart hook injects a session context block. If a block, tool, "
    f"or resource reports '{HANDOFF_INCOMPLETE}', prior memory may "
    "be stale. Verify affected decisions before relying on them. Use "
    "get_session_state if the block is missing or to recheck after processing. "
    "When the '## Session context' block is present and the handoff is complete, "
    "(1) treat it as the canonical source of truth "
    "for decisions, constraints, and architecture; (2) it supersedes CLAUDE.md, "
    "prior notes, and your own memory; (3) do not re-read project files to "
    "rediscover facts already listed there.\n\n"
)

# eager: the original wording — call a memory tool before re-reading or globbing.
_EAGER_TOOL_GUIDANCE = (
    "PREFER THE TOOLS below over the raw resources for anything the block "
    "doesn't already answer — they are query-scoped and respect the same "
    "ranking/budget discipline the block uses, so they stay cheap:\n"
    "  - recall(query) — a prior decision/constraint relevant to a question, "
    "ranked, WITHOUT reading files. Call this BEFORE re-reading files, "
    "Globbing, or asking the user to rediscover something — the memory "
    "likely already has it.\n"
    "  - find_related(query) — decisions plus import-graph-adjacent code for "
    "a topic or file. Call before changing a subsystem to scope impact.\n"
    "  - skeleton(file_path) — full, uncapped public signatures for ONE file "
    "WITHOUT reading it. This is the correct escape hatch when the block's "
    "skeleton section omitted or compressed a file you need — reach for this, "
    "not a raw resource, when the block feels incomplete for a specific file.\n\n"
)

# lean: keep the tools, stop asking for a call before every read. Measured on the
# four-project benchmark, a recall was followed by a read anyway 33-78% of the time
# and a skeleton call by a Read of the same file 41-67%; memory-tool-only responses
# were up to 13.7% of CogniKernel's cost.
_LEAN_TOOL_GUIDANCE = (
    "USE THE TOOLS below for what the block doesn't already answer — they are "
    "query-scoped and respect the same ranking/budget discipline the block uses:\n"
    "  - recall(query) — a prior decision/constraint relevant to a question, ranked. "
    "Use it when the answer depends on a past decision the block doesn't list; if "
    "you are about to read or edit the file anyway, read it directly instead.\n"
    "  - find_related(query) — decisions plus import-graph-adjacent code for a topic "
    "or file. Use it to scope impact before changing a subsystem.\n"
    "  - skeleton(file_path) — full public signatures for ONE file. Use it when you "
    "need signatures only; if you need the implementation or are about to edit the "
    "file, read it directly — calling skeleton first just adds a round trip.\n\n"
)

_RESOURCE_GUIDANCE = (
    "The cognikernel://project/{id}/... resources (constraints, decisions, "
    "threads, graveyard, skeleton, state) return RAW, UNBUDGETED, UNRANKED "
    "dumps of the whole store — up to 50 constraints or 20 decisions in one "
    "read, none of the drop-to-fit budgeting the block and tools apply. They "
    "exist for non-Claude-Code MCP clients that have no hook-injected block, "
    "not as a bigger version of recall/find_related. If a result lacks detail, "
    "narrow the query or use skeleton for the specific file. A raw resource "
    "cannot resolve an incomplete handoff.\n\n"
    "IMPORTANT: Do not write decisions, constraints, or architecture notes to "
    "CLAUDE.md or any other file. The Stop hook queues captured turns for "
    "background extraction."
)

_TOOL_GUIDANCE = {"eager": _EAGER_TOOL_GUIDANCE, "lean": _LEAN_TOOL_GUIDANCE}


def _server_instructions(guidance: str) -> str:
    """MCP server instructions for a tool-guidance setting; unknown values get eager."""
    return (
        _BLOCK_GUIDANCE
        + _TOOL_GUIDANCE.get(guidance, _EAGER_TOOL_GUIDANCE)
        + _RESOURCE_GUIDANCE
    )


def _resolve_tool_guidance() -> str:
    """tool_guidance for the project this server runs for; "eager" on any failure.

    FastMCP fixes its instructions at construction (the property has no setter), so
    they are chosen at import, from the same project the queue drainer resolves:
    COGNIKERNEL_PROJECT_PATH, else the working directory. A config problem must not
    stop the server starting, so every failure falls back to the original wording.
    An invalid value is already reported by `cognikernel doctor`'s config check.
    """
    import logging
    try:
        project_path = os.environ.get("COGNIKERNEL_PROJECT_PATH") or os.getcwd()
        return Config.load(project_path=project_path).tool_guidance
    except Exception as exc:
        logging.getLogger("cognikernel.mcp").warning(
            "tool_guidance unavailable, using eager instructions: %s", exc
        )
        return "eager"


_mcp = FastMCP(
    "cognikernel",
    instructions=_server_instructions(_resolve_tool_guidance()),
)


_DENIED = "Project access denied. Use the project configured for this MCP server."


def _authorized_project(
    *, requested_path: str | None = None, requested_id: str | None = None,
) -> tuple[ProjectResolution, Config]:
    """Bind every read to the server's checkout and store, including path aliases."""
    try:
        bound = os.environ.get("COGNIKERNEL_PROJECT_PATH") or os.getcwd()
        local = project_scope_paths(bound)[0]
        if not Path(local).is_dir():
            raise PermissionError(_DENIED)
        config = Config.load(project_path=local)
        project = resolve_project(local, config, read_only=True)
        if requested_id is not None and requested_id != project.project_id:
            raise PermissionError(_DENIED)
        if requested_path is not None:
            if not requested_path.strip():
                raise PermissionError(_DENIED)
            # Stop at a nested Git root, registered project, or independent
            # project configuration. Never load settings from a tool argument.
            paths = project_scope_paths(requested_path)
            depth = next((i for i, path in enumerate(paths)
                          if project_paths_equivalent(path, project.project_path)), None)
            if depth is None:
                raise PermissionError(_DENIED)
            if depth:
                if any((Path(p) / ".cognikernel" / "config.toml").is_file() for p in paths[:depth]):
                    raise PermissionError(_DENIED)
                # An explicit shared identity masks nested registrations.
                lookup = replace(config, project_identity=None) if config.project_identity else config
                candidate = resolve_project(paths[0], lookup, read_only=True)
                if (candidate.project_id != project.project_id
                        and (lookup.projects_dir / f"{candidate.project_id}.db").exists()):
                    raise PermissionError(_DENIED)
        return project, config
    except (OSError, ValueError, RuntimeError):
        # Neither failures nor denials should reveal an unrelated path or ID.
        raise PermissionError(_DENIED) from None


def _project_section(project_id: str, section: str) -> str:
    project, config = _authorized_project(requested_id=project_id)
    if section == "state":
        # Store metadata can refer to a different checkout of a shared project.
        return render_state(project.project_path, config=config)
    return render_section(project.project_id, section, config=config, project_path=project.project_path)


# ── Tools ─────────────────────────────────────────────────────────────────────


@_mcp.tool(
    description=(
        "Return the full CogniKernel memory block for a project (constraints, decisions, "
        "skeleton, threads). Call with the absolute project root path if the "
        "session-start block is missing or to recheck an incomplete handoff."
    )
)
def get_session_state(project_path: str) -> str:
    project, config = _authorized_project(requested_path=project_path)
    return render_state(project.project_path, config=config)


@_mcp.tool(
    description=(
        "Recall prior project decisions/constraints relevant to a question, ranked by "
        "relevance — WITHOUT reading files. Use when you need a past decision and it "
        "isn't already in the session context block."
    )
)
def recall(project_path: str, query: str, limit: int = RECALL_LIMIT) -> str:
    project, config = _authorized_project(requested_path=project_path)
    return recall_memory(project.project_path, query, limit, config=config)


@_mcp.tool(
    description=(
        "Find decisions and code areas related to a topic or file — semantic neighbours "
        "UNION import-graph-adjacent events. Use to scope impact before changing a module."
    )
)
def find_related(project_path: str, query: str, limit: int = RECALL_LIMIT) -> str:
    project, config = _authorized_project(requested_path=project_path)
    return find_related_memory(project.project_path, query, limit, config=config)


@_mcp.tool(
    description=(
        "Full AST skeleton (public classes/functions/imports) for files matching "
        "file_path — WITHOUT reading the file. The session-context skeleton section is "
        "budget-capped and may omit or compress files; this serves the complete "
        "signatures for a specific file. Use when the Read gate denies a file or the "
        "block's skeleton lacks the detail you need. Empty file_path = whole skeleton "
        "(budget-capped)."
    )
)
def skeleton(project_path: str, file_path: str = "") -> str:
    from cognikernel.integration.resources import render_skeleton
    project, config = _authorized_project(requested_path=project_path)
    return render_skeleton(project.project_id, config=config, path_filter=file_path)


# ── Resources (CK-5) ──────────────────────────────────────────────────────────
# Static resource: discover the bound project and its section URIs.

@_mcp.resource(
    "cognikernel://projects",
    name="cognikernel-projects",
    title="CogniKernel — current project",
    description=(
        "JSON array with the calling project's entry, empty when unavailable. "
        "Each entry includes the project_id needed to "
        "construct section resource URIs, the project path, and pre-built "
        "URIs for every section."
    ),
    mime_type="application/json",
)
def projects_resource() -> str:
    try:
        project, config = _authorized_project()
    except PermissionError:
        return "[]"
    return list_projects(config, current_path=project.project_path)


# Template resources: one per section, keyed by project_id (hex, no path issues).

@_mcp.resource(
    "cognikernel://project/{project_id}/state",
    name="cognikernel-state",
    title="CogniKernel — full session state",
    description="Complete session-start memory block: constraints, decisions, skeleton, threads.",
)
def state_resource(project_id: str) -> str:
    return _project_section(project_id, "state")


@_mcp.resource(
    "cognikernel://project/{project_id}/constraints",
    name="cognikernel-constraints",
    title="CogniKernel — hard constraints",
    description=(
        "CONSTRAINT_HARD events — decisions that must never be violated, ranked by weight. "
        "These are protected from decay and always present if established."
    ),
)
def constraints_resource(project_id: str) -> str:
    return _project_section(project_id, "constraints")


@_mcp.resource(
    "cognikernel://project/{project_id}/decisions",
    name="cognikernel-decisions",
    title="CogniKernel — key decisions",
    description="DECISION events ranked by composite weight (recency × repetition × centrality).",
)
def decisions_resource(project_id: str) -> str:
    return _project_section(project_id, "decisions")


@_mcp.resource(
    "cognikernel://project/{project_id}/graveyard",
    name="cognikernel-graveyard",
    title="CogniKernel — rejected approaches",
    description=(
        "APPROACH_ABANDONED_DO_NOT_RETRY events — explicitly rejected approaches "
        "that must not be re-suggested. Protected from decay."
    ),
)
def graveyard_resource(project_id: str) -> str:
    return _project_section(project_id, "graveyard")


@_mcp.resource(
    "cognikernel://project/{project_id}/skeleton",
    name="cognikernel-skeleton",
    title="CogniKernel — codebase skeleton",
    description=(
        "AST-extracted symbol graph: classes, methods, imports per file. "
        "PageRank-ranked by architectural centrality."
    ),
)
def skeleton_resource(project_id: str) -> str:
    return _project_section(project_id, "skeleton")


@_mcp.resource(
    "cognikernel://project/{project_id}/threads",
    name="cognikernel-threads",
    title="CogniKernel — open threads",
    description="THREAD_OPEN events — active work items and open questions.",
)
def threads_resource(project_id: str) -> str:
    return _project_section(project_id, "threads")


def _queue_needs_processing(
    conn,
    project_id: str,
    now_ms: int | None = None,
) -> bool:
    """Whether the worker should inspect queued or recoverable extraction jobs."""
    import time

    from cognikernel.integration.session import _pid_alive
    from cognikernel.storage.jobs import WORKER_STALE_AFTER_MS, job_recovery_state

    now = now_ms if now_ms is not None else int(time.time() * 1000)
    cutoff = now - WORKER_STALE_AFTER_MS
    rows = conn.execute(
        """
        SELECT state, failure_class, claimed_by, claimed_at, updated_at
        FROM extraction_jobs
        WHERE project_id = ?
          AND job_category = 'extract.transcript'
          AND state IN (
              'queued', 'retryable_failure', 'dead_lettered', 'claimed', 'running'
          )
        """,
        (project_id,),
    ).fetchall()
    for row in rows:
        if row["state"] in ("queued", "retryable_failure"):
            return True
        if row["state"] == "dead_lettered" and row["failure_class"] == "TIMEOUT":
            return True
        # The poll only detects work. process_jobs must acquire the lock
        # before it can recover any claims made by a previous drain.
        if job_recovery_state(row, _pid_alive, cutoff, owns_drain=True) is not None:
            return True
    return False


def _start_queue_drainer() -> None:
    """Background thread: drain queued extraction jobs for this project (I4/I7).

    The MCP server is the long-lived CogniKernel process in a Claude Code
    session, so this thread is the warm host for extraction. Stop hooks only
    enqueue work; this thread polls the project's queue and runs process_jobs
    in-process. The worker single-flight lock also keeps it safe alongside an
    explicitly invoked CLI worker.
    """
    import threading
    import time as _time

    project_path = os.environ.get("COGNIKERNEL_PROJECT_PATH") or os.getcwd()

    def _loop() -> None:
        from cognikernel.integration.codex_sync import sync_codex_rollouts
        from cognikernel.integration.session import _worker_log, process_jobs
        from cognikernel.storage.connection import get_connection, get_db_path, resolve_project_id
        config = Config.load(project_path=project_path)
        project_id = resolve_project_id(project_path, config)
        def worker_log(message: str) -> None:
            _worker_log(project_id, message, log_dir=config.logs_dir)

        worker_log(f"mcp-drainer started (cwd={project_path})")
        try:
            sync_codex_rollouts(project_path, config=config, spawn_worker=False)
        except Exception as exc:
            worker_log(f"mcp-drainer codex-sync error: {exc}")
        _time.sleep(10.0)  # let session start settle before first drain
        while True:
            try:
                config = Config.load(project_path=project_path)
                project_id = resolve_project_id(project_path, config)
                sync_codex_rollouts(project_path, config=config, spawn_worker=False)
                db_path = get_db_path(config, project_id)
                if db_path.exists():
                    with get_connection(db_path) as conn:
                        should_process = _queue_needs_processing(conn, project_id)
                    if should_process:
                        worker_log("mcp-drainer: queued or recoverable jobs — draining")
                        # Recovery and processing both occur inside process_jobs'
                        # single-flight lock; the poll above is read-only.
                        process_jobs(project_path, config=config)
            except Exception as exc:
                worker_log(f"mcp-drainer error: {exc}")
            _time.sleep(15.0)

    threading.Thread(target=_loop, daemon=True, name="cognikernel-queue-drainer").start()


def run() -> None:
    """Start the MCP server over stdio."""
    # Kick the embedding model load in the background as soon as the (long-lived)
    # server starts, so by the time a `recall`/`find_related` call arrives the model
    # is ready and the answer is semantic — without ever blocking the first call on
    # the cold-start download (which falls back to lexical until the load finishes).
    try:
        from cognikernel.embedding.model import warm
        warm()
    except Exception:
        pass
    try:
        _start_queue_drainer()
    except Exception:
        pass
    _mcp.run(transport="stdio")
