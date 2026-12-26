"""MCP Resource renderers — CK-5: structured project memory as MCP Resources.

Each function renders one section of CogniKernel's event store as clean,
client-agnostic text suitable for any MCP client (Claude Code, Cursor, Copilot,
Codex, etc.) that can read resources. Unlike the injection block (a single dump
optimised for session-start), resources are queryable and typed individually —
a client can subscribe to 'constraints' without receiving threads or skeleton.

URI scheme:
  cognikernel://projects                        → the calling project (see list_projects)
  cognikernel://project/{project_id}/state      → full session-start block
  cognikernel://project/{project_id}/constraints → CONSTRAINT_HARD events
  cognikernel://project/{project_id}/decisions   → ranked DECISION events
  cognikernel://project/{project_id}/graveyard   → APPROACH_ABANDONED_DO_NOT_RETRY
  cognikernel://project/{project_id}/skeleton    → AST symbol graph
  cognikernel://project/{project_id}/threads     → THREAD_OPEN events

project_id = SHA-256(resolved_path)[:16] — the DB filename stem. Clients
discover the mapping via cognikernel://projects.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from cognikernel.config import Config
from cognikernel.integration.claim_delivery import read_claim_delivery
from cognikernel.integration.handoff import read_handoff
from cognikernel.integration.query import DeliveryFilter, annotate_reports
from cognikernel.storage.connection import get_query_connection, get_readonly_connection, resolve_project_id

_NOT_FOUND = "No CogniKernel data for this project. Run `cognikernel init <project_path>`."

# project_id = SHA-256(resolved_path)[:16] — exactly 16 lowercase hex chars.
_PROJECT_ID_RE = re.compile(r"[0-9a-f]{16}")


# ── helpers ───────────────────────────────────────────────────────────────────


def _db_path(project_id: str, config: Config) -> Path | None:
    """Validated DB path for a client-supplied project id, or None.

    `project_id` arrives from an MCP resource URI, so format-validate it BEFORE
    it becomes a filesystem path — otherwise `../` traverses out of projects_dir
    and run_migrations would write schema into an arbitrary existing .db file.
    """
    if not _PROJECT_ID_RE.fullmatch(project_id):
        return None
    db_path = config.projects_dir / f"{project_id}.db"
    return db_path if db_path.exists() else None


def _events(
    db_path: Path, config: Config, project_id: str, event_type: str,
    project_path: str | None, limit: int = 50,
) -> tuple[str, list[dict], bool]:
    """Read handoff status and the live section from the same SQLite snapshot."""
    with get_query_connection(db_path) as conn:
        conn.execute("BEGIN")
        notice = read_handoff(conn, project_id, config, check_projection=False).notice()
        scope = DeliveryFilter(read_claim_delivery(conn, project_id, project_path))
        # The constraints and graveyard headings assert binding policy. Never
        # promote a worker's proposal by placing it under those headings.
        policy = event_type in ("CONSTRAINT_HARD", "APPROACH_ABANDONED_DO_NOT_RETRY")
        reserve = len(scope.deliveries) if policy else len(scope.excluded_ids)
        rows = conn.execute(
            "SELECT id, payload, weight FROM events "
            "WHERE project_id=? AND event_type=? AND archived=0 AND superseded_by IS NULL "
            "ORDER BY weight DESC, id LIMIT ?",
            (project_id, event_type, limit + reserve),
        ).fetchall()
        if policy:
            scope.withheld.update(row["id"] for row in rows if row["id"] in scope.deliveries)
            rows = [row for row in rows if row["id"] not in scope.deliveries]
        visible = scope.visible([dict(row) for row in rows], limit)
        annotate_reports(conn, project_id, visible, scope)
        return scope.prefix(notice), visible, bool(scope.withheld)


def _fmt_event(row, idx: int, *, show_weight: bool = False) -> list[str]:
    payload = json.loads(row["payload"])
    desc = (payload.get("description") or "").strip()
    rationale = (payload.get("rationale") or "").strip()
    weight_tag = f" [weight: {row['weight']:.2f}]" if show_weight else ""
    lines = [f"{idx}. {desc}{weight_tag}{row.get('verification_label', '')}"]
    if rationale:
        lines.append(f"   Rationale: {rationale}")
    return lines


# ── project discovery ─────────────────────────────────────────────────────────


def list_projects(config: Config | None = None, current_path: str | None = None) -> str:
    """List only the calling project when scoped. Local callers may omit the path."""
    if current_path is not None:
        if not current_path.strip():
            return "[]"
        try:
            config = config or Config.load(project_path=current_path)
            current_id = resolve_project_id(current_path, config, read_only=True)
            db_path = _db_path(current_id, config)
        except (OSError, ValueError, RuntimeError):
            return "[]"
        if db_path is None:
            return "[]"
        db_files = [db_path]
    else:
        config = config or Config.load()
        db_files = sorted(config.projects_dir.glob("*.db"))

    projects: list[dict] = []
    for db_file in db_files:
        project_id = db_file.stem
        try:
            with get_readonly_connection(db_file) as conn:
                row = conn.execute(
                    "SELECT value FROM meta WHERE key='project_path'"
                ).fetchone()
                project_path = current_path or (row["value"] if row and row["value"] else None)
                name = Path(project_path).name if project_path else project_id
                event_count = conn.execute(
                    "SELECT COUNT(*) FROM events WHERE project_id=? AND archived=0 "
                    "AND superseded_by IS NULL", (project_id,),
                ).fetchone()[0]
            projects.append({
                "id": project_id,
                "path": project_path,
                "name": name,
                "active_events": event_count,
                "resources": {
                    "state":       f"cognikernel://project/{project_id}/state",
                    "constraints": f"cognikernel://project/{project_id}/constraints",
                    "decisions":   f"cognikernel://project/{project_id}/decisions",
                    "graveyard":   f"cognikernel://project/{project_id}/graveyard",
                    "skeleton":    f"cognikernel://project/{project_id}/skeleton",
                    "threads":     f"cognikernel://project/{project_id}/threads",
                },
            })
        except Exception:
            continue

    return json.dumps(projects, indent=2)


# ── section renderers ─────────────────────────────────────────────────────────


def render_constraints(project_id: str, config: Config | None = None, *, project_path: str | None = None) -> str:
    """CONSTRAINT_HARD events — decisions that must never be violated."""
    config = config or Config.load()
    db_path = _db_path(project_id, config)
    if db_path is None:
        return _NOT_FOUND
    try:
        prefix, rows, withheld = _events(db_path, config, project_id, "CONSTRAINT_HARD", project_path)
        if not rows:
            return prefix + ("No eligible hard constraints." if withheld else "No hard constraints established yet.")
        lines = ["### Hard constraints — never violate\n"]
        for i, row in enumerate(rows, 1):
            lines.extend(_fmt_event(row, i))
        return prefix + "\n".join(lines)
    except Exception as exc:
        return f"Error reading constraints: {exc}"


def render_decisions(project_id: str, config: Config | None = None, *, project_path: str | None = None) -> str:
    """DECISION events ranked by weight — key architectural choices."""
    config = config or Config.load()
    db_path = _db_path(project_id, config)
    if db_path is None:
        return _NOT_FOUND
    try:
        prefix, rows, withheld = _events(db_path, config, project_id, "DECISION", project_path, limit=20)
        if not rows:
            return prefix + ("No eligible decisions." if withheld else "No decisions recorded yet.")
        lines = ["### Key decisions (highest weight first)\n"]
        for i, row in enumerate(rows, 1):
            lines.extend(_fmt_event(row, i, show_weight=True))
        return prefix + "\n".join(lines)
    except Exception as exc:
        return f"Error reading decisions: {exc}"


def render_graveyard(project_id: str, config: Config | None = None, *, project_path: str | None = None) -> str:
    """APPROACH_ABANDONED_DO_NOT_RETRY — explicitly rejected, never revisit."""
    config = config or Config.load()
    db_path = _db_path(project_id, config)
    if db_path is None:
        return _NOT_FOUND
    try:
        prefix, rows, withheld = _events(db_path, config, project_id, "APPROACH_ABANDONED_DO_NOT_RETRY", project_path)
        if not rows:
            return prefix + ("No eligible rejected approaches." if withheld else "No rejected approaches recorded yet.")
        lines = ["### Rejected approaches — do not re-suggest\n"]
        for i, row in enumerate(rows, 1):
            lines.extend(_fmt_event(row, i))
        return prefix + "\n".join(lines)
    except Exception as exc:
        return f"Error reading graveyard: {exc}"


def render_threads(project_id: str, config: Config | None = None, *, project_path: str | None = None) -> str:
    """THREAD_OPEN events — active work items and open questions."""
    config = config or Config.load()
    db_path = _db_path(project_id, config)
    if db_path is None:
        return _NOT_FOUND
    try:
        prefix, rows, withheld = _events(db_path, config, project_id, "THREAD_OPEN", project_path, limit=10)
        if not rows:
            return prefix + ("No eligible open threads." if withheld else "No open threads.")
        lines = ["### Open work items\n"]
        for i, row in enumerate(rows, 1):
            payload = json.loads(row["payload"])
            desc = (payload.get("description") or "").strip()
            lines.append(f"{i}. {desc}{row.get('verification_label', '')}")
        return prefix + "\n".join(lines)
    except Exception as exc:
        return f"Error reading threads: {exc}"


def render_skeleton(
    project_id: str,
    config: Config | None = None,
    path_filter: str = "",
) -> str:
    """AST symbol graph — classes, functions, imports per file.

    `path_filter` (optional): case-insensitive substring matched against file
    paths. When given, only matching files render and both the token budget AND
    the per-file member caps (methods/classes/functions/imports) are lifted —
    the injection block's skeleton section is the budget-capped, cap-limited
    VIEW; this is the full-fidelity pull path for a specific file (down-sample
    at read, never at store). Used by the `skeleton` MCP tool / /ck-skeleton.
    """
    config = config or Config.load()
    db_path = _db_path(project_id, config)
    if db_path is None:
        return _NOT_FOUND
    try:
        with get_query_connection(db_path) as conn:
            from cognikernel.symbols.store import load_symbol_edges, load_symbol_nodes
            nodes = load_symbol_nodes(conn, project_id)
            edges = load_symbol_edges(conn, project_id)
        if not nodes:
            return "No codebase skeleton yet. Skeleton is built by the PostToolUse hook after each Write/Edit."

        from cognikernel.symbols.projection import Caps, DEFAULT_CAPS, compress_to_skeleton
        from cognikernel.symbols.render import render_skeleton_section

        budget = config.skeleton_budget
        caps = DEFAULT_CAPS
        if path_filter:
            needle = path_filter.lower().replace("\\", "/")
            keep = {n.path for n in nodes if needle in n.path.lower().replace("\\", "/")}
            if not keep:
                sample = ", ".join(sorted({n.path for n in nodes})[:15])
                return (f"No skeleton entry matches '{path_filter}'. "
                        f"Known files include: {sample}")
            nodes = [n for n in nodes if n.path in keep]
            edges = [e for e in edges if e.from_path in keep or e.to_path in keep]
            budget = 1_000_000  # full fidelity for an explicit file query
            caps = Caps.unlimited()

        entries = compress_to_skeleton(nodes, edges, budget_tokens=budget, caps=caps)
        return render_skeleton_section(entries) or "Skeleton is empty."
    except Exception as exc:
        return f"Error reading skeleton: {exc}"


def render_state(project_id: str, config: Config | None = None) -> str:
    """Full session-start injection block for the project."""
    config = config or Config.load()
    db_path = _db_path(project_id, config)
    if db_path is None:
        return _NOT_FOUND
    try:
        # Resolve project_path from meta so we can call the existing render_state.
        with get_query_connection(db_path) as conn:
            row = conn.execute(
                "SELECT value FROM meta WHERE key='project_path'"
            ).fetchone()
        project_path = row["value"] if row and row["value"] else None
        if not project_path:
            return "Project path not yet recorded. Run `cognikernel init <path>` to register."
        from cognikernel.integration.session import render_state as _render
        return _render(project_path, config=config)
    except Exception as exc:
        return f"Error rendering state: {exc}"


# ── dispatcher (used by mcp_server) ──────────────────────────────────────────


_SECTION_MAP = {
    "constraints": render_constraints,
    "decisions":   render_decisions,
    "graveyard":   render_graveyard,
    "threads":     render_threads,
    "skeleton":    render_skeleton,
    "state":       render_state,
}


def render_section(
    project_id: str, section: str, config: Config | None = None, *, project_path: str | None = None,
) -> str:
    fn = _SECTION_MAP.get(section)
    if fn is None:
        return f"Unknown section '{section}'. Valid: {', '.join(_SECTION_MAP)}"
    if section not in ("skeleton", "state"):
        return fn(project_id, config, project_path=project_path)
    return fn(project_id, config)
