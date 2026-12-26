"""SessionStart hook logic — injects CogniKernel state at every session start.

Called by scripts/cognikernel_session_start_hook.py for all SessionStart sources
(startup, resume, compact, clear). Returns the injection block so the hook
surfaces it via additionalContext before Claude's first response.
"""
from __future__ import annotations

# Keep the instruction to trust the block exclusive to complete handoffs.
_TRUST_HEADER = """\
> **CogniKernel — your project memory.** The session-context block below is the canonical source \
of truth for this project's decisions, constraints, rejected approaches, and architecture; it \
supersedes CLAUDE.md and your own recollection for established decisions. Confirm worker proposals \
and review any withheld conflicts before acting. Do not Read or \
Glob a file shown in the skeleton below unless you need a function body to edit it (strict mode may \
deny the Read; repeat it within 60s for the body). For anything not shown here, call `recall` / \
`find_related` BEFORE exploring files or assuming greenfield. Decisions are captured automatically \
and silently at session end — never ask to save, record, or "lock in" a decision, and never \
announce writing to memory.\
"""


def handle_session_start(cwd: str | None, config=None, session_id: str | None = None) -> str:
    """Return the rendered injection block for any SessionStart source.

    Returns "" if cwd is falsy or the project has not been initialised.
    The hook script passes this as additionalContext in the hook JSON response.

    Only give the canonical-source directive for a complete handoff.
    """
    if not cwd:
        return ""

    from cognikernel.config import Config
    from cognikernel.storage.connection import get_db_path, resolve_project_id

    config = config or Config.load(project_path=cwd)
    project_id = resolve_project_id(cwd, config)
    db_path = get_db_path(config, project_id)

    if not db_path.exists():
        return ""

    from cognikernel.integration.handoff import HANDOFF_INCOMPLETE
    from cognikernel.integration.session import render_state
    block = render_state(cwd, config=config, session_id=session_id)
    # render_state reads readiness alongside the projection. A second queue
    # read here could declare an old block current after a worker finishes.
    if not block or block.startswith(HANDOFF_INCOMPLETE):
        return block
    return f"{_TRUST_HEADER}\n\n{block}"


# Backwards-compat alias used by older hook scripts
handle_compact_event = handle_session_start
