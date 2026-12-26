"""Host capture boundaries. Rejection messages contain fixed codes only."""
from __future__ import annotations

import logging
import os
from dataclasses import replace
from pathlib import Path

from cognikernel.config import Config
from cognikernel.storage.connection import (
    ProjectResolution, project_paths_equivalent, project_scope_paths, resolve_project,
)

MAX_TRANSCRIPT_BYTES = 32 * 1024 * 1024
_log = logging.getLogger("cognikernel.capture")


def valid_actor_id(value: object) -> bool:
    return (
        isinstance(value, str) and 0 < len(value) <= 256 and value not in (".", "..")
        and value.isprintable() and not any(c.isspace() or c in "/\\:" for c in value)
    )


def reject_capture(host: str, reason: str) -> None:
    """Callers pass constant identifiers, never host data, paths or exception text."""
    _log.warning("capture.rejected host=%s reason=%s", host, reason)


def project_allowed(cwd: str | Path, *, bound: str | Path | None = None) -> bool:
    """A managed hook can operate only in the checkout it was registered for."""
    bound = bound or os.environ.get("COGNIKERNEL_PROJECT_PATH")
    if not bound:
        return True  # Older unbound hooks still require host transcript validation.
    try:
        root = Path(project_scope_paths(bound)[0])
        requested = Path(project_scope_paths(cwd)[0])
        if not root.is_dir() or not requested.is_relative_to(root):
            return False
        if requested == root:
            return True
        paths = tuple(map(Path, project_scope_paths(requested)))
        if root not in paths:
            return False
        if any((path / ".cognikernel" / "config.toml").is_file() for path in paths[:paths.index(root)]):
            return False
        config = Config.load(project_path=root)
        lookup = replace(config, project_identity=None) if config.project_identity else config
        candidate = resolve_project(requested, lookup, read_only=True)
        return candidate.project_path == str(root) or (
            config.project_identity is not None
            and not (lookup.projects_dir / f"{candidate.project_id}.db").is_file()
        )
    except (OSError, ValueError, RuntimeError):
        return False


def codex_cwd_matches_project(
    cwd: str,
    project_path: str | Path,
    config: Config,
    target: ProjectResolution,
    *,
    child: bool,
) -> bool:
    """Confirm recorded working directory and project settings authorize this rollout."""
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
                cwd_config.codex_sync_enabled
                and (not child or cwd_config.capture_subagents)
                and project_paths_equivalent(cwd_config.projects_dir, config.projects_dir)
                and resolve_project(cwd, cwd_config, read_only=True).project_id == target.project_id
            )
        if registered and owner == candidate.project_path:
            break

    if config.project_identity:
        # Global identity alone cannot authorize every unrelated checkout.
        return any(project_paths_equivalent(path, target.project_path) for path in paths)
    return candidate.project_id == target.project_id
