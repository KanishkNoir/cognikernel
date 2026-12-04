from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import stat
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from cognikernel.config import Config
from cognikernel.storage.migrations import (
    needs_store_setup,
    read_schema_version,
    require_supported_schema,
    run_migrations,
)

_log = logging.getLogger("cognikernel.storage")
_WSL_DRIVE_RE = re.compile(r"^/(?:mnt|cygdrive)/([A-Za-z])(?:/(.*))?$")
_WINDOWS_DRIVE_RE = re.compile(r"^([A-Za-z]):(?:/(.*))?$")

# Raw sqlite3.connect() must never be called outside this module.
# Writers go through get_connection(), which enforces PRAGMAs.


def hash_project_path(project_path: str | Path) -> str:
    """Return a stable 16-char hex identifier for a project root path."""
    normalized = str(Path(project_path).resolve())
    return hashlib.sha256(normalized.encode()).hexdigest()[:16]


def hash_project_identity(identity: str) -> str:
    """Return the DB id for an explicit logical project identity."""
    normalized = "identity:" + identity.strip()
    return hashlib.sha256(normalized.encode()).hexdigest()[:16]


def normalized_project_path_key(project_path: str | Path) -> str:
    """Return a path key for comparing OS aliases without changing DB ids.

    `hash_project_path` remains the legacy DB filename rule. This comparator is
    deliberately separate so existing databases keep their names while callers
    can still recognize that `C:/repo` and `/mnt/c/repo` refer to the same
    Windows-backed checkout.
    """
    raw = str(project_path).strip().replace("\\", "/")
    while "//" in raw:
        raw = raw.replace("//", "/")
    raw = raw.rstrip("/") or raw

    m = _WSL_DRIVE_RE.match(raw)
    if m:
        rest = (m.group(2) or "").strip("/")
        return f"{m.group(1).lower()}:/{rest}".casefold()

    m = _WINDOWS_DRIVE_RE.match(raw)
    if m:
        rest = (m.group(2) or "").strip("/")
        return f"{m.group(1).lower()}:/{rest}".casefold()

    try:
        return Path(raw).expanduser().resolve().as_posix()
    except Exception:
        return raw


def project_paths_equivalent(left: str | Path, right: str | Path) -> bool:
    """Best-effort equivalence for native and mounted views of one checkout."""
    return normalized_project_path_key(left) == normalized_project_path_key(right)


def project_root(project_path: str | Path) -> Path:
    """Find the nearest Git worktree root, falling back to the resolved path."""
    try:
        start = Path(project_path).resolve()
    except (OSError, RuntimeError):
        start = Path(project_path)
    return _git_root(start)


def _git_root(start: Path) -> Path:
    # Linked worktrees and submodules carry a .git file. Check the filesystem
    # each time so a long-running worker sees newly created nested repositories.
    try:
        for candidate in (start, *start.parents):
            if (candidate / ".git").exists():
                return candidate
    except OSError:
        _log.debug("project_root.walk_failed", exc_info=True)
    return start


@dataclass(frozen=True)
class ProjectResolution:
    project_id: str
    project_path: str


class AmbiguousProjectRegistration(ValueError):
    """Multiple stores claim a path and there is no direct filename match."""


def project_scope_paths(project_path: str | Path) -> tuple[str, ...]:
    """Return the checkout path and its ancestors through the nearest Git root.

    Translate drive aliases before walking so a rollout from a mounted view
    of the same checkout sees the same Git boundaries.
    """
    raw = str(project_path).replace("\\", "/")
    mount = _WSL_DRIVE_RE.fullmatch(raw.rstrip("/"))
    drive = _WINDOWS_DRIVE_RE.fullmatch(raw.rstrip("/"))
    if os.name == "nt" and mount:
        local = Path(f"{mount[1]}:/{mount[2] or ''}")
    elif os.name != "nt" and drive:
        roots = (Path("/mnt") / drive[1].lower(), Path("/cygdrive") / drive[1].lower())
        for root in roots:
            if root.is_dir():
                local = root / (drive[2] or "")
                break
        else:
            return (str(project_path),)  # No local tree to check for Git boundaries.
    else:
        local = Path(project_path)

    local = local.expanduser().resolve()
    git_root = _git_root(local)
    if git_root == local or git_root not in local.parents:
        return (str(local),)
    return tuple(str(path) for path in (local, *local.parents) if path.is_relative_to(git_root))


def resolve_project_id(
    project_path: str | Path, config: Config, *, read_only: bool = False,
) -> str:
    """Return the selected database ID for existing callers."""
    return resolve_project(project_path, config, read_only=read_only).project_id


def resolve_project(
    project_path: str | Path, config: Config, *, read_only: bool = False,
) -> ProjectResolution:
    """Select a store and the path it owns in one decision."""
    paths = project_scope_paths(project_path)
    if config.project_identity:
        return ProjectResolution(hash_project_identity(config.project_identity), paths[0])

    # A registered subproject takes priority within its checkout. Older
    # unregistered subdirectory stores still defer to the established Git root.
    for candidate in paths:
        for project_id in _path_hashes(candidate):
            db_file = config.projects_dir / f"{project_id}.db"
            if not db_file.is_file():
                continue
            if candidate == paths[-1]:
                return ProjectResolution(project_id, candidate)
            try:
                registration = _read_registration(db_file)
            except (OSError, sqlite3.Error):
                continue
            if (
                registration is not None and registration.usable
                and project_paths_equivalent(candidate, registration.path)
            ):
                return ProjectResolution(project_id, candidate)

    # Keep reaching any store whose filename was derived from the original path,
    # even if old init versions recorded the wrong path in its metadata.
    legacy_id = hash_project_path(project_path)
    if (config.projects_dir / f"{legacy_id}.db").is_file():
        return ProjectResolution(legacy_id, paths[0])

    matches = _matching_registrations(paths, config, update_cache=not read_only)
    for candidate in paths:
        usable = [item for item in matches[normalized_project_path_key(candidate)] if item.usable]
        if len(usable) == 1:
            return ProjectResolution(usable[0].project_id, candidate)
        if len(usable) > 1:
            ids = ", ".join(item.project_id for item in usable)
            raise AmbiguousProjectRegistration(f"Multiple project stores register {candidate}: {ids}")

    # A Git root is only a redirect into an established store. New projects
    # keep the hash of the requested path.
    return ProjectResolution(_path_hashes(paths[0])[0], paths[0])


def project_registration_issues(project_path: str | Path, config: Config) -> list[str]:
    """Read relevant registrations for doctor without changing files or the index."""
    paths = project_scope_paths(project_path)
    matches = _matching_registrations(paths, config, update_cache=False, use_cache=False)
    identity_id = hash_project_identity(config.project_identity) if config.project_identity else None
    issues = []
    for candidate in paths:
        registrations = [
            item for item in matches[normalized_project_path_key(candidate)]
            if item.kind != "identity" and item.project_id != identity_id
        ]
        invalid = [item.project_id for item in registrations if not item.usable]
        if invalid:
            issues.append(
                f"Legacy metadata registers {candidate} under mismatched store IDs "
                f"({', '.join(invalid)}). Look up those stores by their original project paths."
            )
        usable = [item.project_id for item in registrations if item.usable]
        if len(usable) > 1:
            issues.append(f"Multiple project stores register {candidate} ({', '.join(usable)}).")
    return issues


def get_db_path(config: Config, project_id: str, *, create_parent: bool = True) -> Path:
    """Resolve a project store path and optionally create its parent directory."""
    projects_dir = config.projects_dir
    if create_parent:
        projects_dir.mkdir(parents=True, exist_ok=True)
    return projects_dir / f"{project_id}.db"


def _path_hashes(path: str) -> tuple[str, ...]:
    """Represent the native filename hash and known drive views of the same path."""
    variants = [path]
    raw = path.replace("\\", "/").rstrip("/")
    drive = _WINDOWS_DRIVE_RE.fullmatch(raw) or _WSL_DRIVE_RE.fullmatch(raw)
    if drive:
        letter, tail = drive[1], drive[2] or ""
        variants.extend((
            str(PureWindowsPath(f"{letter.upper()}:/{tail}")),
            f"/mnt/{letter.lower()}/{tail}".rstrip("/"),
            f"/cygdrive/{letter.lower()}/{tail}".rstrip("/"),
        ))
    return tuple(dict.fromkeys(hashlib.sha256(item.encode()).hexdigest()[:16] for item in variants))


@dataclass(frozen=True)
class _ProjectRegistration:
    project_id: str
    path: str
    kind: str

    @property
    def usable(self) -> bool:
        if self.kind == "identity":
            return False
        # Legacy init could write a parent path into a subdirectory's DB. A
        # generated ID must agree with its registration before it can alias.
        # Keep explicitly named legacy stores supported by the old resolver.
        return (
            self.kind == "path"
            or re.fullmatch(r"[0-9a-f]{16}", self.project_id) is None
            or self.project_id in _path_hashes(self.path)
        )


def _read_registration(db_file: Path) -> _ProjectRegistration | None:
    with get_readonly_connection(db_file, timeout=1.0) as conn:
        values = dict(conn.execute(
            "SELECT key, value FROM meta WHERE key IN ('project_path', 'project_registration')"
        ))
    registered_path = values.get("project_path")
    kind = values.get("project_registration")
    if isinstance(registered_path, str) and registered_path:
        return _ProjectRegistration(db_file.stem, registered_path, kind if isinstance(kind, str) else "")
    return None


def _matching_registrations(
    paths: tuple[str, ...], config: Config, *, update_cache: bool, use_cache: bool = True,
) -> dict[str, list[_ProjectRegistration]]:
    """Find registered aliases without opening every store on each call."""
    matches: dict[str, list[_ProjectRegistration]] = {normalized_project_path_key(path): [] for path in paths}
    index_path = config.projects_dir / "_path_keys.json"
    index = {}
    if use_cache:
        try:
            cached_index = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(cached_index, dict):
                index = cached_index
        except (OSError, ValueError):
            pass

    dirty = False
    for db_file in sorted(config.projects_dir.glob("*.db")):
        try:
            db_stat = db_file.stat()
            fingerprint = [db_stat.st_ino, db_stat.st_mtime_ns, db_stat.st_size]
            wal = db_file.with_name(db_file.name + "-wal")
            try:
                wal_stat = wal.stat()
                fingerprint.extend((wal_stat.st_ino, wal_stat.st_mtime_ns, wal_stat.st_size))
            except FileNotFoundError:
                pass
        except OSError:
            continue

        cached = index.get(db_file.name)
        if not isinstance(cached, dict) or cached.get("fingerprint") != fingerprint:
            try:
                found = _read_registration(db_file)
            except (OSError, sqlite3.Error):
                _log.debug("project_registration.unreadable: %s", db_file)
                continue
            cached = {
                "fingerprint": fingerprint,
                "path": found.path if found else "",
                "kind": found.kind if found else "",
            }
            index[db_file.name] = cached
            dirty = True
        registered_path = cached.get("path")
        if isinstance(registered_path, str) and registered_path:
            key = normalized_project_path_key(registered_path)
            if key in matches:
                matches[key].append(_ProjectRegistration(db_file.stem, registered_path, cached.get("kind", "")))

    if dirty and update_cache:
        try:
            index_path.write_text(json.dumps(index), encoding="utf-8")
        except OSError:
            pass  # advisory cache
    return matches


@contextmanager
def get_readonly_connection(
    db_path: Path, *, timeout: float = 30.0,
) -> Generator[sqlite3.Connection, None, None]:
    """Open an existing store without changing its journal mode or schema."""
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=timeout)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def get_query_connection(db_path: Path) -> Generator[sqlite3.Connection, None, None]:
    """Use a read-only connection for an initialized store and prepare older stores on demand."""
    with get_readonly_connection(db_path) as reader:
        if not needs_store_setup(reader):
            yield reader
            return

    with get_connection(db_path) as writer:
        run_migrations(writer)
        yield writer


@contextmanager
def get_connection(db_path: Path) -> Generator[sqlite3.Connection, None, None]:
    """Open a SQLite connection with required PRAGMAs applied.

    Use as a context manager; connection is closed on exit.
    V1 opens/closes per call. Upgrade to a pool if profiling shows contention.
    """
    # Check using SQLite's read-only mode so a rejected open cannot checkpoint
    # the newer store's WAL or change its journal mode.
    if db_path.exists():
        with get_readonly_connection(db_path) as reader:
            require_supported_schema(read_schema_version(reader))

    _warn_if_wal_large(db_path)
    conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        require_supported_schema(read_schema_version(conn))
        _apply_pragmas(conn)
        _set_db_permissions(db_path)
        yield conn
    finally:
        conn.close()


# ── internals ────────────────────────────────────────────────────────────────

def _apply_pragmas(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA busy_timeout = 30000")  # must be first — protects WAL switch
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA wal_autocheckpoint = 1000")
    conn.execute("PRAGMA temp_store = MEMORY")
    conn.execute("PRAGMA mmap_size = 268435456")
    conn.execute("PRAGMA cache_size = -64000")
    conn.execute("PRAGMA foreign_keys = ON")


def _set_db_permissions(db_path: Path) -> None:
    if not db_path.exists():
        return
    try:
        os.chmod(db_path, stat.S_IRUSR | stat.S_IWUSR)  # 0o600
    except OSError:
        pass  # Windows does not fully support POSIX permissions


def _warn_if_wal_large(
    db_path: Path,
    threshold_bytes: int = 100 * 1024 * 1024,
) -> None:
    wal_path = Path(str(db_path) + "-wal")
    if not wal_path.exists():
        return
    size = wal_path.stat().st_size
    if size > threshold_bytes:
        _log.warning(
            "WAL file exceeds 100 MB — a long-running read transaction may be "
            "blocking checkpoints",
            extra={"db_path": str(db_path), "wal_size_bytes": size},
        )
