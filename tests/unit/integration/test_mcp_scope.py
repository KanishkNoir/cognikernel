"""The MCP process owns one project. Caller-supplied paths and URIs only select it."""
import json
import os

import pytest

from cognikernel.config import Config
from cognikernel.integration import mcp_server as mcp
from cognikernel.integration.session import init_project
from cognikernel.model import Event
from cognikernel.storage.connection import get_connection, get_db_path
from cognikernel.storage.events import insert_event


def _project(path, marker):
    path.mkdir(exist_ok=True)
    cfg = Config.load(project_path=path)
    pid = init_project(path, config=cfg)
    with get_connection(get_db_path(cfg, pid)) as conn:
        insert_event(conn, Event(pid, "s", "DECISION", {"description": marker}, marker))
    return pid


def test_all_tools_and_resources_are_bound_to_one_store(tmp_path, monkeypatch):
    here, other = tmp_path / "here", tmp_path / "other"
    pid = _project(here, "Use SQLite for the local registry.")
    other_id = _project(other, "Private sibling marker.")
    monkeypatch.setenv("COGNIKERNEL_PROJECT_PATH", str(here))
    monkeypatch.chdir(other)

    projects = json.loads(mcp.projects_resource())
    assert [p["id"] for p in projects] == [pid]
    assert "SQLite" in mcp.get_session_state(str(here))
    assert "SQLite" in mcp.state_resource(pid)
    assert "SQLite" in mcp.decisions_resource(pid)
    for tool, args in [
        (mcp.get_session_state, ()), (mcp.recall, ("registry",)),
        (mcp.find_related, ("registry",)), (mcp.skeleton, ()),
    ]:
        with pytest.raises(PermissionError, match="Project access denied"):
            tool(str(other), *args)
    for section in ("state", "decisions", "constraints", "graveyard", "threads", "skeleton"):
        with pytest.raises(PermissionError, match="Project access denied"):
            getattr(mcp, f"{section}_resource")(other_id)

    monkeypatch.delenv("COGNIKERNEL_PROJECT_PATH")
    assert [p["id"] for p in json.loads(mcp.projects_resource())] == [other_id]
    monkeypatch.chdir(tmp_path)
    assert json.loads(mcp.projects_resource()) == []


def test_checkout_aliases_and_nested_boundaries(tmp_path, monkeypatch):
    root = tmp_path / "project"
    (root / ".git").mkdir(parents=True)
    # Register an independent subproject before its Git root is initialized.
    registered = root / "registered"
    _project(registered, "Separate project marker.")
    pid = _project(root, "Use SQLite for the local registry.")
    monkeypatch.setenv("COGNIKERNEL_PROJECT_PATH", str(root))
    with pytest.raises(PermissionError):
        mcp.get_session_state(str(registered))
    child = root / "src"
    child.mkdir()
    assert "SQLite" in mcp.get_session_state(str(child))
    if os.name == "nt":
        mounted = f"/mnt/{root.drive[0].lower()}/{root.as_posix()[3:]}"
        assert "SQLite" in mcp.get_session_state(mounted)
    (child / ".git").mkdir()
    with pytest.raises(PermissionError):
        mcp.get_session_state(str(child))
    assert "SQLite" in mcp.state_resource(pid)


def test_project_identity_cannot_authorize_another_checkout(tmp_path, monkeypatch):
    root, sibling = tmp_path / "here", tmp_path / "sibling"
    for checkout in (root, sibling):
        (checkout / ".cognikernel").mkdir(parents=True)
        (checkout / ".cognikernel/config.toml").write_text('project_identity="shared"\n')
    pid = _project(root, "Use SQLite for the local registry.")
    monkeypatch.setenv("COGNIKERNEL_PROJECT_PATH", str(root))
    assert [p["id"] for p in json.loads(mcp.projects_resource())] == [pid]
    with pytest.raises(PermissionError):
        mcp.recall(str(sibling), "registry")
    # A stale registration must not redirect an authorized resource read.
    with get_connection(get_db_path(Config.load(project_path=root), pid)) as conn:
        conn.execute("UPDATE meta SET value=? WHERE key='project_path'", (str(sibling),))
        conn.commit()
    assert str(sibling) not in json.loads(mcp.projects_resource())[0]["path"]
    assert root.name in mcp.state_resource(pid)
