"""Tests for `cognikernel init` CLI handler — verifies C1 artifacts are written.

The CLI `init` is responsible for setting up a project so the hook chain works
end-to-end. C1 adds two new responsibilities:
  - Register PostToolUse:Read in .claude/settings.json
  - Write .cognikernel/config.toml with hook_policy=advisory (strict is opt-in)
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

from cognikernel.config import Config
from cognikernel.integration.cli import _cmd_init


@pytest.fixture
def init_args(tmp_path: Path) -> argparse.Namespace:
    """Build the argparse.Namespace _cmd_init expects."""
    project_path = tmp_path / "newproj"
    project_path.mkdir()
    return argparse.Namespace(project_path=str(project_path))


def test_init_registers_claude_hooks(
    init_args: argparse.Namespace, monkeypatch, tmp_path: Path,
) -> None:
    """Check the default hook registrations from one fresh initialization."""
    monkeypatch.setenv("COGNIKERNEL_DIR", str(tmp_path / "cognikernel_data"))

    _cmd_init(init_args)

    settings_path = Path(init_args.project_path) / ".claude" / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    matchers = {entry["matcher"] for entry in settings["hooks"]["PostToolUse"]}

    assert matchers == {"Write", "Edit", "MultiEdit", "Read", "Grep"}
    # CK-6a: path-portable `python -m cognikernel hook-posttool[-read]` (no abs script path).
    for entry in settings["hooks"]["PostToolUse"]:
        cmd = entry["hooks"][0]["command"]
        assert "-m cognikernel hook-posttool" in cmd
    stop = settings["hooks"]["Stop"][0]["hooks"][0]
    assert stop["timeout"] == 90
    assert "UserPromptSubmit" in settings["hooks"]
    assert any("hook-subagent-stop" in entry["hooks"][0]["command"]
               for entry in settings["hooks"]["SubagentStop"])
    for groups in settings["hooks"].values():
        for group in groups:
            for hook in group["hooks"]:
                assert shlex.split(hook["command"])[-2:] == [
                    "--project-root", Path(init_args.project_path).as_posix(),
                ]


def test_init_pretool_matcher_routes_read_and_write_edit(
    init_args: argparse.Namespace, monkeypatch, tmp_path: Path,
) -> None:
    """PreToolUse must route Read (C1 gate) AND Write/Edit/MultiEdit (K2 JIT
    prohibition surfacing) to hook-pretool — regression guard: the matcher was
    'Read'-only, which silently disabled K2 even though pretool_main dispatches
    those tools."""
    monkeypatch.setenv("COGNIKERNEL_DIR", str(tmp_path / "cognikernel_data"))
    _cmd_init(init_args)
    settings = json.loads(
        (Path(init_args.project_path) / ".claude" / "settings.json").read_text(encoding="utf-8")
    )
    entries = settings["hooks"]["PreToolUse"]
    matcher_blob = "|".join(e["matcher"] for e in entries)
    for tool in ("Read", "Write", "Edit", "MultiEdit"):
        assert tool in matcher_blob, f"PreToolUse does not route {tool} → hook-pretool"
    assert all("-m cognikernel hook-pretool" in e["hooks"][0]["command"] for e in entries)


def test_init_leaves_strict_first_read_denial_opt_in(
    init_args: argparse.Namespace, monkeypatch, tmp_path: Path,
) -> None:
    """Strict mode's first-read skeleton denial is opt-in, not the default.

    Measured on the four-project benchmark: 133 of 148 PreToolUse denials came
    from that gate, and 89% were retried within a few responses — each one bought
    an extra round-trip rather than a saved read. The same-session re-read denial
    (15 denials, never retried) also runs under advisory, so the default keeps the
    denial that works and drops the one that does not.
    """
    monkeypatch.setenv("COGNIKERNEL_DIR", str(tmp_path / "cognikernel_data"))

    _cmd_init(init_args)

    content = (Path(init_args.project_path) / ".cognikernel" / "config.toml").read_text(
        encoding="utf-8"
    )
    active = [ln.strip() for ln in content.splitlines() if ln.strip().startswith("hook_policy")]
    assert active == ['hook_policy = "advisory"']
    # The opt-in is documented in the file a user will actually open.
    assert '"strict"' in content


def test_config_load_picks_up_init_artifacts(
    init_args: argparse.Namespace, monkeypatch, tmp_path: Path,
) -> None:
    """End-to-end: after init, Config.load(project_path=...) reads advisory policy."""
    monkeypatch.setenv("COGNIKERNEL_DIR", str(tmp_path / "cognikernel_data"))

    _cmd_init(init_args)

    project = Path(init_args.project_path)
    config_text = (project / ".cognikernel" / "config.toml").read_text(encoding="utf-8")
    assert "query_time_injection = true" in config_text
    cfg = Config.load(project_path=project)
    assert cfg.hook_policy == "advisory"
    assert cfg.query_time_injection is True


def test_init_preserves_existing_settings_keys(
    init_args: argparse.Namespace, monkeypatch, tmp_path: Path,
) -> None:
    """If .claude/settings.json already has user-defined keys, they survive init."""
    monkeypatch.setenv("COGNIKERNEL_DIR", str(tmp_path / "cognikernel_data"))

    settings_dir = Path(init_args.project_path) / ".claude"
    settings_dir.mkdir(parents=True)
    settings_path = settings_dir / "settings.json"
    settings_path.write_text(
        json.dumps({"customUserKey": "should_survive"}, indent=2),
        encoding="utf-8",
    )

    _cmd_init(init_args)

    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    assert settings["customUserKey"] == "should_survive"
    # And the new artifacts are present too.
    assert "Read" in {e["matcher"] for e in settings["hooks"]["PostToolUse"]}


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_reinit_refreshes_previous_generated_memory_instructions(init_args, newline):
    project = Path(init_args.project_path)
    old_agents = """\
## Project memory (CogniKernel)

This project uses **CogniKernel** for cross-session, cross-platform memory shared with Claude Code.

At the **start of a session**: run `python -m cognikernel codex-sync .` to capture decisions from prior
Codex/Claude work, then use the cognikernel `get_session_state` MCP tool (project_path = the repo
root) as the canonical source of truth for this project's decisions, constraints, and rejected
approaches — it supersedes your own recollection. For targeted lookups use the `recall` /
`find_related` MCP tools before exploring files. Decisions are captured automatically; never
hand-maintain them in this or any file.
"""
    old_claude = """\
## Project memory

This project uses **CogniKernel** for structured cross-session memory. At the start of every
session a `## Session context` block is normally injected — **treat it as canonical: it supersedes
this file and your own recollection.** If that block is absent, call `get_session_state()` before
relying on memory or assuming the project is greenfield.

Decisions are captured automatically and silently at session end — never ask to save, record, or
"lock in" a decision, and never announce writing to memory. Do not hand-maintain decisions in this
or any file.
"""
    prefix = "# My instructions\n\nKeep this spacing.  \n\n".replace("\n", newline)
    suffix = "\n# Additional instructions\nMy unrelated CogniKernel notes.\n".replace("\n", newline)
    for name, old in (("AGENTS.md", old_agents), ("CLAUDE.md", old_claude)):
        (project / name).write_bytes((prefix + old.replace("\n", newline) + suffix).encode("utf-8"))

    _cmd_init(init_args)
    updated = [(project / name).read_bytes() for name in ("AGENTS.md", "CLAUDE.md")]
    for content in updated:
        assert content.startswith(prefix.encode("utf-8"))
        assert content.endswith(suffix.encode("utf-8"))
        assert b"incomplete" in content and b"verify" in content and b"canonical" not in content
        assert content.count(b"## Project memory") == 1
    _cmd_init(init_args)
    assert updated == [(project / name).read_bytes() for name in ("AGENTS.md", "CLAUDE.md")]


def test_init_merges_existing_mcp_and_uses_the_current_interpreter(init_args, monkeypatch):
    project = Path(init_args.project_path)
    mcp_path = project / ".mcp.json"
    other = {"type": "stdio", "command": "example-tool", "args": []}
    mcp_path.write_text(json.dumps({"extension": "keep", "mcpServers": {"other": other}}))
    interpreter = (project / "python environment" / "python").as_posix()
    monkeypatch.setattr(sys, "executable", interpreter)

    _cmd_init(init_args)
    first = mcp_path.read_bytes()
    _cmd_init(init_args)
    assert mcp_path.read_bytes() == first

    mcp = json.loads(first)
    assert mcp["extension"] == "keep"
    assert mcp["mcpServers"]["other"] == other
    assert mcp["mcpServers"]["cognikernel"] == {
        "type": "stdio", "command": interpreter, "args": ["-m", "cognikernel", "mcp-serve"],
        "env": {"COGNIKERNEL_PROJECT_PATH": str(project)},
    }
    settings = json.loads((project / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert settings["enabledMcpjsonServers"] == ["cognikernel"]
    assert settings.get("enableAllProjectMcpServers") is not True
    command = settings["hooks"]["Stop"][0]["hooks"][0]["command"]
    assert shlex.split(command) == [
        interpreter, "-m", "cognikernel", "hook-stop", "--project-root", project.as_posix(),
    ]


def test_registered_claude_server_processes_queued_capture(tmp_path):
    from cognikernel.integration.session import session_capture
    from cognikernel.storage.connection import get_connection, get_db_path, resolve_project_id
    from cognikernel.storage.jobs import get_job

    project = tmp_path / "project with spaces"
    project.mkdir()
    mcp_path = project / ".mcp.json"
    mcp_path.write_text('{"mcpServers":{"other":{"command":"other-tool"}}}', encoding="utf-8")
    config_path = project / ".cognikernel" / "config.toml"
    config_path.parent.mkdir()
    config_path.write_text("codex_sync_enabled = false\n", encoding="utf-8")
    _cmd_init(argparse.Namespace(project_path=str(project), no_warm=True))
    server = json.loads(mcp_path.read_text(encoding="utf-8"))["mcpServers"]["cognikernel"]

    config = Config.load(project_path=project)
    db_path = get_db_path(config, resolve_project_id(project, config))
    raw = json.dumps({"type": "user", "message": {
        "content": "We decided to use SQLite for the invoice archive."
    }}) + "\n"
    job_id = session_capture(project, "fixture", raw, config=config)["job_id"]
    with get_connection(db_path) as conn:
        assert get_job(conn, job_id).state == "queued"

    with subprocess.Popen(
        [server["command"], *server["args"]], cwd=project,
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    ) as process:
        try:
            deadline = time.monotonic() + 35
            while time.monotonic() < deadline and process.poll() is None:
                with get_connection(db_path) as conn:
                    if get_job(conn, job_id).state == "completed":
                        break
                time.sleep(0.2)
        finally:
            process.kill()
            _, diagnostics = process.communicate(timeout=10)
    with get_connection(db_path) as conn:
        assert get_job(conn, job_id).state == "completed", diagnostics.decode(errors="replace")
        claim = conn.execute("SELECT payload FROM events").fetchone()
        assert "SQLite" in json.loads(claim["payload"])["description"]


@pytest.mark.parametrize("custom", [
    {"type": "stdio", "command": "custom-worker", "args": ["serve"]},
    {"type": "stdio", "command": "/chosen/python", "args": ["-m", "cognikernel", "mcp-serve"],
     "env": {"SERVICE_MODE": "custom"}},
])
def test_init_preserves_custom_mcp_registration_and_user_approvals(init_args, capsys, custom):
    project = Path(init_args.project_path)
    mcp_path = project / ".mcp.json"
    original = json.dumps({"mcpServers": {"cognikernel": custom}}).encode()
    mcp_path.write_bytes(original)
    settings_path = project / ".claude" / "settings.json"
    settings_path.parent.mkdir()
    settings_path.write_text(json.dumps({
        "enableAllProjectMcpServers": False, "enabledMcpjsonServers": ["other"],
        "disabledMcpjsonServers": ["cognikernel"], "autoMemoryEnabled": True,
    }))

    _cmd_init(init_args)

    assert mcp_path.read_bytes() == original
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    assert settings["enableAllProjectMcpServers"] is False
    assert settings["enabledMcpjsonServers"] == ["other"]
    assert settings["disabledMcpjsonServers"] == ["cognikernel"]
    assert settings["autoMemoryEnabled"] is True
    assert "custom" in capsys.readouterr().err


@pytest.mark.parametrize(("relative_path", "invalid"), [
    (".claude/settings.json", '{"userRule": "keep",}'),
    (".claude/settings.json", '{"hooks": {"Stop": "broken"}}'),
    (".mcp.json", '{"mcpServers": []}'),
    (".codex/config.toml", "[unclosed"),
])
def test_init_rejects_malformed_configuration_before_writing(init_args, relative_path, invalid, capsys):
    project = Path(init_args.project_path)
    target = project / relative_path
    target.parent.mkdir(exist_ok=True)
    target.write_text(invalid, encoding="utf-8")
    before = {p.relative_to(project): p.read_bytes() for p in project.rglob("*") if p.is_file()}

    with pytest.raises(SystemExit) as exc:
        _cmd_init(init_args)

    assert exc.value.code == 1
    assert target.name in capsys.readouterr().err
    assert {p.relative_to(project): p.read_bytes() for p in project.rglob("*") if p.is_file()} == before
    assert not Config.load(project_path=project).projects_dir.exists()


def test_init_preserves_user_hooks_and_rewrites_ck_hooks(
    init_args: argparse.Namespace, monkeypatch, tmp_path: Path,
) -> None:
    """M6: init merges hooks. A user's own hook groups survive re-init — both on
    events CK manages (Stop) and events it doesn't (Notification) — while stale
    CK-managed groups are replaced by the current templates."""
    monkeypatch.setenv("COGNIKERNEL_DIR", str(tmp_path / "cognikernel_data"))

    settings_dir = Path(init_args.project_path) / ".claude"
    settings_dir.mkdir(parents=True)
    settings_path = settings_dir / "settings.json"
    user_stop = {"hooks": [{"type": "command", "command": "notify-send done"}]}
    user_notification = {"hooks": [{"type": "command", "command": "afplay ding.wav"}]}
    stale_ck = {"hooks": [{"type": "command", "command": "python -m cognikernel hook-stop --old-flag"}]}
    settings_path.write_text(
        json.dumps({"hooks": {
            "Stop": [user_stop, stale_ck],
            "Notification": [user_notification],
        }}),
        encoding="utf-8",
    )

    _cmd_init(init_args)

    hooks = json.loads(settings_path.read_text(encoding="utf-8"))["hooks"]
    stop_cmds = [h["command"] for g in hooks["Stop"] for h in g["hooks"]]
    assert "notify-send done" in stop_cmds                      # user hook survives
    assert "python -m cognikernel hook-stop --old-flag" not in stop_cmds  # stale CK replaced
    assert any(shlex.split(c)[1:] == ["-m", "cognikernel", "hook-stop", "--project-root", Path(init_args.project_path).as_posix()]
               for c in stop_cmds)  # current CK present
    assert hooks["Notification"] == [user_notification]          # unmanaged event untouched

    # Re-init is stable: no duplicate CK groups accumulate.
    _cmd_init(init_args)
    hooks2 = json.loads(settings_path.read_text(encoding="utf-8"))["hooks"]
    ck_stop_groups = [
        g for g in hooks2["Stop"]
        if all("-m cognikernel hook-" in h["command"] for h in g["hooks"])
    ]
    assert len(ck_stop_groups) == 1


def test_init_replaces_legacy_form_ck_hooks_without_duplicating(
    init_args: argparse.Namespace, monkeypatch, tmp_path: Path,
) -> None:
    """Regression: CK hooks registered under an OLD invocation form must be
    recognized and REPLACED on re-init, not preserved-and-appended into a
    duplicate set. This is what broke across the memlora→cognikernel rename:
    pre-existing `-m memlora hook-*` groups (and `scripts/*_hook.py` shims) were
    unrecognized, so re-init double-registered every hook."""
    monkeypatch.setenv("COGNIKERNEL_DIR", str(tmp_path / "cognikernel_data"))

    settings_dir = Path(init_args.project_path) / ".claude"
    settings_dir.mkdir(parents=True)
    settings_path = settings_dir / "settings.json"
    legacy_module = {"hooks": [{"type": "command", "command": "python -m memlora hook-stop"}]}
    legacy_shim = {"hooks": [{"type": "command",
                              "command": "python C:/x/scripts/cognikernel_pretool_hook.py"}]}
    settings_path.write_text(
        json.dumps({"hooks": {"Stop": [legacy_module], "PreToolUse": [legacy_shim]}}),
        encoding="utf-8",
    )

    _cmd_init(init_args)

    hooks = json.loads(settings_path.read_text(encoding="utf-8"))["hooks"]
    stop_cmds = [h["command"] for g in hooks["Stop"] for h in g["hooks"]]
    pre_cmds = [h["command"] for g in hooks["PreToolUse"] for h in g["hooks"]]
    # Legacy forms are gone (recognized as CK-managed and dropped), not duplicated.
    assert not any("memlora" in c for c in stop_cmds)
    assert not any("_hook.py" in c for c in pre_cmds)
    # Exactly one current CK group per event — no accumulation.
    assert len(hooks["Stop"]) == 1
    assert shlex.split(stop_cmds[0])[1:] == ["-m", "cognikernel", "hook-stop", "--project-root", Path(init_args.project_path).as_posix()]
    assert len(hooks["PreToolUse"]) == 1
    assert shlex.split(pre_cmds[0])[1:] == [
        "-m", "cognikernel", "hook-pretool", "--project-root", Path(init_args.project_path).as_posix(),
    ]


def test_init_idempotent_does_not_overwrite_existing_project_config(
    init_args: argparse.Namespace, monkeypatch, tmp_path: Path,
) -> None:
    """Re-running init must not stomp a user-modified .cognikernel/config.toml."""
    monkeypatch.setenv("COGNIKERNEL_DIR", str(tmp_path / "cognikernel_data"))

    # Pre-create the project config with advisory policy (simulating a user opt-out).
    cognikernel_dir = Path(init_args.project_path) / ".cognikernel"
    cognikernel_dir.mkdir(parents=True)
    (cognikernel_dir / "config.toml").write_text(
        'hook_policy = "advisory"\n',
        encoding="utf-8",
    )

    _cmd_init(init_args)

    content = (cognikernel_dir / "config.toml").read_text(encoding="utf-8")
    # Their advisory setting must survive.
    assert 'hook_policy = "advisory"' in content


def test_init_writes_claude_slash_commands(
    init_args: argparse.Namespace, monkeypatch, tmp_path: Path,
) -> None:
    """Every project gets in-session `.claude/commands/ck-*.md` slash commands."""
    monkeypatch.setenv("COGNIKERNEL_DIR", str(tmp_path / "cognikernel_data"))

    _cmd_init(init_args)

    commands_dir = Path(init_args.project_path) / ".claude" / "commands"
    expected = {"ck-doctor", "ck-show", "ck-failures", "ck-lookup", "ck-recall", "ck-related"}
    written = {p.stem for p in commands_dir.glob("ck-*.md")}
    assert expected <= written

    # CLI-backed command: frontmatter scopes the Bash permission and the body
    # `!`-executes the CLI against `.` (the project root the `!`-bash runs from).
    doctor = (commands_dir / "ck-doctor.md").read_text(encoding="utf-8")
    assert "allowed-tools: Bash(python -m cognikernel doctor:*)" in doctor
    assert "!`python -m cognikernel doctor .`" in doctor

    # Regression guard: the `!`-exec must NOT contain a shell expansion. Claude
    # Code rejects `$VAR` in the permission pre-check ("simple_expansion") and the
    # command silently fails — which is exactly the /ck-show, /ck-doctor breakage.
    for p in commands_dir.glob("ck-*.md"):
        assert "$CLAUDE_PROJECT_DIR" not in p.read_text(encoding="utf-8")

    # MCP-backed command: steers to the tool, no Bash execution.
    recall = (commands_dir / "ck-recall.md").read_text(encoding="utf-8")
    assert "cognikernel `recall` MCP tool" in recall
    assert "allowed-tools" not in recall
    assert "argument-hint: <query>" in recall


def test_init_writes_codex_skills(
    init_args: argparse.Namespace, monkeypatch, tmp_path: Path,
) -> None:
    """Codex picks up repo-level skills from `.agents/skills/<name>/SKILL.md`."""
    monkeypatch.setenv("COGNIKERNEL_DIR", str(tmp_path / "cognikernel_data"))

    _cmd_init(init_args)

    skills_dir = Path(init_args.project_path) / ".agents" / "skills"
    doctor = skills_dir / "ck-doctor" / "SKILL.md"
    assert doctor.exists()
    text = doctor.read_text(encoding="utf-8")
    assert "name: ck-doctor" in text
    assert "python -m cognikernel doctor ." in text

    # MCP-backed skill points at the registered cognikernel MCP tool.
    recall = (skills_dir / "ck-recall" / "SKILL.md").read_text(encoding="utf-8")
    assert "cognikernel `recall` MCP tool" in recall


def test_init_claude_md_is_minimal_trust_fallback(
    init_args: argparse.Namespace, monkeypatch, tmp_path: Path,
) -> None:
    """The minimal fallback tells agents how to handle missing or incomplete memory."""
    monkeypatch.setenv("COGNIKERNEL_DIR", str(tmp_path / "cognikernel_data"))

    _cmd_init(init_args)

    text = (Path(init_args.project_path) / "CLAUDE.md").read_text(encoding="utf-8")
    assert "verify recent decisions if it reports an incomplete handoff" in " ".join(text.lower().split())
    assert "get_session_state" in text          # block-absent recovery
    assert "never ask to save" in text                 # anti-narration rule
    assert "PageRank" not in text                       # no mechanism explanation
    assert "cognikernel://project/" not in text         # no resource catalog
    # small: the section is a handful of lines, not a feature manual
    assert len(text) < 900
