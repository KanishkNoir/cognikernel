"""Tests for cognikernel.integration.session_start — SessionStart hook logic."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cognikernel.config import Config
from cognikernel.integration import hooks
from cognikernel.integration.handoff import HANDOFF_INCOMPLETE
from cognikernel.integration.session import init_project, process_jobs, session_capture
from cognikernel.integration.session_start import handle_compact_event, handle_session_start
from cognikernel.storage.connection import get_connection, get_db_path
from cognikernel.storage.jobs import fail_job, replay_dead_letter


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    return Config(cognikernel_dir=tmp_path / "cognikernel")


@pytest.fixture
def project_path(tmp_path: Path) -> Path:
    p = tmp_path / "myproject"
    p.mkdir()
    return p


class TestHandleCompactEvent:
    def test_returns_string_for_initialized_project(
        self, project_path: Path, cfg: Config
    ) -> None:
        init_project(project_path, config=cfg)
        result = handle_compact_event(str(project_path), config=cfg)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_returns_empty_for_nonexistent_project(
        self, tmp_path: Path, cfg: Config
    ) -> None:
        result = handle_compact_event(str(tmp_path / "ghost"), config=cfg)
        assert result == ""

    def test_returns_empty_for_empty_cwd(self, cfg: Config) -> None:
        result = handle_compact_event("", config=cfg)
        assert result == ""

    def test_contains_session_header(self, project_path: Path, cfg: Config) -> None:
        init_project(project_path, config=cfg)
        result = handle_compact_event(str(project_path), config=cfg)
        assert "auto-generated" in result

    def test_contains_project_name(self, project_path: Path, cfg: Config) -> None:
        init_project(project_path, config=cfg)
        result = handle_compact_event(str(project_path), config=cfg)
        assert project_path.name in result

    def test_idempotent_called_twice(self, project_path: Path, cfg: Config) -> None:
        init_project(project_path, config=cfg)
        r1 = handle_compact_event(str(project_path), config=cfg)
        r2 = handle_compact_event(str(project_path), config=cfg)
        assert r1 == r2

    def test_none_cwd_returns_empty(self, cfg: Config) -> None:
        result = handle_compact_event(None, config=cfg)  # type: ignore[arg-type]
        assert result == ""


class TestProjectOverlayPickup:
    """Regression: session_start must load Config with project_path so the
    per-project `.cognikernel/config.toml` overlay (e.g. hook_policy="strict")
    flows into the rendered injection. The original bug was a no-arg
    `Config.load()` call that silently dropped strict-mode rendering."""

    def test_strict_overlay_renders_tool_policy_section(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        cognikernel_dir = tmp_path / "cognikernel_data"
        monkeypatch.setenv("COGNIKERNEL_DIR", str(cognikernel_dir))

        project_path = tmp_path / "myproject"
        project_path.mkdir()
        # Per-project overlay: enable strict mode for this project only.
        (project_path / ".cognikernel").mkdir()
        (project_path / ".cognikernel" / "config.toml").write_text(
            'hook_policy = "strict"\n', encoding="utf-8"
        )

        # init must also flow project_path through Config.load (same bug class)
        init_project(project_path)

        # Critical: no `config=` argument — exercises the Config.load path.
        result = handle_session_start(str(project_path))
        assert "### Tool policy" in result, (
            "Tool Policy section missing — the per-project hook_policy='strict' "
            "overlay was not picked up by Config.load in session_start."
        )

    def test_advisory_default_omits_tool_policy(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Counter-test: with no overlay, default is 'advisory' and the Tool
        Policy section is correctly absent."""
        cognikernel_dir = tmp_path / "cognikernel_data"
        monkeypatch.setenv("COGNIKERNEL_DIR", str(cognikernel_dir))

        project_path = tmp_path / "myproject"
        project_path.mkdir()
        # No .cognikernel/config.toml — should default to advisory mode.
        init_project(project_path)

        result = handle_session_start(str(project_path))
        assert "### Tool policy" not in result


def test_injection_tracks_stopped_failed_and_restarted_worker(
    project_path: Path, monkeypatch, capsys,
) -> None:
    """The host must see the warning even for a prompt with no matches."""
    monkeypatch.setattr("cognikernel.embedding.model.warm", lambda: None)
    monkeypatch.setattr("cognikernel.embedding.model.is_ready", lambda: False)
    monkeypatch.setenv("COGNIKERNEL_PROJECT_PATH", str(project_path))
    overlay = project_path / ".cognikernel" / "config.toml"
    overlay.parent.mkdir()
    overlay.write_text("query_time_injection = true\n", encoding="utf-8")
    config = Config.load(project_path=project_path)
    project_id = init_project(project_path, config=config)
    db = get_db_path(config, project_id)

    def capture(session, choice):
        raw = json.dumps({"type": "user", "message": {
            "content": f"We decided to use {choice} for the primary datastore.",
        }})
        return session_capture(project_path, session, raw, config=config)["job_id"]

    payload = {"cwd": str(project_path), "source": "resume", "prompt": "unmatched_zzqq"}
    monkeypatch.setattr(hooks, "_read_payload", lambda: payload)

    def context(hook):
        hook()
        output = capsys.readouterr().out
        return json.loads(output)["hookSpecificOutput"]["additionalContext"] if output else ""

    def incomplete(reason):
        for hook in (hooks.session_start_main, hooks.user_prompt_submit_main):
            block = context(hook)
            assert block.startswith(HANDOFF_INCOMPLETE)
            assert block.count(HANDOFF_INCOMPLETE) == 1
            assert reason in block
            assert "canonical source of truth" not in block
            assert "private-error" not in block

    capture("initial", "Postgres")
    assert process_jobs(project_path, config=config)["processed"] == 1
    assert "Postgres" in context(hooks.session_start_main)
    correction = capture("correction", "SQLite")
    incomplete("await processing")
    with get_connection(db) as conn:
        fail_job(conn, correction, "POISON_INPUT", "private-error")
    incomplete("failed")
    with get_connection(db) as conn:
        replay_dead_letter(conn, correction)
    incomplete("await processing")
    assert process_jobs(project_path, config=config)["processed"] == 1
    ready = context(hooks.session_start_main)
    assert HANDOFF_INCOMPLETE not in ready
    assert "SQLite" in ready
    assert "canonical source of truth" in ready
    assert "never ask to save" in ready
    assert context(hooks.user_prompt_submit_main) == ""


def test_disabled_and_foreign_prompt_hooks_do_not_report_pending_memory(
    project_path: Path, tmp_path: Path, monkeypatch, capsys,
) -> None:
    monkeypatch.setenv("COGNIKERNEL_PROJECT_PATH", str(project_path))
    init_project(project_path)
    session_capture(project_path, "queued", '{"type":"user","message":{"content":"pending"}}')
    payload = {"cwd": str(project_path), "prompt": "pending"}
    monkeypatch.setattr(hooks, "_read_payload", lambda: payload)
    hooks.user_prompt_submit_main()
    assert capsys.readouterr().out == ""

    other = tmp_path / "foreign"
    (other / ".cognikernel").mkdir(parents=True)
    (other / ".cognikernel" / "config.toml").write_text(
        "query_time_injection = true\n", encoding="utf-8",
    )
    init_project(other)
    session_capture(other, "other", '{"type":"user","message":{"content":"pending"}}')
    payload["cwd"] = str(other)
    hooks.user_prompt_submit_main()
    assert capsys.readouterr().out == ""
