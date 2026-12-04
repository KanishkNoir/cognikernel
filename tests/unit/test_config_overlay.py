"""Tests for Config.load() project-local overlay (Stage C1)."""
from __future__ import annotations

from pathlib import Path

from cognikernel.config import VALID_HOOK_POLICIES, Config


def test_defaults_when_no_files_exist(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("COGNIKERNEL_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "noprofile")

    cfg = Config.load()
    assert cfg.hook_policy == "advisory"
    assert cfg.read_cache_ttl_hours == 24
    assert cfg.deny_retry_window_seconds == 60


def test_project_overlay_sets_hook_policy(tmp_path: Path, monkeypatch) -> None:
    """project-local config.toml overrides the global default."""
    monkeypatch.delenv("COGNIKERNEL_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "noprofile")

    project = tmp_path / "myproj"
    (project / ".cognikernel").mkdir(parents=True)
    (project / ".cognikernel" / "config.toml").write_text(
        'hook_policy = "strict"\n',
        encoding="utf-8",
    )

    cfg = Config.load(project_path=project)
    assert cfg.hook_policy == "strict"


def test_project_overlay_layered_on_global(tmp_path: Path, monkeypatch) -> None:
    """Project config overrides global; global values still apply when not overridden."""
    monkeypatch.delenv("COGNIKERNEL_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "userhome")

    # Global ~/.cognikernel/config.toml sets one field.
    global_dir = tmp_path / "userhome" / ".cognikernel"
    global_dir.mkdir(parents=True)
    (global_dir / "config.toml").write_text(
        'token_budget = 3000\nhook_policy = "advisory"\n',
        encoding="utf-8",
    )

    # Project config overrides only hook_policy.
    project = tmp_path / "myproj"
    (project / ".cognikernel").mkdir(parents=True)
    (project / ".cognikernel" / "config.toml").write_text(
        'hook_policy = "strict"\n',
        encoding="utf-8",
    )

    cfg = Config.load(project_path=project)
    assert cfg.hook_policy == "strict"      # from project overlay
    assert cfg.token_budget == 3000         # inherited from global


def test_cognikernel_dir_env_var_preserved_when_project_overlay_applies(
    tmp_path: Path, monkeypatch,
) -> None:
    """The COGNIKERNEL_DIR env override survives project overlay (key fix for hooks)."""
    custom_dir = tmp_path / "custom_cognikernel"
    monkeypatch.setenv("COGNIKERNEL_DIR", str(custom_dir))

    project = tmp_path / "myproj"
    (project / ".cognikernel").mkdir(parents=True)
    (project / ".cognikernel" / "config.toml").write_text(
        'hook_policy = "strict"\n',
        encoding="utf-8",
    )

    cfg = Config.load(project_path=project)
    assert cfg.cognikernel_dir == custom_dir
    assert cfg.hook_policy == "strict"      # both env and project apply


def test_project_config_can_override_cognikernel_dir(
    tmp_path: Path, monkeypatch,
) -> None:
    """Project config explicitly setting cognikernel_dir wins over env."""
    monkeypatch.setenv("COGNIKERNEL_DIR", str(tmp_path / "env_dir"))

    project = tmp_path / "myproj"
    custom = tmp_path / "project_specific"
    (project / ".cognikernel").mkdir(parents=True)
    (project / ".cognikernel" / "config.toml").write_text(
        f'cognikernel_dir = "{custom.as_posix()}"\n',
        encoding="utf-8",
    )

    cfg = Config.load(project_path=project)
    assert cfg.cognikernel_dir == Path(custom.as_posix())


def test_invalid_hook_policy_falls_back_and_reports(tmp_path: Path, monkeypatch) -> None:
    """H1: an invalid value must NOT raise — every hook wraps Config.load in a
    fail-open try/except, so a raise silently disabled the whole memory system.
    It degrades to the default and surfaces a doctor-visible issue instead."""
    monkeypatch.delenv("COGNIKERNEL_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "noprofile")

    project = tmp_path / "myproj"
    (project / ".cognikernel").mkdir(parents=True)
    (project / ".cognikernel" / "config.toml").write_text(
        'hook_policy = "yolo"\ntoken_budget = 2000\n',
        encoding="utf-8",
    )

    cfg, issues = Config.load_with_issues(project_path=project)
    assert cfg.hook_policy == "advisory"     # default, not a crash
    assert cfg.token_budget == 2000          # valid sibling keys still apply
    assert len(issues) == 1 and "hook_policy" in issues[0]
    # Plain load() shares the same fail-open behavior.
    assert Config.load(project_path=project).hook_policy == "advisory"


def test_invalid_extractor_falls_back_and_reports(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("COGNIKERNEL_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "noprofile")

    project = tmp_path / "myproj"
    (project / ".cognikernel").mkdir(parents=True)
    (project / ".cognikernel" / "config.toml").write_text(
        'extractor = "sift.tuned.broad"\nhook_policy = "strict"\n',
        encoding="utf-8",
    )

    cfg, issues = Config.load_with_issues(project_path=project)
    assert cfg.extractor == "legacy"
    assert cfg.hook_policy == "strict"
    assert len(issues) == 1 and "extractor" in issues[0]


def test_malformed_toml_layer_is_ignored_and_reported(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("COGNIKERNEL_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "noprofile")

    project = tmp_path / "myproj"
    (project / ".cognikernel").mkdir(parents=True)
    (project / ".cognikernel" / "config.toml").write_text(
        "this is not toml [[[",
        encoding="utf-8",
    )

    cfg, issues = Config.load_with_issues(project_path=project)
    assert cfg.hook_policy == "advisory"     # defaults survive
    assert len(issues) == 1 and "TOML" in issues[0]


def test_valid_config_reports_no_issues(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("COGNIKERNEL_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "noprofile")

    project = tmp_path / "myproj"
    (project / ".cognikernel").mkdir(parents=True)
    (project / ".cognikernel" / "config.toml").write_text(
        'hook_policy = "strict"\nextractor = "v2-broad"\n',
        encoding="utf-8",
    )

    cfg, issues = Config.load_with_issues(project_path=project)
    assert issues == []
    assert cfg.hook_policy == "strict"
    assert cfg.extractor == "v2-broad"


def test_invalid_values_fall_back_per_key_including_section_budgets(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("COGNIKERNEL_DIR", raising=False)
    global_config = tmp_path / "global.toml"
    global_config.write_text(
        "codex_sync_enabled = false\ntoken_budget = 1800\n"
        "[section_budgets]\nskeleton = 400\ndecisions = 200\n",
        encoding="utf-8",
    )
    project = tmp_path / "proj"
    (project / ".cognikernel").mkdir(parents=True)
    (project / ".cognikernel" / "config.toml").write_text(
        'codex_sync_enabled = "false"\nquery_time_injection = 1\n'
        "token_budget = -100\nskeleton_budget = true\nquery_injection_max_tokens = 0\n"
        "project_identity = false\n"
        "[section_budgets]\nskeleton = -5\nsummary = 25\n",
        encoding="utf-8",
    )

    cfg, issues = Config.load_with_issues(global_config, project_path=project)

    assert cfg.codex_sync_enabled is False
    assert cfg.query_time_injection is False
    assert cfg.token_budget == 1800
    assert cfg.skeleton_budget == Config().skeleton_budget
    assert cfg.query_injection_max_tokens == 0
    assert cfg.project_identity is None
    assert cfg.section_budgets.skeleton == 400
    assert cfg.section_budgets.decisions == 200
    assert cfg.section_budgets.summary == 25
    assert {msg.split(": invalid ")[1].split(" = ")[0] for msg in issues} == {
        "codex_sync_enabled", "query_time_injection", "token_budget", "skeleton_budget",
        "project_identity", "section_budgets.skeleton",
    }


def test_codex_keys_are_parsed(tmp_path: Path, monkeypatch) -> None:
    """Sprint L keys were documented on the dataclass but never parsed from TOML."""
    monkeypatch.delenv("COGNIKERNEL_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "noprofile")

    project = tmp_path / "myproj"
    codex_home = tmp_path / "codexhome"
    (project / ".cognikernel").mkdir(parents=True)
    (project / ".cognikernel" / "config.toml").write_text(
        f'codex_sync_enabled = false\ncodex_home = "{codex_home.as_posix()}"\n'
        "codex_scan_window_days = 7\n",
        encoding="utf-8",
    )

    cfg, issues = Config.load_with_issues(project_path=project)
    assert issues == []
    assert cfg.codex_sync_enabled is False
    assert cfg.codex_home == Path(codex_home.as_posix())
    assert cfg.codex_scan_window_days == 7


def test_project_identity_is_parsed(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("COGNIKERNEL_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "noprofile")

    project = tmp_path / "myproj"
    (project / ".cognikernel").mkdir(parents=True)
    (project / ".cognikernel" / "config.toml").write_text(
        'project_identity = "acme-api"\n',
        encoding="utf-8",
    )

    cfg, issues = Config.load_with_issues(project_path=project)
    assert issues == []
    assert cfg.project_identity == "acme-api"


def test_valid_hook_policies_set() -> None:
    assert VALID_HOOK_POLICIES == frozenset({"advisory", "strict"})


# ── tool_guidance (S4 T-405) ─────────────────────────────────────────────────


def test_tool_guidance_defaults_to_eager(tmp_path: Path, monkeypatch) -> None:
    """eager is today's guidance, so nothing changes unless a project opts in."""
    monkeypatch.delenv("COGNIKERNEL_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "noprofile")
    assert Config.load().tool_guidance == "eager"


def test_project_overlay_sets_tool_guidance(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("COGNIKERNEL_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "noprofile")
    project = tmp_path / "myproj"
    (project / ".cognikernel").mkdir(parents=True)
    (project / ".cognikernel" / "config.toml").write_text(
        'tool_guidance = "lean"\n', encoding="utf-8",
    )
    assert Config.load(project_path=project).tool_guidance == "lean"


def test_invalid_tool_guidance_falls_back_and_reports(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("COGNIKERNEL_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "noprofile")
    project = tmp_path / "myproj"
    (project / ".cognikernel").mkdir(parents=True)
    (project / ".cognikernel" / "config.toml").write_text(
        'tool_guidance = "terse"\n', encoding="utf-8",
    )
    cfg, issues = Config.load_with_issues(project_path=project)
    assert cfg.tool_guidance == "eager"
    assert len(issues) == 1 and "tool_guidance" in issues[0]


def test_valid_tool_guidance_set() -> None:
    from cognikernel.config import VALID_TOOL_GUIDANCE

    assert VALID_TOOL_GUIDANCE == frozenset({"eager", "lean"})
