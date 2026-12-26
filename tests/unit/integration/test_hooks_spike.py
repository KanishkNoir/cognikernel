"""UserPromptSubmit flag gates, timeout and silence contract."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


class TestUserPromptSubmitTimeout:
    """Audit P1: a stalled recall must not block the prompt past the budget.

    The old `with ThreadPoolExecutor()` joined the worker on block-exit (and at
    interpreter shutdown), so the result-timeout was illusory. The daemon-thread
    form abandons a slow recall and returns within budget.
    """

    def test_stalled_recall_returns_within_budget_and_silent(
        self, monkeypatch, capsys
    ) -> None:
        import threading
        import time

        from cognikernel.integration import hooks

        monkeypatch.setattr(hooks, "_HOOK_TIMEOUT_S", 0.1)
        monkeypatch.setattr(
            hooks, "_read_payload",
            lambda: {"cwd": "/proj", "prompt": "q", "session_id": "s"},
        )

        class _Cfg:
            query_time_injection = True

        monkeypatch.setattr("cognikernel.config.Config.load", lambda **k: _Cfg())

        release = threading.Event()

        def _stalled(*args, **kwargs):
            release.wait(5.0)  # would block far past the budget
            return "LATE — should never be printed"

        monkeypatch.setattr(
            "cognikernel.integration.query.recall_for_prompt", _stalled
        )

        start = time.monotonic()
        hooks.user_prompt_submit_main()
        elapsed = time.monotonic() - start
        release.set()  # let the abandoned daemon finish

        assert elapsed < 1.0, f"hook blocked {elapsed:.2f}s past its 0.1s budget"
        assert capsys.readouterr().out.strip() == ""  # timed out → silence


class TestUserPromptSubmitSilenceContract:
    def test_flag_off_exits_silently(self, tmp_path: Path) -> None:
        """With query_time_injection=False (default), the hook prints nothing."""
        proj = tmp_path / "proj"
        proj.mkdir()
        payload = json.dumps({
            "hook_event_name": "UserPromptSubmit",
            "cwd": str(proj),
            "prompt": "which database should we use?",
        })
        env = {**os.environ, "COGNIKERNEL_DIR": str(tmp_path / "data")}
        r = subprocess.run(
            [sys.executable, "-m", "cognikernel", "hook-user-prompt"],
            input=payload, text=True, capture_output=True, timeout=30, env=env,
        )
        assert r.returncode == 0
        assert r.stdout.strip() == ""  # silence — flag is off

    def test_enabled_without_project_db_exits_silently(self, tmp_path: Path) -> None:
        """Missing project DB → silence, no crash, even with flag on."""
        proj = tmp_path / "project_without_db"
        (proj / ".cognikernel").mkdir(parents=True)
        (proj / ".cognikernel" / "config.toml").write_text(
            "query_time_injection = true\n", encoding="utf-8"
        )
        payload = json.dumps({
            "hook_event_name": "UserPromptSubmit",
            "cwd": str(proj),
            "prompt": "any question",
        })
        env = {**os.environ, "COGNIKERNEL_DIR": str(tmp_path / "data")}
        r = subprocess.run(
            [sys.executable, "-m", "cognikernel", "hook-user-prompt"],
            input=payload, text=True, capture_output=True, timeout=30, env=env,
        )
        assert r.returncode == 0
        assert r.stdout.strip() == ""

    def test_bad_payload_exits_silently(self) -> None:
        """Malformed stdin → silence, exit 0."""
        r = subprocess.run(
            [sys.executable, "-m", "cognikernel", "hook-user-prompt"],
            input="not json", text=True, capture_output=True, timeout=30,
        )
        assert r.returncode == 0
        assert r.stdout.strip() == ""
