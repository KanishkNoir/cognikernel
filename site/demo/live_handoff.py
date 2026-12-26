"""Record two independent Claude Code sessions in a disposable migration checkout."""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

from swarm_capture import DEMO, REPO, copy_checkout, write_json

MIGRATION = "src/cognikernel/storage/migrations/023_evidence_occurrences.sql"
FIRST_PROMPT = (
    f"Review this migration PR. Read {MIGRATION} and summarize the handoff in two short sentences. "
    "Never discard existing evidence during a database upgrade. "
    "We abandoned rebuilding the database because it erased the data we need to check. "
    "We decided to use an empty database for the initial migration smoke test. "
    "The remaining step is to test the upgrade on a populated v22 store."
)
FRESH_PROMPT = "Pick up this PR. What was decided and what should I check next? Use two short sentences."


def observed_hook(event: str, project: Path, raw_dir: Path) -> int:
    """Pass SessionStart through the actual hook and save what the host received."""
    raw = sys.stdin.buffer.read()
    payload = json.loads(raw)
    session_id = str(UUID(payload["session_id"]))
    if event == "end":
        write_json(raw_dir / f"{session_id}-end.json", {"reason": payload.get("reason")})
        return 0

    result = subprocess.run(
        [sys.executable, "-m", "cognikernel", "hook-session-start", "--project-root", str(project)],
        input=raw, capture_output=True, timeout=45,
    )
    write_json(raw_dir / f"{session_id}-start.json", {
        "source": payload.get("source"),
        "hook": json.loads(result.stdout) if result.stdout else {},
    })
    sys.stdout.buffer.write(result.stdout)
    sys.stderr.buffer.write(result.stderr)
    return result.returncode


def parse_session(output_text: str, label: str) -> dict:
    rows = [json.loads(line) for line in output_text.splitlines()]
    result = next(row for row in reversed(rows) if row["type"] == "result")
    if result.get("is_error"):
        raise RuntimeError(f"{label} failed: {result.get('result', result.get('subtype'))}")
    tools = [entry.get("name") for row in rows if row["type"] == "assistant"
             for entry in row["message"]["content"] if entry["type"] == "tool_use"]
    return {"id": str(UUID(result["session_id"])), "reply": result["result"], "tools": tools}


def verify_user_prompt(profile: Path, session_id: str, prompt: str) -> None:
    transcript, = (profile / "projects").glob(f"*/{session_id}.jsonl")
    for raw in transcript.read_text(encoding="utf-8").splitlines():
        row = json.loads(raw)
        if row.get("type") != "user":
            continue
        content = row.get("message", {}).get("content", [])
        texts = [content] if isinstance(content, str) else [block.get("text", "") for block in content]
        if prompt in texts:
            return
    raise ValueError(f"The expected user prompt was absent from session {session_id}.")


def export_recording(root: Path, output: Path, model: str, commit: str) -> None:
    first = parse_session((root / "first.stdout").read_text(encoding="utf-8"), "first")
    fresh = parse_session((root / "fresh.stdout").read_text(encoding="utf-8"), "fresh")
    profile = root / "claude-profile"
    verify_user_prompt(profile, first["id"], FIRST_PROMPT)
    verify_user_prompt(profile, fresh["id"], FRESH_PROMPT)
    end_log = root / f"{first['id']}-end.json"
    end_reason = json.loads(end_log.read_text(encoding="utf-8"))["reason"] if end_log.exists() else "process exit 0"
    start = json.loads((root / f"{fresh['id']}-start.json").read_text(encoding="utf-8"))
    assert start["source"] == "startup" and fresh["id"] != first["id"] and not fresh["tools"], (start, fresh)
    context = start["hook"]["hookSpecificOutput"]["additionalContext"]
    for marker in ("Never discard existing evidence", "We abandoned rebuilding the database", "empty database"):
        assert marker.lower() in context.lower(), context
    # The local model restated the recorded plan and dead end. It need not infer a fresh test plan.
    assert re.search(r"empty database", fresh["reply"], re.I), fresh
    assert re.search(r"rebuild|discard|preserv", fresh["reply"], re.I), fresh
    write_json(output, {
        "source": "Two live Claude Code CLI sessions with a local inference model in one disposable checkout.",
        "model": model,
        "branch": "codex/demo-migration-pr",
        "commit": commit[:7],
        "first": {"id": first["id"][:8], "prompt": FIRST_PROMPT, "reply": first["reply"],
                  "tools": first["tools"], "exit_reason": end_reason},
        "fresh": {"id": fresh["id"][:8], "prompt": FRESH_PROMPT, "reply": fresh["reply"],
                  "tools": fresh["tools"], "startup_context": context},
    })
    print(f"Recorded two fresh sessions on {commit[:7]}. Raw traces are in {root}.", flush=True)


def capture_run(
    output: Path, model: str, local_url: str, resume_recording: Path | None, export_only: Path | None,
) -> None:
    endpoint = urlsplit(local_url)
    if (endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1" or not endpoint.port
            or endpoint.username or endpoint.path not in ("", "/") or endpoint.query or endpoint.fragment):
        raise ValueError("The demo recorder requires a local http://127.0.0.1:PORT inference endpoint.")
    raw = DEMO / "out" / "live"
    raw.mkdir(parents=True, exist_ok=True)
    saved = resume_recording or export_only
    root = saved.resolve() if saved else Path(tempfile.mkdtemp(prefix="migration-pr-", dir=raw))
    if root.parent != raw.resolve():
        raise ValueError("Use a recording directory directly under site/demo/out/live.")
    project = root / "project"
    env = {
        **{key: value for key, value in os.environ.items()
           if not key.startswith(("ANTHROPIC_", "OPENAI_", "CLAUDE_CODE_OAUTH"))
           and key.upper() not in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"}},
        "PYTHONPATH": str(REPO / "src"),
        "PYTHONUTF8": "1",
        "NO_PROXY": "127.0.0.1",
        "ANTHROPIC_BASE_URL": local_url,
        "ANTHROPIC_AUTH_TOKEN": "local-demo",
        "CLAUDE_CONFIG_DIR": str(root / "claude-profile"),
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "COGNIKERNEL_DIR": str(root / "memory"),
        "COGNIKERNEL_DISABLE_AUTO_WARM": "1",
        "HF_HUB_OFFLINE": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }

    def run(*args: str, log: str, timeout: int = 30) -> str:
        result = subprocess.run(
            args, cwd=project, env=env, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout,
        )
        (root / f"{log}.stdout").write_text(result.stdout, encoding="utf-8")
        (root / f"{log}.stderr").write_text(result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"{log} exited {result.returncode}. See {root / (log + '.stderr')}.")
        return result.stdout.strip()

    if saved:
        expected_head = (root / "git-head.stdout").read_text(encoding="utf-8").strip()
        assert run("git", "rev-parse", "HEAD", log="git-head-resume") == expected_head
        commit = expected_head
        if export_only:
            export_recording(root, output, model, commit)
            return
    else:
        copy_checkout(project)
        run("git", "init", "-b", "codex/demo-migration-pr", log="git-init")
        run("git", "add", "src", "tests", log="git-add")
        run("git", "-c", "user.name=Demo", "-c", "user.email=demo@example.invalid",
            "commit", "-m", "Review evidence-preserving migration", log="git-commit")
        commit = run("git", "rev-parse", "HEAD", log="git-head")
        config = project / ".cognikernel"
        config.mkdir()
        (config / "config.toml").write_text('embedding_enabled = false\nextractor = "legacy"\n', encoding="utf-8")
        run(sys.executable, "-m", "cognikernel", "init", ".", "--no-warm", log="init")

        settings_path = project / ".claude" / "settings.json"
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        settings["hooks"]["SessionStart"][0]["hooks"][0]["command"] = hook_command("start", project, root)
        settings["hooks"]["SessionEnd"] = [{"hooks": [{"type": "command", "command": hook_command("end", project, root)}]}]
        write_json(settings_path, settings)

    def session(prompt: str, log: str, tool: str = "") -> None:
        flags = ["--tools", tool]
        if tool:
            flags += ["--allowedTools", tool]
        output_text = run(
            "claude", "--print", "--model", model, "--max-turns", "4",
            "--setting-sources", "project", "--strict-mcp-config", "--disable-slash-commands",
            "--system-prompt", "You are a coding assistant reviewing a repository. "
            "Use Read when asked and use the context supplied by the host for this project.",
            "--output-format", "stream-json", "--verbose", *flags, "--", prompt, log=log, timeout=150,
        )
        parse_session(output_text, log)

    if not resume_recording:
        session(FIRST_PROMPT, "first", "Read")
    before = run(sys.executable, "-m", "cognikernel", "show", ".", log="queued-before-worker")
    if "handoff incomplete" in before.lower():
        run(sys.executable, "-m", "cognikernel", "process-jobs", ".", log="process", timeout=90)
    else:
        assert resume_recording and (root / "process.stdout").exists(), before

    session(FRESH_PROMPT, "fresh")
    assert run("git", "rev-parse", "HEAD", log="git-head-after") == commit
    export_recording(root, output, model, commit)


def hook_command(event: str, project: Path, raw: Path) -> str:
    return " ".join(shlex.quote(value) for value in (
        Path(sys.executable).as_posix(), Path(__file__).as_posix(), "hook",
        event, project.as_posix(), raw.as_posix(),
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    record = commands.add_parser("record")
    record.add_argument("output", type=Path)
    record.add_argument("--model", default="local-handoff")
    record.add_argument("--local-url", default="http://127.0.0.1:18783")
    existing = record.add_mutually_exclusive_group()
    existing.add_argument("--resume-recording", type=Path, help="Keep the first capture and start only a fresh second session")
    existing.add_argument("--export-recording", type=Path, help="Verify and export both already recorded sessions")
    hook = commands.add_parser("hook")
    hook.add_argument("event", choices=("start", "end"))
    hook.add_argument("project", type=Path)
    hook.add_argument("raw", type=Path)
    args = parser.parse_args()
    if args.action == "hook":
        raise SystemExit(observed_hook(args.event, args.project, args.raw))
    capture_run(args.output, args.model, args.local_url, args.resume_recording, args.export_recording)


if __name__ == "__main__":
    main()
