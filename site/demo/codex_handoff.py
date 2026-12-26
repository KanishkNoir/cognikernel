"""Read the Claude-captured project memory from a new Codex thread over MCP."""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from swarm_capture import DEMO, REPO, read_json, write_json


def capture(recording: Path, output: Path) -> None:
    live = DEMO / "out" / "live"
    recording = recording.resolve()
    if recording.parent != live.resolve():
        raise ValueError("Use a Claude recording from site/demo/out/live.")
    project = recording / "project"
    memory = recording / "memory"
    branch = read_json(DEMO / "src" / "live-handoff.json")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project, text=True).strip()
    assert head.startswith(branch["commit"]), "Claude and Codex must use the same checkout."

    profile = Path(tempfile.mkdtemp(prefix="codex-pickup-", dir=live))
    quote = json.dumps
    settings = f"""
model_provider = "local_demo"
model = "local-handoff"
approval_policy = "never"
sandbox_mode = "read-only"
web_search = "disabled"

[model_providers.local_demo]
name = "Local demo"
base_url = "http://127.0.0.1:18783/v1"
wire_api = "responses"
requires_openai_auth = false

[analytics]
enabled = false

[windows]
sandbox = "unelevated"

[projects.{quote(str(project))}]
trust_level = "trusted"

[mcp_servers.cognikernel]
command = {quote(sys.executable)}
args = ["-m", "cognikernel", "mcp-serve"]
cwd = {quote(str(project))}
enabled_tools = ["get_session_state"]
startup_timeout_sec = 40

[mcp_servers.cognikernel.env]
COGNIKERNEL_PROJECT_PATH = {quote(str(project))}
COGNIKERNEL_DIR = {quote(str(memory))}
PYTHONPATH = {quote(str(REPO / 'src'))}
HF_HUB_OFFLINE = "1"
COGNIKERNEL_DISABLE_AUTO_WARM = "1"
"""
    (profile / "config.toml").write_text(settings, encoding="utf-8")
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(("OPENAI_", "ANTHROPIC_", "CLAUDE_CODE_OAUTH", "CHATGPT_"))
           and key.upper() not in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"}}
    env.update(CODEX_HOME=str(profile), NO_PROXY="127.0.0.1", COGNIKERNEL_DIR=str(memory),
               PYTHONPATH=str(REPO / "src"), HF_HUB_OFFLINE="1", PYTHONUTF8="1")

    with (profile / "app-server.stderr").open("w", encoding="utf-8") as stderr:
        with subprocess.Popen(
            ["codex", "app-server", "--stdio"], cwd=project, env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=stderr, text=True, encoding="utf-8", errors="replace",
        ) as app:
            pending: queue.Queue[dict | None] = queue.Queue()

            def read_responses() -> None:
                for line in app.stdout:
                    message = json.loads(line)
                    if "id" in message:
                        pending.put(message)
                pending.put(None)

            threading.Thread(target=read_responses, daemon=True).start()
            request = 0

            def call(method: str, params: dict) -> dict:
                nonlocal request
                request += 1
                app.stdin.write(json.dumps({"id": request, "method": method, "params": params}) + "\n")
                app.stdin.flush()
                response = pending.get(timeout=90)
                if response is None or response.get("id") != request or "error" in response:
                    raise RuntimeError(f"{method} failed: {response}. See {profile / 'app-server.stderr'}.")
                return response["result"]

            try:
                call("initialize", {
                    "clientInfo": {"name": "cognikernel-demo", "version": "1"},
                    "capabilities": {"experimentalApi": True, "requestAttestation": False},
                })
                app.stdin.write('{"method":"initialized"}\n')
                app.stdin.flush()
                thread = call("thread/start", {
                    "cwd": str(project), "approvalPolicy": "never", "sandbox": "read-only",
                    "ephemeral": True, "modelProvider": "local_demo", "model": "local-handoff",
                })["thread"]
                result = call("mcpServer/tool/call", {
                    "threadId": thread["id"], "server": "cognikernel", "tool": "get_session_state",
                    "arguments": {"project_path": str(project)},
                })
            finally:
                if app.poll() is None:
                    app.terminate()

    context = "\n".join(block["text"] for block in result["content"] if block["type"] == "text")
    assert not result.get("isError"), result
    for phrase in ("Never discard existing evidence", "We abandoned rebuilding the database",
                   "We decided to use an empty database"):
        assert phrase in context, context
    assert branch["first"]["id"] in context, "The result must identify the earlier Claude session."
    write_json(output, {
        "source": "Actual Codex app-server MCP response in a fresh ephemeral thread, with no model turn.",
        "commit": head[:7], "thread": thread["id"][:8], "claude_session": branch["first"]["id"],
        "tool": "get_session_state", "context": context,
    })
    print(f"Fresh Codex thread {thread['id'][:8]} read Claude's project memory on {head[:7]}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    capture(args.recording, args.output)
