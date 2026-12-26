"""Record live worker commands and replay them through CogniKernel."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

DEMO = Path(__file__).resolve().parent
REPO = DEMO.parents[1]
UPGRADE_TEST = "tests/reliability/test_migration_023.py::test_v22_upgrade_preserves_evidence_references_and_sequence"
FRESH_TEST = "tests/unit/storage/test_migrations.py::test_fresh_schema_and_idempotency"
WORKERS = ("brief-a", "brief-b", "upgrade", "fresh")


def claim_for(worker: str) -> str:
    return (FRESH_TEST if worker == "fresh" else UPGRADE_TEST) + " passes."


def copy_checkout(project: Path) -> None:
    shutil.copytree(REPO / "src/cognikernel", project / "src/cognikernel",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for test in (UPGRADE_TEST, FRESH_TEST):
        path = Path(test.split("::", 1)[0])
        (project / path.parent).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / path, project / path)


def pytest_environment(project: Path) -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONPATH": str(project / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_ADDOPTS": "-p no:cacheprovider",
        "COGNIKERNEL_DISABLE_AUTO_WARM": "1",
        "HF_HUB_OFFLINE": "1",
    }


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_dir(name: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
        raise ValueError("Use a lowercase run name with letters, numbers and hyphens.")
    return DEMO / "out" / "swarm" / name


def setup(root: Path) -> None:
    project = root / "project"
    project.mkdir(parents=True)
    (root / "workers").mkdir()
    (root / "codex/sessions").mkdir(parents=True)
    (project / ".cognikernel").mkdir()
    (project / ".cognikernel/config.toml").write_text(
        'capture_subagents = true\ncodex_sync_enabled = true\nembedding_enabled = false\nextractor = "legacy"\n',
        encoding="utf-8",
    )
    copy_checkout(project)
    (project / "brief.txt").write_text(claim_for("brief-a") + "\n", encoding="utf-8")
    print(project)


def checksum(project: Path) -> str:
    fingerprint = hashlib.sha256()
    files = [*project.glob("src/**/*"), *project.glob("tests/**/*.py"), project / "brief.txt"]
    for path in sorted(p for p in files if p.is_file()):
        fingerprint.update(path.relative_to(project).as_posix().encode() + b"\x00" + path.read_bytes() + b"\x00")
    return fingerprint.hexdigest()


def invocation(worker: str) -> tuple[str, list[str]]:
    if worker.startswith("brief-"):
        if os.name == "nt":
            command = "Get-Content -LiteralPath brief.txt"
            return command, ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command]
        return "cat brief.txt", ["cat", "brief.txt"]
    target = FRESH_TEST if worker == "fresh" else UPGRADE_TEST
    return f"python -m pytest -q {target}", [sys.executable, "-m", "pytest", "-q", target]


def record(root: Path, worker: str) -> None:
    project = root / "project"
    path = root / "workers" / f"{worker}.json"
    if path.exists():
        raise FileExistsError(path)
    command, argv = invocation(worker)
    before = checksum(project)
    start = time.time_ns()
    result = subprocess.run(argv, cwd=project, env=pytest_environment(project),
                            capture_output=True, encoding="utf-8", timeout=30)
    stop = time.time_ns()
    if checksum(project) != before:
        raise RuntimeError("The fixture changed during a worker command.")
    write_json(path, {
        "worker": worker, "command": command, "exit_code": result.returncode,
        "stdout": result.stdout, "stderr": result.stderr, "fixture_sha256": before,
        "started_ns": start, "finished_ns": stop,
    })
    print(f"{command}\n{result.stdout}{result.stderr}exit {result.returncode}")
    if result.returncode:
        sys.exit(result.returncode)


def submit(root: Path, worker: str, claim: str) -> None:
    path = root / "workers" / f"{worker}.json"
    recorded = read_json(path)
    if "claim" in recorded or claim != claim_for(worker) or recorded["exit_code"] != 0:
        raise ValueError("Expected one successful report on the demo fixture.")
    recorded["claim"] = claim
    write_json(path, recorded)


def response(**payload) -> dict:
    return {"type": "response_item", "payload": payload}


def export_records(root: Path, worker: dict) -> None:
    """Adapt the recorded commands and submitted claim to the replay format."""
    name = worker["worker"]
    project = root / "project"
    call_id = f"recorded-{name}"
    rows = [
        {"type": "session_meta", "payload": {
            "id": name, "cwd": str(project),
            "source": {"subagent": {"thread_spawn": {"parent_thread_id": root.name}}},
        }},
        response(type="function_call", name="exec_command", call_id=call_id,
                 arguments=json.dumps({"cmd": worker["command"]})),
        response(type="function_call_output", call_id=call_id,
                 output=json.dumps({"exit_code": worker["exit_code"],
                                    "output": worker["stdout"] + worker["stderr"]})),
        response(type="message", role="assistant", content=worker["claim"]),
    ]
    (root / "codex/sessions" / f"rollout-{name}.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )


def replay(root: Path, output: Path) -> None:
    from cognikernel.config import Config
    from cognikernel.integration.codex_sync import sync_codex_rollouts
    from cognikernel.integration.session import init_project, process_jobs
    from cognikernel.integration.why import explain_claims, render_claims
    from cognikernel.storage.connection import get_db_path, get_readonly_connection

    project = root / "project"
    if (root / "store").exists():
        raise ValueError("Replay into a fresh disposable store. Use a new run name.")
    os.environ["COGNIKERNEL_DIR"] = str(root / "store")
    os.environ["HF_HUB_OFFLINE"] = "1"
    config = replace(Config.load(project_path=project), codex_home=root / "codex")
    project_id = init_project(project, config)
    records = [read_json(root / "workers" / f"{worker}.json") for worker in WORKERS]
    assert {record["fixture_sha256"] for record in records} == {checksum(project)}

    def import_workers(workers: list[dict], subject: str, expected: tuple[int, int, int]) -> dict:
        for worker in workers:
            export_records(root, worker)
        scanned = sync_codex_rollouts(project, config=config)
        assert scanned["captured"] == len(workers), scanned
        processed = process_jobs(project, config=config)
        assert processed["failed"] == 0 and processed["processed"] == len(workers), processed
        with get_readonly_connection(get_db_path(config, project_id)) as conn:
            claim, = explain_claims(conn, project_id, subject)
        verification = claim["verification"]
        assert tuple(verification[key] for key in ("repeats", "methods", "credit")) == expected, verification
        return claim

    repeated = import_workers(records[:2], UPGRADE_TEST, (2, 0, 0))
    upgrade = import_workers(records[2:3], UPGRADE_TEST, (2, 1, 1))
    fresh = import_workers(records[3:], FRESH_TEST, (0, 1, 1))
    repeats = [r for r in upgrade["verification"]["reports"] if r["kind"] == "repeat"]
    assert len({r["origin_id"] for r in repeats}) == 1
    methods = {r["method_id"] for claim in (upgrade, fresh)
               for r in claim["verification"]["reports"] if r["kind"] == "check"}
    assert len(methods) == 2
    unchanged = sync_codex_rollouts(project, config=config)
    assert unchanged["jobs"] == 0, unchanged
    evidence = {
        "description": "Live Codex subagents ran the recorded commands and submitted their claims. The records were adapted to rollout JSONL and replayed into a disposable CogniKernel store.",
        "fixture_sha256": checksum(project),
        "workers": [
            {key: row[key] for key in ("worker", "command", "exit_code", "stdout", "claim")}
            for row in records
        ],
        "stages": {name: claim["verification"]
                   for name, claim in (("repeated", repeated), ("upgrade", upgrade), ("fresh", fresh))},
        "audit": render_claims([upgrade, fresh]),
        "unchanged_replay_jobs": unchanged["jobs"],
    }
    write_json(output, evidence)
    print(evidence["audit"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="Name of a disposable run in site/demo/out/swarm")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("setup")
    sub.add_parser("record").add_argument("worker", choices=WORKERS)
    report = sub.add_parser("submit")
    report.add_argument("worker", choices=WORKERS)
    report.add_argument("claim")
    sub.add_parser("replay").add_argument("output", type=Path)
    args = parser.parse_args()
    root = run_dir(args.run)
    if args.action == "setup":
        setup(root)
    elif args.action == "record":
        record(root, args.worker)
    elif args.action == "submit":
        submit(root, args.worker, args.claim)
    else:
        replay(root, args.output)


if __name__ == "__main__":
    main()
