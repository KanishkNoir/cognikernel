"""Derive claim reports from host records, never from an agent's self-rating.

The worker can see the whole evidence chain, including a call whose result
arrived in a later delta. Only claims actually linked by the merge qualify.
No commands in a transcript are executed or evaluated.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import PurePosixPath

from cognikernel.extraction.jsonl_converter import turns_to_transcript
from cognikernel.extraction.pipeline import SessionMetadata, extract_session
from cognikernel.extraction.transcript import turns_from_source
from cognikernel.model import CLAIM_TYPES, Event
from cognikernel.storage.evidence import RawEvidence, load_evidence
from cognikernel.storage.reports import record_report, swarm_scope
from cognikernel.utils.hashing import compute_content_hash


def worker_events(source: str, raw: str, meta: SessionMetadata, extractor: str,
                  parent: str, head_sha: str | None, cwd: str | None) -> list[Event]:
    """A delegated brief and inherited project instructions aren't user decisions."""
    answers = [(r, t) for r, t in turns_from_source(source, raw) if r == "assistant"]
    events = extract_session(turns_to_transcript(answers), meta, extractor=extractor)
    # Keep checkable assertions separate from project policy. Equivalent path
    # spellings should also identify the same claim, not just the same method.
    predicates = {_normal(line): parsed for _, text in answers for line in text.splitlines()
                  if (parsed := _predicate(_normal(line)))}
    scope = swarm_scope(meta.project_id, source, parent, head_sha, cwd)
    result = []
    for event in events:
        # A worker can propose a decision. It cannot change the project's
        # component map or open and close the lead's threads.
        if event.event_type not in CLAIM_TYPES:
            continue
        if _normal(event.payload.get("description") or "") in predicates:
            continue
        if event.payload.get("authority") == "user_stated":
            event.payload["authority"] = "assistant_decided"
        # Retain the extractor's provenance and topic key. Only siblings
        # sharing the same scope may deduplicate a proposal by content.
        event.payload["swarm_scope"] = scope
        event.content_hash = compute_content_hash(event.event_type, _digest(scope, event.content_hash))
        result.append(event)
    for description in sorted({p.description for p in predicates.values()}):
        result.append(Event(
            meta.project_id, meta.session_id, "CONSTRAINT_SOFT",
            {"description": description, "authority": "assistant_decided",
             "source_role": "assistant", "provenance": "worker_test", "swarm_scope": scope},
            compute_content_hash("CONSTRAINT_SOFT", _digest(scope, description)), decision_key="",
        ))
    return result


def _digest(*parts: str | None) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=True).encode()).hexdigest()[:32]


def _normal(text: str) -> str:
    return " ".join(text.replace("`", "").split()).rstrip(".")


def _object(value) -> dict:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return {}
    return value if isinstance(value, dict) else {}


# Only a single literal invocation is understood. A script printing a test
# result, shell pipeline or unrelated successful exit is not a test observation.
_EXEC = re.compile(
    r'text\(\s*await\s+tools\.exec_command\(\s*\{\s*cmd\s*:\s*("(?:[^"\\]|\\.)*")'
    r'(?:\s*,\s*yield_time_ms\s*:\s*\d+)?\s*\}\s*\)\s*\)\s*;?'
)
_READ = re.compile(r"(?:cat|Get-Content(?: -LiteralPath)?) +[\"']?([\w./\\:-]+)[\"']?")
_PYTEST = re.compile(
    r"(?:(?:\$env:PYTHONPATH=['\"]src['\"]; *|PYTHONPATH=src ))?"
    r"(?:uv run )?(?:python3? -m )?pytest(?: +[-\w.:/\\=]+)*"
)
_NODE = r"[\w./\\-]+\.py(?:::[\w-]+)+"
_RESULT = re.compile(rf"^({_NODE}) +(PASSED|FAILED)(?: +\[\s*\d+%\])? *$", re.M)
_TEST_CLAIM = re.compile(
    rf"(?:(?:This is a hard constraint|Constraint|Decision): )?(?:The test )?"
    rf"({_NODE}) (passes|passed|must pass|fails|failed)( with PYTHONPATH=src)?"
)
_JSON_FILE = r"((?!-)(?:\.\/)?[\w.-]+(?:/[\w.-]+)*\.json)"
_JSON_CLAIM = re.compile(_JSON_FILE + r" is valid JSON")
_JSON_TOOL = re.compile(r"python3? -m json\.tool " + _JSON_FILE)
_JSON_NODE = re.compile(
    rf'''node -e "JSON\.parse\(require\('fs'\)\.readFileSync\('{_JSON_FILE}',\s*'utf8'\)\);?"'''
)
_GIT_REVISION_CHANGE = re.compile(
    r"\bgit(?:\.exe)?\s+(?:(?:-C|-c|--git-dir|--work-tree|--namespace)\s+"
    r'''(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s;|&]+)\s+|(?:--[\w-]+(?:=[^\s;|&]+)?)\s+)*'''
    r"(?:checkout|switch|reset|commit|merge|rebase|pull|cherry-pick|revert|am|bisect|update-ref|symbolic-ref|stash\s+branch)\b",
    re.I,
)


def git_revision_change(command: object) -> bool:
    """Identify ordinary Git invocations that may invalidate the worker's revision."""
    return isinstance(command, str) and _GIT_REVISION_CHANGE.search(command) is not None


def _pytest_node(node: str) -> str:
    """Unify ./, repeated separators and Windows paths without resolving .. or folding case."""
    path, selector = node.split("::", 1)
    return PurePosixPath(path.replace("\\", "/")).as_posix() + "::" + selector


@dataclass(frozen=True)
class Predicate:
    description: str
    target: str
    expected: bool
    needs_src: bool = False


def _predicate(claim: str) -> Predicate | None:
    test = _TEST_CLAIM.fullmatch(claim)
    if test:
        node = _pytest_node(test[1])
        return Predicate(claim.replace(test[1], node), node, test[2] not in ("fails", "failed"), bool(test[3]))
    document = _JSON_CLAIM.fullmatch(claim)
    if document and ".." not in PurePosixPath(document[1]).parts:
        path = str(PurePosixPath(document[1]))
        return Predicate(f"{path} is valid JSON", "json/" + _digest(path), True)
    return None


@dataclass(frozen=True)
class Observation:
    kind: str
    origin: str
    value: str
    passed: bool | None = None
    pythonpath_src: bool = False
    method_id: str | None = None


def _observations(command: str, output: str, success: bool, call_id: str):
    read = _READ.fullmatch(command)
    if read and success:
        path = read[1].replace("\\", "/").removeprefix("./")
        yield Observation("repeat", "file/" + _digest(path, output), output)
    elif _PYTEST.fullmatch(command):
        results = _RESULT.findall(output.replace("\r", ""))
        # Quiet runs have no per-node line. Only a single explicitly selected
        # node with an unambiguous one-test summary can stand in for it.
        selected = [arg for arg in command.split() if re.fullmatch(_NODE, arg)]
        if not results and len(selected) == 1 and re.fullmatch(
            r"(?:(?:python3? -m )?pytest) (?:-q )?" + re.escape(selected[0]) + r"(?: -q)?", command
        ):
            summary = re.search(r"(?m)^=*\s*1 (passed|failed) in [\d.]+s[ =]*\r?$", output)
            if summary and (summary[1] == "passed") == success:
                results = [(selected[0], summary[1].upper())]
        for node, status in results:
            passed = status == "PASSED"
            # A failing suite can include passing nodes; a successful suite
            # cannot substantiate a FAILED result.
            if passed or not success:
                node = _pytest_node(node)
                yield Observation("check", "pytest/" + _digest(call_id, node), node, passed,
                                  command.startswith(("$env:PYTHONPATH=", "PYTHONPATH=")),
                                  "pytest/" + _digest(node))
    else:
        # Distinct parser implementations. Treat I/O errors, missing runtimes
        # and arbitrary scripts as inconclusive, not evidence of invalid JSON.
        for parser, pattern, error in (
            ("python-json", _JSON_TOOL, r"^.*: line \d+ column \d+ \(char \d+\)"),
            ("node-json", _JSON_NODE, r"^SyntaxError: .*(?:JSON|Unexpected token)"),
        ):
            match = pattern.fullmatch(command)
            if match and ".." not in PurePosixPath(match[1]).parts:
                if success or re.search(error, output, re.M):
                    target = "json/" + _digest(str(PurePosixPath(match[1])))
                    yield Observation("check", "json/" + _digest(call_id), target, success, method_id=parser)
                return


def _codex_command(item: dict, cwd: str | None) -> str:
    if item.get("type") == "function_call" and item.get("name") == "exec_command":
        args = _object(item.get("arguments"))
        if args.get("workdir") not in (None, ".", cwd):
            return ""
        return args.get("cmd", "")
    if item.get("type") == "custom_tool_call" and item.get("name") == "exec":
        match = _EXEC.fullmatch(str(item.get("input", "")).strip())
        if match:
            try:
                return json.loads(match[1])
            except ValueError:
                return ""
    return ""


def _codex_result(output) -> tuple[str, int | None]:
    if isinstance(output, list) and output:
        output = _object(output[-1]).get("text")
    data = _object(output)
    if data:
        return data.get("output"), data.get("exit_code", _object(data.get("metadata")).get("exit_code"))
    if isinstance(output, str):
        match = re.search(r"(?m)^Process exited with code ([01])\r?\n(?:Original token count: \d+\r?\n)?Output:\r?\n", output)
        if match:
            return output[match.end():], int(match[1])
    return "", None


def _records(source: str, raw: str, *, occurrence_starts: dict[int, int], cwd: str | None):
    """Normalize child-local messages and paired host calls in delivery order."""
    pending: dict[str, str] = {}
    lines = raw.splitlines()
    for index, line in enumerate(lines):
        if index in occurrence_starts:
            yield "source", occurrence_starts[index]
        row = _object(line)
        if source == "codex_rollout":
            item = _object(row.get("payload"))
            if row.get("type") == "event_msg" and item.get("type") == "task_started":
                pending.clear()
                yield "boundary", None
            if row.get("type") != "response_item":
                continue
            call = item.get("call_id")
            if isinstance(call, str) and call:
                command = _codex_command(item, cwd)
                if isinstance(command, str) and command:
                    pending[call] = command.strip()
                elif item.get("type") in ("function_call_output", "custom_tool_call_output") and call in pending:
                    output, code = _codex_result(item.get("output"))
                    command = pending.pop(call)
                    if isinstance(output, str) and type(code) is int and code in (0, 1):
                        for obs in _observations(command, output, code == 0, call):
                            yield "observation", obs
            if item.get("type") != "message":
                continue
        else:
            content = _object(row.get("message")).get("content")
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    if row.get("type") == "assistant" and block.get("type") == "tool_use":
                        call = block.get("id")
                        args = _object(block.get("input"))
                        if isinstance(call, str) and call:
                            if block.get("name") == "Read" and isinstance(args.get("file_path"), str):
                                pending[call] = "cat " + args["file_path"]
                            elif block.get("name") == "Bash" and isinstance(args.get("command"), str):
                                pending[call] = args["command"].strip()
                    if row.get("type") == "user" and block.get("type") == "tool_result":
                        call = block.get("tool_use_id")
                        if isinstance(call, str) and call in pending:
                            command = pending.pop(call)
                            output = block.get("content")
                            if isinstance(output, list):
                                output = "\n".join(b["text"] for b in output if isinstance(b, dict)
                                                   and b.get("type") == "text" and isinstance(b.get("text"), str))
                            if isinstance(output, str):
                                if command.startswith("cat "):
                                    output = re.sub(r"(?m)^\s*\d+→", "", output)
                                for obs in _observations(command, output, not block.get("is_error"), call):
                                    yield "observation", obs
            if row.get("type") not in ("user", "assistant"):
                continue
        yield from turns_from_source(source, line)


def _matches(claim: str, text: str) -> bool:
    # Don't bind a positive substring inside a negation, question or different claim.
    for sentence in re.split(r"\n|(?<=[.!?])\s+", text):
        normalized = _normal(sentence)
        if normalized == claim:
            return True
        predicate = _predicate(normalized)
        if predicate and predicate.description == claim:
            return True
    return False


def _occurrence_starts(conn: sqlite3.Connection, evidence: RawEvidence) -> dict[int, int]:
    """Map reconstructed transcript lines back to their stored occurrence IDs."""
    chain = []
    occurrence: RawEvidence | None = evidence
    while occurrence is not None:
        chain.append((occurrence.id, len(occurrence.content.decode("utf-8", errors="replace").splitlines())))
        occurrence = (load_evidence(conn, occurrence.prev_evidence_id)
                      if occurrence.prev_evidence_id is not None else None)
    starts = {}
    index = 0
    for source, count in reversed(chain):
        starts[index] = source
        index += count
    return starts


def _reports(evidence: RawEvidence, raw: str, claims: dict[int, str], checks: list[Observation],
             occurrence_starts: dict[int, int]):
    observations: list[tuple[Observation, int]] = []
    parent = evidence.metadata["swarm_parent"]
    source_id = evidence.id
    for role, value in _records(evidence.source_type, raw, occurrence_starts=occurrence_starts,
                                cwd=evidence.metadata.get("swarm_cwd")):
        if role == "source":
            source_id = value
        elif role == "boundary":
            observations.clear()
        elif role == "user":
            observations = [(Observation("repeat", "brief/" + _digest(parent, value), value), source_id)]
        elif role == "observation":
            observations.append((value, source_id))
            if source_id == evidence.id and value.kind == "check":
                checks.append(value)
        elif source_id == evidence.id and role == "assistant":
            for event_id, claim in claims.items():
                if not claim or not _matches(claim, value):
                    continue
                predicate = _predicate(claim)
                found = False
                for obs, observed_at in observations:
                    if obs.kind == "repeat" and _matches(claim, obs.value):
                        yield event_id, "repeat", obs.origin, "support", None, observed_at
                        found = True
                    elif (obs.kind == "check" and predicate and predicate.target == obs.value
                          and (not predicate.needs_src or obs.pythonpath_src)):
                        outcome = "support" if predicate.expected == obs.passed else "dispute"
                        yield event_id, "check", obs.origin, outcome, obs.method_id, observed_at
                        found = True
                if not found:
                    yield event_id, "unknown", None, "support", None, source_id


def capture_reports(conn: sqlite3.Connection, evidence: RawEvidence, raw: str) -> None:
    """Replaying a committed merge can safely finish a partially reported job."""
    parent = evidence.metadata.get("swarm_parent")
    if not parent:
        return
    sha = evidence.metadata.get("head_sha")
    scope = swarm_scope(evidence.project_id, evidence.source_type, parent, sha, evidence.metadata.get("swarm_cwd"))
    rows = conn.execute(
        """SELECT e.id, e.event_type, e.payload, e.captured_at_sha
           FROM event_provenance p JOIN events e ON e.id=p.event_id
           WHERE p.raw_evidence_id=? AND e.project_id=? AND e.archived=0 AND e.superseded_by IS NULL""",
        (evidence.id, evidence.project_id),
    )
    claims = {}
    for row in rows:
        payload = _object(row["payload"])
        if (row["event_type"] in CLAIM_TYPES and row["captured_at_sha"] == sha
                and payload.get("swarm_scope") == scope):
            claims[row["id"]] = _normal(payload.get("description") or "")
    if not claims and not any(marker in raw for marker in ("pytest", "json.tool", "JSON.parse")):
        return
    checks: list[Observation] = []
    local = dict.fromkeys(_reports(evidence, raw, claims, checks, _occurrence_starts(conn, evidence)))
    for eid, kind, origin, outcome, method_id, source_id in local:
        _attach(conn, evidence, source_id, evidence.session_id, eid, kind, origin, outcome, method_id)

    if checks:
        with conn:
            conn.executemany(
                """INSERT OR IGNORE INTO swarm_observations
                   (scope, node, origin_id, source_evidence_id, passed, pythonpath_src, method_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                [(scope, obs.value, obs.origin, evidence.id, obs.passed, obs.pythonpath_src, obs.method_id)
                 for obs in checks],
            )
    if checks or any(_predicate(text) for text in claims.values()):
        _reconcile(conn, evidence, scope, claims)


def _reconcile(conn: sqlite3.Connection, evidence: RawEvidence, scope: str,
               claims: dict[int, str]) -> None:
    """Join newly observed checks with old claims and new claims with older checks.

    Different workers can finish in either order. Within one worker only the
    ordered, same-turn matches from _reports qualify.
    """
    rows = conn.execute(
        """SELECT e.id, e.payload, e.session_id FROM events e
           WHERE e.project_id=? AND e.event_type='CONSTRAINT_SOFT'
             AND e.archived=0 AND e.superseded_by IS NULL AND e.decision_key=''""",
        (evidence.project_id,),
    ).fetchall()
    for row in rows:
        payload = _object(row["payload"])
        if payload.get("swarm_scope") != scope or payload.get("provenance") != "worker_test":
            continue
        predicate = _predicate(payload["description"])
        if not predicate:
            continue
        observations = conn.execute(
            """SELECT o.*, s.session_id FROM swarm_observations o
               JOIN raw_evidence s ON s.id=o.source_evidence_id
               WHERE o.scope=? AND o.node=? AND s.session_id!=?
                 AND (o.source_evidence_id=? OR ?) AND (o.pythonpath_src OR NOT ?)""",
            (scope, predicate.target, row["session_id"], evidence.id,
             row["id"] in claims, predicate.needs_src),
        ).fetchall()
        for obs in observations:
            _attach(conn, evidence, obs["source_evidence_id"], obs["session_id"], row["id"],
                    "check", obs["origin_id"], "support" if predicate.expected == obs["passed"] else "dispute",
                    obs["method_id"])


def _attach(conn: sqlite3.Connection, evidence: RawEvidence, source_id: int, worker: str,
            eid: int, kind: str, origin: str | None, outcome: str, method_id: str | None) -> None:
    report = "auto/" + _digest(evidence.source_type, evidence.metadata["swarm_parent"], worker, origin, outcome)
    try:
        record_report(conn, evidence.project_id, eid, report_id=report, kind=kind,
                      origin_id=origin, outcome=outcome, source_evidence_id=source_id, method_id=method_id)
    except ValueError:
        # A correction may win while we parse. Never redirect to its successor.
        return
