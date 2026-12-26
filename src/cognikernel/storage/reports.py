"""Evidence supplied by a host about existing claims, never mined from prose."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections.abc import Iterable
from itertools import groupby

from cognikernel.model import CLAIM_TYPES, Verification


def swarm_scope(project_id: str, source: str, parent: str, head_sha: str | None, cwd: str | None) -> str:
    """Stable scope of sibling workers, using only the recorded host metadata.

    Keep the original worker-test digest so stored observations remain joinable.
    An absent revision stays distinct from every known commit.
    """
    key = json.dumps((project_id, source, parent, head_sha, cwd), ensure_ascii=True)
    return hashlib.sha256(key.encode()).hexdigest()[:32]


def record_report(
    conn: sqlite3.Connection, project_id: str, event_id: int, *,
    report_id: str, kind: str, origin_id: str | None = None, outcome: str = "support",
    source_evidence_id: int | None = None, method_id: str | None = None,
) -> bool:
    """Append an immutable report. Return False on an identical delivery retry."""
    if kind not in ("repeat", "check", "unknown") or outcome not in ("support", "dispute"):
        raise ValueError("Invalid report kind or outcome")
    if (kind == "unknown") != (origin_id is None):
        raise ValueError("Supply an origin for check or repeat, omit it for unknown")
    if method_id is not None and kind != "check":
        raise ValueError("Only checks can specify a verification method")
    identifiers = (report_id,) if origin_id is None else (report_id, origin_id)
    if method_id is not None:
        identifiers += (method_id,)
    for token in identifiers:
        if (not isinstance(token, str) or not token or len(token) > 256
                or not token.isprintable() or token != token.strip()):
            raise ValueError("Use a nonblank, printable identifier of at most 256 characters")

    with conn:
        # sqlite3 doesn't begin a transaction for a SELECT. Serialize the
        # liveness check with corrections and competing deliveries.
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        claim = conn.execute(
            "SELECT event_type, archived, superseded_by, payload, captured_at_sha "
            "FROM events WHERE id=? AND project_id=?",
            (event_id, project_id),
        ).fetchone()
        if not claim or claim["event_type"] not in CLAIM_TYPES:
            raise ValueError("Expected a decision, constraint or abandoned approach in this project")
        if claim["archived"] or claim["superseded_by"] is not None:
            raise ValueError("Cannot report against an archived or superseded claim")
        if source_evidence_id is not None:
            source = conn.execute(
                "SELECT source_type, metadata FROM raw_evidence WHERE id=? AND project_id=?",
                (source_evidence_id, project_id),
            ).fetchone()
            if source is None:
                raise ValueError("Report source must belong to this project")
            metadata = json.loads(source["metadata"])
            expected = json.loads(claim["payload"]).get("swarm_scope")
            if expected is not None or "swarm_parent" in metadata:
                parent = metadata.get("swarm_parent")
                sha = metadata.get("head_sha")
                if (not parent or claim["captured_at_sha"] != sha or expected != swarm_scope(
                    project_id, source["source_type"], parent, sha, metadata.get("swarm_cwd"),
                )):
                    raise ValueError("Report source does not match the worker claim scope")
        result = conn.execute(
            """INSERT INTO claim_reports(event_id, report_id, kind, origin_id, outcome, recorded_at,
                                         source_evidence_id, method_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(event_id, report_id) DO NOTHING""",
            (event_id, report_id, kind, origin_id, outcome, time.time_ns() // 1_000_000,
             source_evidence_id, method_id),
        )
        if not result.rowcount:
            prior = conn.execute(
                "SELECT kind, origin_id, outcome, method_id, source_evidence_id "
                "FROM claim_reports WHERE event_id=? AND report_id=?",
                (event_id, report_id),
            ).fetchone()
            if tuple(prior) != (kind, origin_id, outcome, method_id, source_evidence_id):
                raise ValueError("This report ID already identifies a different report")
            return False
        conn.execute(
            "UPDATE state_projections SET event_id_high_water=-1 WHERE project_id=?", (project_id,)
        )
    return True


def _summarize(rows: Iterable[sqlite3.Row]) -> Verification:
    """A shared method OR a shared origin links checks, including transitive links.

    Group origins using union-find. One run forwarded under two method names
    cannot create two independent sources, even when both names later recur.
    Missing methods never connect unrelated observations or earn credit.
    """
    origins: set[str] = set()
    first_run: dict[str, str] = {}
    parent: dict[str, str] = {}
    repeats = unknown = disputes = 0

    def root(origin: str) -> str:
        while origin != parent[origin]:
            parent[origin] = parent[parent[origin]]
            origin = parent[origin]
        return origin

    for row in rows:
        repeats += row["kind"] == "repeat"
        unknown += row["kind"] == "unknown"
        disputes += row["outcome"] == "dispute"
        if row["kind"] != "check" or row["outcome"] != "support":
            continue
        origin, method = row["origin_id"], row["method_id"]
        origins.add(origin)
        if method is not None:
            parent.setdefault(origin, origin)
            first = first_run.setdefault(method, origin)
            parent[root(origin)] = root(first)

    methods = len({root(origin) for origin in parent})
    return Verification(checks=len(origins), repeats=repeats, unknown=unknown, disputes=disputes,
                        methods=methods, reproductions=len(parent) - methods)


def verifications(
    conn: sqlite3.Connection, project_id: str, *,
    event_ids: list[int] | None = None, at_ms: int | None = None,
) -> dict[int, Verification]:
    """Group only within the exact event. Bound retrieval to the hits or as-of time."""
    params: list[str | int] = [project_id]
    where = "e.project_id=?"
    if event_ids is not None:
        if not event_ids:
            return {}
        where += f" AND r.event_id IN ({','.join('?' for _ in event_ids)})"
        params.extend(event_ids)
    if at_ms is not None:
        where += " AND r.recorded_at <= ?"
        params.append(at_ms)
    rows = conn.execute(
        f"""SELECT r.event_id, r.kind, r.origin_id, r.method_id, r.outcome
            FROM claim_reports r JOIN events e ON e.id=r.event_id
            WHERE {where} ORDER BY r.event_id""",
        params,
    )
    return {eid: _summarize(group) for eid, group in groupby(rows, key=lambda r: r["event_id"])}
