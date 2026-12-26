"""Apply checkout scope and claim authority before delivering worker memory."""
from __future__ import annotations

import json
import sqlite3
import subprocess
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from cognikernel.model import CLAIM_TYPES, is_worker_proposal
from cognikernel.storage.connection import project_paths_equivalent, project_scope_paths
from cognikernel.storage.reports import verifications

if TYPE_CHECKING:
    from cognikernel.storage.projections import Projection


@dataclass(frozen=True)
class ClaimDelivery:
    revision: str | None
    verification_current: bool
    reason: str | None = None
    siblings: tuple[int, ...] = ()
    worktree_changed: bool = False

    @property
    def eligible(self) -> bool:
        return self.reason is None

    def label(self) -> str:
        revision = f"recorded revision {self.revision}" if self.revision else "revision unknown"
        if self.worktree_changed:
            revision += ", worktree changed"
        elif self.revision and not self.verification_current:
            revision += ", applicability unconfirmed"
        return f" [worker proposal, {revision}]"


def _checkout(project_path: str | Path | None) -> tuple[str | None, bool]:
    if project_path is None:
        return None, False
    try:
        prefix = ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "-C", str(project_path)]
        status = subprocess.run(
            [*prefix, "status", "--porcelain=v2", "--branch", "-z", "--untracked-files=normal"],
            capture_output=True, timeout=2, check=True,
        )
        records = status.stdout.split(b"\0")
        head = next((line.split()[-1] for line in records if line.startswith(b"# branch.oid ")), b"")
        if len(head) not in (40, 64):
            return None, False
        return head.decode("ascii"), not any(line and not line.startswith(b"# ") for line in records)
    except (OSError, subprocess.SubprocessError):
        return None, False


def _topic_overlap(key: str, left: str, right: str) -> bool:
    if " " in key:
        return True
    l_terms, r_terms = set(left.split()), set(right.split())
    return bool(l_terms | r_terms) and len(l_terms & r_terms) / len(l_terms | r_terms) >= 0.3


def read_claim_delivery(
    conn: sqlite3.Connection, project_id: str, project_path: str | Path | None = None,
) -> dict[int, ClaimDelivery]:
    """Return delivery policy for active worker claims in the caller's snapshot.

    A recorded commit can qualify a check for review. It says nothing about
    unrecorded working-tree contents at the time a worker ran the check.
    """
    rows = conn.execute(
        """SELECT e.id,e.payload,e.decision_key,e.captured_at_sha,
                  json_extract(raw.metadata,'$.swarm_parent') AS parent,
                  json_extract(raw.metadata,'$.swarm_cwd') AS cwd
           FROM events e
           LEFT JOIN raw_evidence raw ON raw.id=e.evidence_id AND raw.project_id=e.project_id
           WHERE e.project_id=? AND e.archived=0 AND e.superseded_by IS NULL
             AND (e.decision_key<>'' OR json_extract(e.payload,'$.swarm_scope') IS NOT NULL
                  OR json_extract(e.payload,'$.provenance')='worker_test'
                  OR json_extract(raw.metadata,'$.swarm_parent') IS NOT NULL)""",
        (project_id,),
    )
    human: dict[str, list[str]] = defaultdict(list)
    workers = []
    for row in rows:
        payload = json.loads(row["payload"])
        description = " ".join(str(payload.get("description") or "").casefold().split()).rstrip(".")
        key = row["decision_key"] or ""
        if is_worker_proposal(payload) or row["parent"]:
            workers.append((row, payload, key, description))
        elif key and payload.get("authority") == "user_stated":
            human[key].append(description)
    if not workers:
        return {}

    revision, clean = _checkout(project_path) if any(row["captured_at_sha"] for row, *_ in workers) else (None, False)
    checkout = project_scope_paths(project_path)[-1] if project_path is not None else None
    deliveries: dict[int, ClaimDelivery] = {}
    by_topic: dict[str, list[tuple[int, str, str | None]]] = defaultdict(list)
    by_check: dict[tuple[str, str | None, str | None], list[int]] = defaultdict(list)
    by_predicate: dict[tuple[str, bool, str | None], list[tuple[int, bool, str | None]]] = defaultdict(list)
    for row, payload, key, description in workers:
        event_id = row["id"]
        recorded = (row["captured_at_sha"] or "").lower() or None
        cwd = row["cwd"]
        other_checkout = bool(cwd and checkout and not project_paths_equivalent(project_scope_paths(cwd)[-1], checkout))
        current = bool(cwd and recorded and recorded == revision and clean and not other_checkout)
        reason = None
        if other_checkout or (recorded and revision and not revision.startswith(recorded)):
            reason = "other_revision"
        elif key and any(_topic_overlap(key, description, decision) for decision in human[key]):
            reason = "human_decision"
        deliveries[event_id] = ClaimDelivery(recorded, current, reason, worktree_changed=bool(revision and not clean))
        if reason is not None:
            continue
        if key:
            by_topic[key].append((event_id, description, recorded))
        elif payload.get("provenance") == "worker_test" and description:
            by_check[description, recorded if revision else None, cwd].append(event_id)
            # Parse the original case-preserving target, not the topic's
            # normalized display text. Test node paths can be case-sensitive.
            from cognikernel.integration.swarm import _predicate

            if predicate := _predicate(str(payload["description"])):
                by_predicate[predicate.target, predicate.needs_src, cwd].append((event_id, predicate.expected, recorded))

    for key, group in by_topic.items():
        for event_id, description, recorded in group:
            siblings = tuple(sorted(
                other for other, value, other_revision in group
                if value != description and (recorded == other_revision or None in (recorded, other_revision))
                and _topic_overlap(key, description, value)
            ))
            if siblings:
                deliveries[event_id] = replace(deliveries[event_id], reason="conflict", siblings=siblings)

    for group in by_predicate.values():
        for event_id, expected, recorded in group:
            siblings = tuple(sorted(
                other for other, opposite, other_revision in group
                if opposite != expected and (recorded == other_revision or None in (recorded, other_revision))
            ))
            if siblings:
                deliveries[event_id] = replace(deliveries[event_id], reason="conflict", siblings=siblings)

    duplicate_checks = [[eid for eid in ids if deliveries[eid].eligible] for ids in by_check.values()]
    duplicate_checks = [ids for ids in duplicate_checks if len(ids) > 1]
    if duplicate_checks:
        summaries = verifications(conn, project_id, event_ids=[eid for ids in duplicate_checks for eid in ids])
        for ids in duplicate_checks:
            dissent = {eid for eid in ids if eid in summaries and summaries[eid].disputes}
            # Prefer seeing dissent across swarms. Never combine check credit.
            if dissent:
                for eid in ids:
                    if eid not in dissent:
                        deliveries[eid] = replace(deliveries[eid], reason="duplicate")
    return deliveries


def claim_delivery_notice(deliveries: dict[int, ClaimDelivery]) -> str:
    reasons = {entry.reason for entry in deliveries.values()}
    messages = []
    if "conflict" in reasons:
        messages.append("Conflicting worker proposals withheld. Review alternatives with cognikernel why.")
    if "other_revision" in reasons:
        messages.append("Worker claims from another revision or checkout are available in cognikernel why.")
    return "\n".join(f"[CogniKernel] {message}" for message in messages)


def qualify_projection(projection: Projection, deliveries: dict[int, ClaimDelivery]) -> Projection:
    """Remove withheld claims and keep worker proposals out of policy sections."""
    from cognikernel.compression.weights import BASE_WEIGHT, TYPE_MULTIPLIER, repetition_factor
    from cognikernel.model import Verification

    proposals = []

    def select(records: list[dict]) -> list[dict]:
        ordinary = []
        for record in records:
            delivery = deliveries.get(record["id"])
            if delivery is None and not record.get("worker_proposal"):
                ordinary.append(record)
                continue
            if delivery is None or not delivery.eligible or record["event_type"] not in CLAIM_TYPES:
                continue
            label = delivery.label()
            kind = record["event_type"]
            weight = record["weight"] * (
                BASE_WEIGHT["CONSTRAINT_SOFT"] * TYPE_MULTIPLIER["CONSTRAINT_SOFT"]
                / (BASE_WEIGHT[kind] * TYPE_MULTIPLIER[kind])
            )
            verification = record.get("verification", {})
            if not delivery.verification_current:
                weight /= repetition_factor(1 + Verification(**verification).credit)
                if verification.get("disputes"):
                    label += " [disputed at capture]"
                verification = {}
            payload = {**record["payload"]}
            payload["description"] = (payload.get("description") or "") + label
            proposals.append({
                **record, "event_type": "CONSTRAINT_SOFT", "payload": payload,
                "verification": verification, "weight": weight, "mention_count": 1,
            })
        return ordinary

    hard = select(projection.hard_constraints)
    graveyard = select(projection.graveyard)
    decisions = select(projection.ranked_decisions)
    threads = select(projection.active_threads)
    components = select(list(projection.component_map.values()))
    return replace(
        projection, hard_constraints=hard, graveyard=graveyard, active_threads=threads,
        ranked_decisions=sorted(decisions + proposals, key=lambda rec: rec["weight"], reverse=True),
        component_map={rec["payload"]["path"]: rec for rec in components},
        claim_review=claim_delivery_notice(deliveries),
    )
