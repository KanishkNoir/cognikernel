"""Extraction pipeline orchestrator — Stage 2.

extract_session() is a pure transformation: no database I/O.
persist_events() writes the result to the storage layer.

Backpressure thresholds (from ARCHITECTURE.md §6):
  ≤ 500 KB  — process in foreground
  > 500 KB  — process last 500 KB in foreground; older content deferred
  > 5 MB    — hard cap: extract only the last 5 MB tail
"""
from __future__ import annotations

import contextvars
import logging
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field

from cognikernel.quality.detectors import FRAGMENT_DEMOTE, MEMORY_META_DEMOTE
from cognikernel.storage.events import Event, insert_event, insert_extraction_failure

_log = logging.getLogger("cognikernel.extraction")

# Freeze the selected mode for the duration of each extraction.
_EXTRACTOR_OVERRIDE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "cognikernel_extractor_override", default=None
)

_FOREGROUND_BYTES = 500 * 1_024          # 500 KB
_HARD_CAP_BYTES   = 5 * 1_024 * 1_024   # 5 MB


@dataclass
class SessionMetadata:
    project_id: str
    session_id: str
    started_at: int   # Unix milliseconds
    ended_at: int     # Unix milliseconds
    # Absolute path of the project checkout. Optional because not every caller
    # knows it; when None, absolute paths in the transcript stay unresolvable
    # and are dropped, which is the pre-existing behaviour. Supplying it is what
    # lets file mentions written as absolute paths become components.
    project_root: str | None = None
    extraction_policy: dict | None = field(default=None, init=False, repr=False, compare=False)


def extract_session(
    transcript: str,
    session_meta: SessionMetadata,
    git_diff: str | None = None,
    extractor: str | None = None,
) -> list[Event]:
    """Extract structured events from a transcript and optional git diff.

    Pure transformation — call persist_events() to write to the database.

    `extractor` selects the Stage-2 backend (legacy | v1 | v1-broad | v2 |
    v2-broad), normally `config.extractor`. The `COGNIKERNEL_EXTRACTOR` env var, when
    set, overrides it (ops/test escape hatch). None means "use the env var, else
    legacy" — the historical behavior.
    """
    # Lazy imports avoid circular-import issues at module load time.
    from cognikernel.extraction.tokenize import tokenize
    from cognikernel.extraction.trie import get_scanner
    from cognikernel.extraction.windowing import extract_events_from_matches
    from cognikernel.extraction.classifier import classify_event
    from cognikernel.extraction.hashing import compute_content_hash
    from cognikernel.extraction.git_augment import extract_git_events, cross_reference_signals

    mode = select_extractor_mode(extractor)
    token = _EXTRACTOR_OVERRIDE.set(mode)
    try:
        session_meta.extraction_policy = {
            "configured_mode": extractor or "legacy",
            "requested_mode": mode,
            "effective_mode": "legacy",
        }
        if mode not in {"legacy", "v1", "v2", "v1-broad", "v2-broad"}:
            session_meta.extraction_policy["fallback"] = "unsupported_mode"
        events = _extract_session_impl(
            transcript, session_meta,
            tokenize, get_scanner, extract_events_from_matches,
            classify_event, compute_content_hash,
        )
        if git_diff:
            try:
                git_events = extract_git_events(
                    git_diff, session_meta.project_id, session_meta.session_id
                )
                events = cross_reference_signals(events, git_events)
                events.extend(git_events)
            except Exception as exc:
                _log.warning(
                    "git augmentation failed",
                    extra={"session_id": session_meta.session_id, "error": str(exc)},
                )
        return events
    finally:
        _EXTRACTOR_OVERRIDE.reset(token)


def _extract_session_impl(
    transcript: str,
    session_meta: SessionMetadata,
    tokenize,
    get_scanner,
    extract_events_from_matches,
    classify_event,
    compute_content_hash,
) -> list[Event]:
    transcript = _apply_size_limits(transcript, session_meta)
    events: list[Event] = []

    # ── Transcript extraction ─────────────────────────────────────────────────
    sentences: list = []
    try:
        from cognikernel.extraction.file_mentions import extract_file_mention_events
        from cognikernel.extraction.normalize import normalize_description
        from cognikernel.extraction.patterns import extract_table_prefixes, scan_patterns
        from cognikernel.extraction.sanitize import sanitize_description
        from cognikernel.extraction.windowing import extract_co_captures
        sentences = tokenize(transcript)

        # Capture structured facts from code and tables before prose filtering.
        # Both extraction paths include them, regardless of model availability.
        from cognikernel.extraction.schema_decisions import extract_schema_decisions
        structured_events = extract_schema_decisions(sentences, session_meta)
        structured_events.extend(
            extract_table_prefixes(sentences, session_meta.project_id, session_meta.session_id)
        )

        # Broad mode: the head classifies EVERY prose sentence — high-recall candidate
        # gen + high-precision learned filter. v1-broad uses the frozen head; v2-broad
        # uses the SetFit fine-tuned head (salience_v2). Gated behind COGNIKERNEL_EXTRACTOR.
        mode = _extractor_mode()
        if mode in ("v1-broad", "v2-broad"):
            head = _head_module()
            if head.is_available():
                broad = _extract_via_head(sentences, session_meta, head)
                if broad is not None:
                    _record_head_policy(session_meta, mode, head)
                    broad.extend(extract_file_mention_events(
                        sentences, session_meta.project_id, session_meta.session_id,
                        project_root=session_meta.project_root))
                    broad.extend(structured_events)
                    return broad
                session_meta.extraction_policy["fallback"] = "head_inference_unavailable"
            else:
                session_meta.extraction_policy["fallback"] = "head_unavailable"

        matches   = get_scanner().scan(sentences, transcript)
        raw       = extract_events_from_matches(
            sentences, matches,
            session_meta.project_id, session_meta.session_id,
        )
        # A-3: pattern-with-capture events run in parallel with the trie.
        # They use the same sentence list but their own scan algorithm so
        # captured subjects can ride along in the payload.
        pattern_events = scan_patterns(
            sentences, session_meta.project_id, session_meta.session_id,
        )
        # Pattern events skip the trie's structural-label filter (already
        # excluded by shape guards) but DO need sanitization + classification.
        # Drop any whose description sanitizes to empty (a matched token with no
        # recallable context is noise, not a fact).
        _sanitized: list = []
        for pe in pattern_events:
            pe.payload["description"] = sanitize_description(pe.payload["description"])
            if pe.payload["description"].strip():
                _sanitized.append(pe)
        pattern_events = _sanitized

        # A-4: co-capture the assistant's reply when a USER trie match landed.
        # These produce CONSTRAINT_SOFT events tagged
        # `authority=assistant_answer_to_user_question`, which the renderer
        # routes to a Pending Confirmation section.
        cocapture_events = extract_co_captures(
            sentences, matches,
            session_meta.project_id, session_meta.session_id,
        )

        combined = raw + pattern_events + cocapture_events
        # v1 B: the learned salience head filters NOISE out of the candidate set
        # and re-assigns the type. Falls back to the keyword classifier if the
        # head/model is unavailable, so extraction never breaks.
        classified = None
        if mode in ("v1", "v2"):
            head = _head_module()
            if head.is_available():
                classified = _filter_and_retype_with_head(combined, head)
                if classified is not None:
                    _record_head_policy(session_meta, mode, head)
                else:
                    session_meta.extraction_policy["fallback"] = "head_inference_unavailable"
            else:
                session_meta.extraction_policy["fallback"] = "head_unavailable"
        if classified is None:
            classified = [classify_event(e) for e in combined]
        from cognikernel.extraction.triple import augment_with_triple
        for e in classified:
            # A-1: strip prompt-verb prefixes BEFORE hashing so equivalent
            # descriptions normalize to the same content_hash, enabling dedup.
            desc = e.payload.get("description", "")
            e.payload["description"] = normalize_description(desc)
            e.content_hash = compute_content_hash(
                e.event_type, e.payload["description"]
            )
            augment_with_triple(e)
        events.extend(classified)

        mention_events = extract_file_mention_events(
            sentences, session_meta.project_id, session_meta.session_id,
            project_root=session_meta.project_root,
        )
        events.extend(mention_events)
        events.extend(structured_events)
    except Exception as exc:
        # Propagate (M4): swallowing here acked the job through COMPLETED with
        # zero events — a genuinely broken extractor silently lost every
        # session's memory and the EXTRACTOR_BUG dead-letter class could never
        # fire. The evidence is durable; callers fail_job() and the job becomes
        # replayable once the bug is fixed. Git augmentation stays
        # fail-open — it is auxiliary signal, not the session's memory.
        _log.error(
            "transcript extraction failed",
            extra={"session_id": session_meta.session_id, "error": str(exc)},
        )
        raise

    return events


# ── v1 B: learned salience head path ─────────────────────────────────────────

_THREAD_CLOSE_VERB = re.compile(
    r"\b(done|closed|complete|completed|finished|shipped|merged|resolved)\b",
    re.IGNORECASE,
)


def _extractor_mode() -> str:
    """legacy | v1 | v1-broad | v2 | v2-broad.

    Resolution order: COGNIKERNEL_EXTRACTOR env var (ops/test override) > the per-call
    selection from extract_session(extractor=...) (normally config.extractor) >
    legacy. v1* uses the frozen-backbone head (salience); v2* uses the SetFit
    fine-tuned head (salience_v2). Plain modes filter legacy candidates; -broad
    classifies all sentences.
    """
    return _EXTRACTOR_OVERRIDE.get() or select_extractor_mode(None)


def select_extractor_mode(configured: str | None) -> str:
    env = os.environ.get("COGNIKERNEL_EXTRACTOR")
    if env:
        return env.lower()
    return configured.lower() if configured else "legacy"


def _head_module():
    """The salience head module for the current mode: salience_v2 for v2*, else salience."""
    if _extractor_mode() in ("v2", "v2-broad"):
        from cognikernel.extraction import salience_v2
        return salience_v2
    from cognikernel.extraction import salience
    return salience


def _record_head_policy(meta: SessionMetadata, mode: str, head) -> None:
    fingerprint = getattr(head, "loaded_fingerprints", None)
    meta.extraction_policy.update(
        effective_mode=mode,
        artifacts=fingerprint() if fingerprint is not None else {},
        context_input=getattr(head, "expects_context", lambda: False)(),
    )


_MIN_CONTENT_WORDS = 4
_CONTENT_WORD_RE = re.compile(r"[a-z0-9]{3,}")

# R1 — memory-meta self-reference: the assistant narrating CogniKernel's OWN memory
# ("the session context has…", "the recall surfaces…") rather than stating a project
# fact. The predicate lives in quality.detectors.is_memory_meta, a leaf, so the ranking
# can read it too. We DEMOTE (not drop): real facts survive via their canonical
# (non-meta) capture. The ranking applies the memory-meta demote itself (the
# quality factor in compression.weights); multiplying the stored weight here only
# brings archival forward, because the composite ranking never reads the stored
# weight. Fragments no longer lower rank (research/fixes/heuristics_audit_2026-09-13.md).
_META_DEMOTE = MEMORY_META_DEMOTE  # memory-meta sentences
_FRAG_DEMOTE = FRAGMENT_DEMOTE     # context-dependent fragments (J5.2), stored weight only

# Deterministic backstop for label-value facts ("Max attempts: 2 (...)",
# "Recovery window: 30 s", "Open threshold: 3 ..."). The salience head was not
# trained on this register and argmaxes it to NOISE, yet these lines carry the
# numerically-precise decisions recall probes target (GAMMA_CK_TEST S2-T3: the
# agent answered "no attempt count decided" because all three such lines were
# dropped). Uses tokenize.is_label_value_line (shared predicate) + a value-ish
# token requirement so bare prose with a leading clause-colon doesn't qualify.
_VALUEISH_RE = re.compile(r"\d|\btrue\b|\bfalse\b|\benabled\b|\bdisabled\b|\bnone\b|\balways\b|\bnever\b", re.I)
_LABEL_FACT_CONF = 0.45  # modest: deterministic floor, below head-confident events
_NEXT_THREAD_CONF = 0.45

# Labels that frame a reply or report a status rather than name a setting.
# "ANSWER: dead | 14 days" and "Verified: 13/13 tests pass" have the label-value
# shape, but they restate a fact already captured or report a transient result —
# the head was right to call them noise. In the 2026-09-12 micro benchmark every
# graded answer line was rescued this way and the top two Key decisions of the
# last session were answer lines. Measured on all 636 backstop-rescued claims in
# the local stores, these labels account for 17, all restatements or status
# reports. Deliberately short: excluding a label drops the line outright, and
# "So:", "Right now:" and "Result:" carried real facts in the same sweep.
_FRAMING_LABELS = frozenset({
    "answer", "answers", "summary", "verified", "full suite", "check in",
    "report", "report updated",
})


def is_label_value_fact(desc: str) -> bool:
    """The backstop's test: a "Label: value" line that names a setting and has a value."""
    from cognikernel.extraction.tokenize import is_label_value_line

    if not (is_label_value_line(desc) and _VALUEISH_RE.search(desc)):
        return False
    return desc.split(":", 1)[0].strip().lower() not in _FRAMING_LABELS


def _classify_head_batch(head, texts: list[str]):
    batch_classifier = getattr(head, "classify_scored_batch", None)
    try:
        scores = batch_classifier(texts) if callable(batch_classifier) else [
            head.classify_scored(text) for text in texts
        ]
    except Exception as exc:
        _log.warning("head.inference_failed: %s", type(exc).__name__)
        return [None] * len(texts)
    if len(scores) != len(texts):
        raise RuntimeError("salience head returned a different number of scores than inputs")
    return scores


def _extract_via_head(sentences: list, session_meta: SessionMetadata, head=None) -> list[Event] | None:
    """Broad mode: classify every prose sentence; keep non-NOISE as typed events.

    High-recall candidate generation (all prose, both roles) + the head as the
    salience filter and typer. `head` is the salience module (v1 or v2). Returns None
    if the model drops out mid-run.
    """
    if head is None:
        head = _head_module()
    from cognikernel.extraction.authority import default_authority_for_role
    from cognikernel.extraction.hashing import compute_content_hash
    from cognikernel.extraction.head_input import compose_head_input
    from cognikernel.extraction.normalize import normalize_description
    from cognikernel.extraction.sanitize import is_context_dependent_fragment, sanitize_description
    from cognikernel.extraction.triple import augment_with_triple
    from cognikernel.extraction.windowing import _is_structural_label
    from cognikernel.quality.detectors import declares_next_thread, is_memory_meta

    # P2: a context-trained head is fed "[role] prev || current"; a bare head gets
    # the sentence alone. The head declares its format so the two can't be mixed.
    use_context = getattr(head, "expects_context", lambda: False)()
    provenance = f"salience_{_extractor_mode()}".replace("-", "_")
    events: list[Event] = []
    seen: set[str] = set()
    prev_desc = ""  # previous prose sentence, for context composition
    candidates: list[tuple[object, str]] = []
    head_inputs: list[str] = []
    for s in sentences:
        if s.is_code_block:
            continue
        raw_text = s.text.strip()
        if not raw_text or _is_structural_label(raw_text):
            continue
        desc = sanitize_description(raw_text)
        if not desc or len(_CONTENT_WORD_RE.findall(desc.lower())) < _MIN_CONTENT_WORDS:
            continue
        # content_hash and the stored description stay BARE (desc); only the
        # CLASSIFICATION input is composed, so event identity is unchanged.
        head_input = compose_head_input(desc, s.role, prev_desc) if use_context else desc
        prev_desc = desc  # for the next sentence
        candidates.append((s, desc))
        head_inputs.append(head_input)

    scores = _classify_head_batch(head, head_inputs)
    if session_meta.extraction_policy is not None:
        session_meta.extraction_policy["scored_inputs"] = sum(
            bool(text.strip()) and score is not None for text, score in zip(head_inputs, scores)
        )
    for (s, desc), scored in zip(candidates, scores):
        if scored is None:
            return None
        label, conf = scored
        rescued_handoff = False
        if label == "NOISE":
            # An explicit user declaration establishes a thread even when the
            # head drops the sentence. Keep its named task and speaker.
            if s.role == "user" and declares_next_thread(desc):
                label, conf = "THREAD_OPEN", _NEXT_THREAD_CONF
                rescued_handoff = True
            elif is_label_value_fact(desc):
                label, conf = "DECISION", _LABEL_FACT_CONF
            else:
                continue
        if label == "THREAD":
            label = "THREAD_CLOSE" if _THREAD_CLOSE_VERB.search(desc) else "THREAD_OPEN"
        desc_norm = normalize_description(desc)
        if not desc_norm:
            continue
        # J5.2 — retype BEFORE hashing so event identity reflects the final type.
        # A context-dependent aside must never be budget-exempt mandatory.
        is_frag = is_context_dependent_fragment(desc_norm)
        if is_frag and label == "CONSTRAINT_HARD":
            label = "CONSTRAINT_SOFT"
        chash = compute_content_hash(label, desc_norm)
        if chash in seen:
            continue
        seen.add(chash)
        is_meta = is_memory_meta(desc)
        prov = (provenance + ("+explicit_handoff" if rescued_handoff else "")
                + ("+meta" if is_meta else "") + ("+frag" if is_frag else ""))
        weight = conf * (_META_DEMOTE if is_meta else 1.0) * (_FRAG_DEMOTE if is_frag else 1.0)
        ev = Event(
            project_id=session_meta.project_id,
            session_id=session_meta.session_id,
            event_type=label,
            payload={
                "description": desc_norm, "rationale": "", "confidence": conf,
                "source_role": s.role, "matched_phrase": "HEAD", "affected_files": [],
                "authority": default_authority_for_role(s.role), "provenance": prov,
            },
            content_hash=chash, weight=weight,
        )
        augment_with_triple(ev)
        events.append(ev)
    return events


def _filter_and_retype_with_head(events: list[Event], head=None) -> list[Event] | None:
    """Drop NOISE candidates and re-assign the type from the learned head (v1/v2).

    Candidate generation (trie + patterns + co-capture) stays as the high-recall
    front end; the head is the high-precision filter + typer over that curated
    set. This is robust to a modestly-sized head — it never has to judge the full
    sentence stream, only the already-surfaced candidates.

    Returns None if the model drops out mid-run so the caller falls back to the
    keyword classifier rather than silently losing the session.
    """
    if head is None:
        head = _head_module()
    from cognikernel.extraction.head_input import compose_head_input
    # Filter mode has no ordered prev sentence (it scores curated candidates), so a
    # context head gets role-only composition — the same "[role] text" shape the
    # frozen eval used, which is consistent with its training.
    use_context = getattr(head, "expects_context", lambda: False)()

    kept: list[Event] = []
    head_inputs: list[str] = []
    for e in events:
        desc = e.payload.get("description", "")
        head_input = compose_head_input(desc, e.payload.get("source_role", ""), "") if use_context else desc
        head_inputs.append(head_input)

    scores = _classify_head_batch(head, head_inputs)
    if any(scored is None for scored in scores):
        return None
    for e, scored in zip(events, scores):
        desc = e.payload.get("description", "")
        assert scored is not None
        label, conf = scored
        if label == "NOISE":
            continue
        if label == "THREAD":
            label = "THREAD_CLOSE" if _THREAD_CLOSE_VERB.search(desc) else "THREAD_OPEN"
        # J5.2 — same fragment contract as the broad path.
        from cognikernel.extraction.sanitize import is_context_dependent_fragment
        is_frag = is_context_dependent_fragment(desc)
        if is_frag and label == "CONSTRAINT_HARD":
            label = "CONSTRAINT_SOFT"
        e.event_type = label
        e.payload["confidence"] = conf
        suffix = "+head"
        from cognikernel.quality.detectors import is_memory_meta

        if is_memory_meta(desc):
            suffix += "+meta"
            e.weight = (e.weight or conf) * _META_DEMOTE
        if is_frag:
            suffix += "+frag"
            e.weight = (e.weight or conf) * _FRAG_DEMOTE
        e.payload["provenance"] = (e.payload.get("provenance", "") + suffix).lstrip("+")
        kept.append(e)
    return kept


def persist_events(
    events: list[Event],
    conn: sqlite3.Connection,
    session_meta: SessionMetadata | None = None,
    ground=None,
) -> list[int]:
    """Write extracted events to storage. Returns row IDs of inserted/updated rows.

    NOT the production write path. Every shipped caller (session_end,
    process_jobs, rebuild_from_raw) goes through delta.merge.execute_merge
    instead; this function survives for direct/simple use and tests. The
    quality gate runs in BOTH places — here for the direct path, and in
    execute_merge, which is the one that actually guards user sessions.

    `ground` is an optional GroundingContext for path referential integrity;
    when None, path checks are skipped and behaviour is unchanged.
    """
    from cognikernel.quality.gate import admit, apply_verdict
    from cognikernel.storage.quality_telemetry import record_verdict

    ids: list[int] = []
    for event in events:
        verdict = admit(event, ground)
        if verdict.rule_id:
            record_verdict(conn, event.project_id, event.session_id, verdict.rule_id)
        if verdict.action == "reject":
            _log.debug(
                "event rejected by quality gate",
                extra={"rule_id": verdict.rule_id, "note": verdict.note},
            )
            continue
        apply_verdict(event, verdict)
        try:
            ids.append(insert_event(conn, event))
        except Exception as exc:
            _log.error(
                "event persist failed",
                extra={"content_hash": event.content_hash, "error": str(exc)},
            )
            if session_meta is not None:
                try:
                    insert_extraction_failure(
                        conn,
                        project_id=event.project_id,
                        session_id=event.session_id,
                        stage="pipeline.persist",
                        error_message=str(exc),
                        raw_input_path="",
                    )
                except Exception:
                    pass
    return ids


# ── internals ────────────────────────────────────────────────────────────────

def _apply_size_limits(transcript: str, meta: SessionMetadata) -> str:
    encoded = transcript.encode("utf-8", errors="replace")
    if len(encoded) > _HARD_CAP_BYTES:
        _log.warning(
            "transcript exceeds 5 MB hard cap — truncating to tail",
            extra={"session_id": meta.session_id, "size_bytes": len(encoded)},
        )
        return encoded[-_HARD_CAP_BYTES:].decode("utf-8", errors="replace")
    return transcript
