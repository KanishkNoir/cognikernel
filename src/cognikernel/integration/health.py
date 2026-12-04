"""Subsystem health checks — the diagnostic spine for fail-open (audit P3 / #66).

Fail-open keeps a session alive when a subsystem degrades, but without a health
surface a degraded subsystem looks identical to a healthy one — which is how
silent degradation (a missing FTS5 build, an embedding model that never loaded, a
queue full of dead-letters) read as "working" for a long time. These checks make
degradation legible: ``cognikernel doctor`` prints them and ``cognikernel doctor
--strict`` exits nonzero if any subsystem is unhealthy, so a pre-flight or CI can
catch what fail-open would otherwise hide.

Each check is itself fail-open (a probe that raises is reported as unhealthy, it
never crashes doctor).
"""
from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from cognikernel.config import EXPECTED_SCHEMA_VERSION, Config
from cognikernel.storage.migrations import NewerSchemaError, read_schema_version, require_supported_schema


@dataclass
class HealthCheck:
    name: str
    ok: bool
    detail: str


def check_config(project_path: str | None) -> HealthCheck:
    """Config files parse cleanly (global + project overlay).

    Config.load is fail-open per key — an invalid value degrades to the default
    with a WARNING that hooks swallow. Without this check, a typo'd
    `.cognikernel/config.toml` silently downgrades behavior (e.g. hook_policy back
    to advisory) with no visible signal anywhere.
    """
    from cognikernel.config import Config
    try:
        config, issues = Config.load_with_issues(project_path=project_path)
    except Exception as exc:
        return HealthCheck("config", False, f"config load failed ({exc})")
    if issues:
        return HealthCheck("config", False, "; ".join(issues))
    defaults = Config()
    unused = [
        name for name, field in [
            ("wal_warning_threshold_mb", "wal_warning_threshold_bytes"),
            ("query_injection_threshold", "query_injection_threshold"),
        ]
        if getattr(config, field) != getattr(defaults, field)
    ]
    detail = "global + project config parse clean"
    if unused:
        detail += " · unused overrides: " + ", ".join(unused)
    return HealthCheck("config", True, detail)


def check_schema_version(conn: sqlite3.Connection) -> HealthCheck:
    try:
        v = read_schema_version(conn)
        require_supported_schema(v)
    except NewerSchemaError as exc:
        return HealthCheck("schema", False, str(exc))
    except Exception as exc:
        return HealthCheck("schema", False, f"schema_version unreadable ({exc})")
    if v is None:
        return HealthCheck("schema", False, "schema_version missing")
    if v == EXPECTED_SCHEMA_VERSION:
        return HealthCheck("schema", True, f"v{v} (current)")
    return HealthCheck(
        "schema", False,
        f"v{v} != expected v{EXPECTED_SCHEMA_VERSION} — migrations not applied",
    )


def check_fts(conn: sqlite3.Connection) -> HealthCheck:
    try:
        from cognikernel.storage.fts import fts_available
        avail = fts_available(conn)
    except Exception as exc:
        return HealthCheck("fts5", False, f"probe failed ({exc})")
    if avail:
        return HealthCheck("fts5", True, "available (lexical retrieval active)")
    return HealthCheck(
        "fts5", False,
        "unavailable in this SQLite build — lexical retrieval axis is disabled",
    )


def check_embedding(config: Config) -> HealthCheck:
    if not config.embedding_enabled:
        return HealthCheck("embedding", True, "disabled by config (lexical-only)")
    try:
        from cognikernel.embedding import model
        if model.is_ready() or model.is_available():
            return HealthCheck("embedding", True, "model loaded")
        return HealthCheck(
            "embedding", False,
            "model failed to load — semantic recall falls back to lexical",
        )
    except Exception as exc:
        return HealthCheck(
            "embedding", False,
            f"model error ({exc}) — semantic recall falls back to lexical",
        )


def check_symbol_extraction() -> HealthCheck:
    try:
        from cognikernel.symbols.extractor import typescript_support_status
        ts_ok, ts_detail = typescript_support_status()
    except Exception as exc:
        return HealthCheck("symbols", False, f"probe failed ({exc})")
    if ts_ok:
        return HealthCheck("symbols", True, "python ast + typescript OK")
    return HealthCheck(
        "symbols", False,
        f"python ast OK; typescript unavailable — {ts_detail} "
        "(TS/JS files yield no symbol graph)",
    )


def check_worker_queue(conn: sqlite3.Connection, project_id: str) -> HealthCheck:
    try:
        from cognikernel.storage.jobs import list_jobs
        dead = len(list_jobs(conn, project_id, state="dead_lettered", limit=1000))
        retry = len(list_jobs(conn, project_id, state="retryable_failure", limit=1000))
    except Exception as exc:
        return HealthCheck("worker_queue", False, f"probe failed ({exc})")
    if dead == 0:
        return HealthCheck("worker_queue", True, f"no dead-letters ({retry} retryable)")
    return HealthCheck(
        "worker_queue", False,
        f"{dead} dead-lettered job(s) — extraction silently dropped; "
        "inspect failure_class and replay",
    )


def _encoder_engine_available() -> bool:
    """onnxruntime + tokenizers ride in transitively via the `embedding` extra
    (fastembed); a project can have model artifacts installed and still lack
    the runtime to load them if it only ran `uv sync` (core)."""
    import importlib.util
    return (
        importlib.util.find_spec("onnxruntime") is not None
        and importlib.util.find_spec("tokenizers") is not None
    )


def _install_location(override_env: str, head: str) -> Path:
    """Where a missing head should go: the explicit override, else where `install-heads` writes.

    The loaders fall back to a repo-checkout path when nothing is installed. In a pip
    install that path sits inside site-packages, so naming it sends users to the wrong
    place.
    """
    override = os.environ.get(override_env)
    if override:
        return Path(override)
    return Path(os.environ.get("COGNIKERNEL_DIR") or (Path.home() / ".cognikernel")) / "models" / head


def check_salience_head(config: Config) -> HealthCheck:
    """Is the fine-tuned salience_v2 encoder actually loadable?

    Status-only, like check_codex: not having the heads installed is a
    supported, fail-open mode (`cognikernel init` requests v2-broad by default
    for every new project, well before anyone has run `install-heads`), so
    this never fails --strict on its own. It exists purely so the gap between
    "the config asked for the fine-tuned path" and "it's actually running"
    is visible instead of silently falling back to legacy.
    """
    from cognikernel.extraction.pipeline import select_extractor_mode
    from cognikernel.utils.model_artifacts import describe_model_fingerprints, file_sha256, model_fingerprints

    mode = select_extractor_mode(config.extractor)
    if mode in ("v1", "v1-broad"):
        from cognikernel.extraction import salience
        if not salience._HEAD_PATH.is_file() or not _encoder_engine_available():
            return HealthCheck("salience_head", True, f"{mode} unavailable — extraction falls back to legacy")
        digest = file_sha256(salience._HEAD_PATH)
        return HealthCheck("salience_head", True, f"{mode} installed · head.npz sha256={digest or 'unverified'}")
    if mode not in ("v2", "v2-broad"):
        return HealthCheck(
            "salience_head", True,
            f"not requested (extractor={mode!r}) — legacy keyword path active",
        )
    try:
        from cognikernel.extraction import salience_v2
    except Exception as exc:
        return HealthCheck("salience_head", False, f"module import failed ({exc})")
    engine_ok = _encoder_engine_available()
    body_dir = salience_v2._body_dir()
    artifacts_ok = (
        salience_v2._HEAD_PATH.exists()
        and (body_dir / "body.onnx").exists()
        and (body_dir / "tokenizer.json").exists()
    )
    if artifacts_ok:
        body = describe_model_fingerprints("salience_v2", model_fingerprints(body_dir, refresh=True))
        if engine_ok:
            digest = file_sha256(salience_v2._HEAD_PATH)
            return HealthCheck(
                "salience_head", True,
                f"{mode} installed, loads from {body_dir} · {body} · head.npz sha256={digest or 'unverified'}",
            )
    if not artifacts_ok:
        return HealthCheck(
            "salience_head", True,
            f"not installed — extraction falls back to legacy "
            f"(run `cognikernel install-heads`; expected at "
            f"{_install_location('COGNIKERNEL_V2_BODY_DIR', 'salience_v2')})",
        )
    return HealthCheck(
        "salience_head", True,
        "weights present but onnxruntime/tokenizers not installed — extraction "
        f"falls back to legacy (run `uv sync --extra embedding`) · {body}",
    )


def check_supersession_head(config: Config) -> HealthCheck:
    """Is the fine-tuned supersession cross-encoder actually loadable?

    Status-only — see check_salience_head's docstring; the same fail-open
    reasoning applies (cross_encoder_supersession is also on by default from
    `cognikernel init`, ahead of `install-heads`).
    """
    if not config.cross_encoder_supersession:
        return HealthCheck(
            "supersession_head", True,
            "not requested (cross_encoder_supersession=false) — lexical/cosine gate active",
        )
    try:
        from cognikernel.delta import supersede_xenc
        from cognikernel.delta.supersede import cross_encoder_operating_point
        from cognikernel.utils.model_artifacts import describe_model_fingerprints, model_fingerprints
    except Exception as exc:
        return HealthCheck("supersession_head", False, f"module import failed ({exc})")
    engine_ok = _encoder_engine_available()
    body_dir = supersede_xenc._body_dir()
    artifacts_ok = (body_dir / "body.onnx").exists() and (body_dir / "tokenizer.json").exists()
    if artifacts_ok:
        digests = model_fingerprints(body_dir, cross_encoder=True, refresh=True)
        fingerprint = describe_model_fingerprints("supersession_xenc", digests)
    if artifacts_ok and engine_ok:
        inference_error = supersede_xenc.last_inference_error(config.cognikernel_dir)
        if inference_error:
            return HealthCheck(
                "supersession_head", False,
                f"installed at {body_dir}, but recent batch inference failed "
                f"({inference_error}) · {fingerprint}",
            )
        try:
            _, deployed_min = supersede_xenc.read_thresholds(body_dir)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return HealthCheck("supersession_head", False, f"threshold file invalid ({exc}) · {fingerprint}")
        minimum = cross_encoder_operating_point(deployed_min)
        return HealthCheck(
            "supersession_head", True,
            f"installed, loads from {body_dir} · deployed minimum {minimum:g} · {fingerprint}",
        )
    if not artifacts_ok:
        return HealthCheck(
            "supersession_head", True,
            f"not installed — supersession falls back to the lexical+cosine gate "
            f"(run `cognikernel install-heads`; expected at "
            f"{_install_location('COGNIKERNEL_XENC_BODY_DIR', 'supersession_xenc')})",
        )
    return HealthCheck(
        "supersession_head", True,
        "weights present but onnxruntime/tokenizers not installed — supersession "
        f"falls back to the lexical+cosine gate (run `uv sync --extra embedding`) · {fingerprint}",
    )


def check_codex(config: Config) -> HealthCheck:
    """Cross-platform capture wiring (Sprint L). Codex is optional, so its absence
    is HEALTHY (like embedding disabled) — this surfaces whether sync *can* run."""
    if not config.codex_sync_enabled:
        return HealthCheck("codex", True, "sync disabled by config")
    try:
        from cognikernel.extraction.codex_converter import codex_rollout_to_transcript  # noqa: F401
        from cognikernel.integration.codex_sync import codex_sessions_root
        root = codex_sessions_root(config)
    except Exception as exc:
        return HealthCheck("codex", False, f"codex_sync probe failed ({exc})")
    if not root.is_dir():
        return HealthCheck("codex", True, f"no Codex sessions at {root} — nothing to sync")
    try:
        n = sum(1 for _ in root.rglob("rollout-*.jsonl"))
    except Exception:
        n = -1
    return HealthCheck("codex", True, f"sessions dir present ({n} rollouts) — cross-platform capture active")


def run_health_checks(
    conn: sqlite3.Connection,
    project_id: str,
    config: Config,
    project_path: str | None = None,
) -> list[HealthCheck]:
    """Run every subsystem probe. Order: foundational first, optional last."""
    return [
        check_config(project_path),
        check_schema_version(conn),
        check_fts(conn),
        check_embedding(config),
        check_salience_head(config),
        check_supersession_head(config),
        check_symbol_extraction(),
        check_worker_queue(conn, project_id),
        check_codex(config),
    ]
