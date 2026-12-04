from __future__ import annotations

import logging
import os
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

_log = logging.getLogger("cognikernel.config")

EXPECTED_SCHEMA_VERSION: int = 27
EXPECTED_PROJECTION_VERSION: int = 1

VALID_HOOK_POLICIES = frozenset({"advisory", "strict"})
# How the block header and the MCP server instructions steer the agent toward
# memory tools (S4 T-405). "eager" is the original wording; "lean" stops asking
# for a skeleton check or recall before every read.
VALID_TOOL_GUIDANCE = frozenset({"eager", "lean"})

# Extraction backend selector. `legacy` is the deterministic keyword/Aho-Corasick
# pipeline (Stage 2). The `v1*` modes use the frozen-backbone learned salience head
# (extraction/salience.py); the `v2*` modes use the SetFit fine-tuned head served
# torch-free via ONNX (extraction/salience_v2.py). Plain modes (`v1`/`v2`) filter +
# re-type the legacy candidate set; `-broad` modes classify every prose sentence.
# All head paths fail open: a missing head/model falls back to legacy, so selecting
# an encoder mode never breaks extraction.
VALID_EXTRACTORS = frozenset({"legacy", "v1", "v1-broad", "v2", "v2-broad"})

# Single authoritative ceiling for the rendered injection block. This is the
# one number the render path enforces: greedy selection, the (proportionally
# scaled) section budgets, and the global backstop all derive from
# config.token_budget, which defaults to this.
#
# 1500 → 3500 (J7, measured on the gamma DB — research/benchmarking/
# budget_elasticity.md): distinct gold facts in the block 4/17 → 8/17 with the
# knee at 3500 (5000 adds only +1), at +4% cache-READ tokens across a full run
# (≈0.4% input-equivalent spend — linear, paid at the 0.1× cache rate), versus
# ~60 full-price recall round-trips the richer block exists to pre-empt.
DEFAULT_TOKEN_BUDGET: int = 3500


@dataclass
class SectionBudgets:
    """Per-section token caps for the injection block.

    Budgets are tuned to the U-shaped LLM recall curve:
      - Primacy zone sections (hard_constraints, active_thread) get small budgets:
        position alone already gives ~85% recall, so headroom is wasted there.
      - Recency zone sections (skeleton, summary) get the largest budget:
        these are the most query-critical and benefit most from high recall.
      - Middle (decay zone) sections get medium budgets and are first to drop
        events when over budget.

    Default sum: ~1470 tok (well under the 2000-tok global budget — leaves
    headroom for the header and section separators).
    """
    hard_constraints: int = 150
    active_thread: int = 80
    hot_files: int = 50
    graveyard: int = 120
    components: int = 80
    decisions: int = 150
    skeleton: int = 800
    summary: int = 40

    def scaled(self, token_budget: int) -> "SectionBudgets":
        """Section caps scaled proportionally from the 1500-token baseline (J7.2).

        A budget bump must grow every section by the same ratio — leaving the
        caps fixed would silently distort the section mix (mandatory zones
        pinned small while the skeleton balloons, or vice versa). scaled(1500)
        is the identity. The skeleton cap is governed separately by
        config.skeleton_budget, but the section-level cap scales too so the
        render-time ceiling tracks the budget.
        """
        f = max(token_budget, 1) / 1500.0
        if abs(f - 1.0) < 1e-9:
            return self
        return SectionBudgets(
            **{
                name: max(1, int(getattr(self, name) * f))
                for name in self.__dataclass_fields__
            }
        )


@dataclass
class Config:
    cognikernel_dir: Path = field(default_factory=lambda: Path.home() / ".cognikernel")
    token_budget: int = DEFAULT_TOKEN_BUDGET
    # Sub-cap for the AST skeleton section. Shrunk 800 → 600 (Unit 6): with
    # PageRank-ranked entries the most-central files survive the smaller budget,
    # so this concentrates value rather than dropping content blindly. Non-skeleton
    # sections measure ~600 tok, so 600 + 600 leaves headroom under the 1500 ceiling.
    skeleton_budget: int = 600
    # Compatibility setting. SQLite's diagnostic currently uses a fixed threshold.
    wal_warning_threshold_bytes: int = 100 * 1024 * 1024
    grep_cache_enabled: bool = False
    ckl_mode: bool = False
    ckl_v2: bool = False
    hook_policy: str = "advisory"  # "advisory" (legacy) | "strict" (deny-by-default)
    read_cache_ttl_hours: int = 24
    deny_retry_window_seconds: int = 60
    # S4 T-405: "eager" (the original wording) | "lean". Measured on the
    # four-project benchmark, a skeleton call was followed by a Read of the same
    # file 41-67% of the time and a recall by a read 33-78%, so asking for a
    # memory-tool call before every read often bought an extra round trip.
    # "lean" keeps the tools and the skeleton but stops asking for that call
    # first. Default stays eager until a live A/B shows lean lowers cost
    # without a recall loss.
    tool_guidance: str = "eager"
    # When True, a UserPromptSubmit hook injects a short memory snippet alongside
    # each user prompt — only when a high-confidence, non-redundant hit exists.
    # Default OFF (sprint-plan flag). Register `cognikernel hook-user-prompt` in
    # settings.json to enable. Ships behind the kill-criterion (inject on <~30% of
    # prompts, per-turn tokens under budget, quality not reduced — else stays as a
    # pull-only recall MCP tool). See integration/hooks.py:user_prompt_submit_main.
    query_time_injection: bool = False
    # DEPRECATED (J4): the absolute-score gate compared incomparable scorers
    # (cosine when warm, Jaccard when cold) and silenced CK-1 entirely — replaced
    # by the rank-based dual-evidence gate (ck1_* fields below). Parsed and
    # ignored so existing config.toml files keep loading.
    # Compatibility setting. Query injection uses its per-axis similarity gates.
    query_injection_threshold: float = 0.75
    # Hard token ceiling for the per-turn snippet (excluding overhead).
    query_injection_max_tokens: int = 200
    # J4 CK-1 dual-evidence gate (rank-based; precision-first; silence default).
    # Both retrieval axes warm: inject hits ranked <= these on BOTH axes
    # (independent-evidence agreement). Single-axis degraded modes use rank <= 2
    # plus an absolute floor (term overlap for BM25-only, cosine for dense-only).
    ck1_dense_rank_max: int = 5
    ck1_bm25_rank_max: int = 5
    ck1_min_term_overlap: int = 3
    # Lexical anchor required even when both axes agree — rank agreement alone
    # over-fires on short/generic prompts in a small store.
    ck1_dual_anchor_terms: int = 2
    ck1_max_events: int = 2
    # K2 PreToolUse JIT surfacing: when a Write/Edit diff matches a prohibition
    # (graveyard / hard constraint) in the type-restricted lexical pool, surface
    # it as advisory additionalContext at the action point (never block). The
    # gate mirrors CK-1's BM25-only arm — precision-first, silence default.
    pretool_prohibition_surface_enabled: bool = True
    # #56 selection: pull a broad pool, then rank by (authority + graveyard/
    # architecture-scope boost, term overlap) — NOT by BM25 rank. The live Relay
    # run showed BM25-rank≤1 surfaced a token-dense impl-detail prohibition and
    # buried the architecture one (D5/D16) at ranks 6-9; ranking by authority+
    # scope fixes the *selection* without loosening the overlap floor.
    pretool_pool_size: int = 12          # candidates pulled before re-ranking
    pretool_min_term_overlap: int = 3    # absolute floor (catches low-overlap binds e.g. money-float ov3)
    pretool_max_surface: int = 1         # priority-ranking surfaces the RIGHT one, so cap 1 keeps volume calibrated
    pretool_bm25_rank_max: int = 1       # DEPRECATED (parsed, no longer gates)
    # When True, SubagentStop fires the extraction pipeline on the subagent's
    # transcript and merges decisions into the parent project DB. Default ON once
    # SubagentStop is wired in settings.json (register hook-subagent-stop).
    capture_subagents: bool = True

    # Controls whether the *semantic axis fires for auto-supersession* (the
    # precision-risky path). Default OFF: real-data validation showed cosine alone
    # cannot separate a genuine correction from an unrelated same-project decision
    # (TP/FP cosine gap 0.004). Subject-keying (supersede.py) now provides the
    # structural discriminator, but the threshold is still unvalidated on a full
    # representative set, so the auto-supersession semantic axis stays opt-in.
    #
    # NOTE: embedding *storage* is now DECOUPLED from this flag — vectors are
    # always written when fastembed is installed (merge._store_event_embedding is
    # always called), so recall / find_related are semantic regardless of this
    # flag. This flag is now specifically about "use embeddings to find supersession
    # candidates" — not about whether to store them or use them for recall.
    embedding_enabled: bool = False

    # R5 — use the learned cross-encoder as an additive supersession candidate axis
    # (above the always-on temporal/authority/provenance gates). Default off and
    # fail-open: with the flag off or the ONNX model absent, supersession degrades to
    # the gated lexical (+optional cosine) baseline. Precision-safe by construction.
    cross_encoder_supersession: bool = False
    merge_diagnostics: bool = False

    # Selects the Stage-2 extraction backend (see VALID_EXTRACTORS). Default
    # `legacy` (the deterministic keyword pipeline) so existing projects are
    # unchanged until they opt in. The `COGNIKERNEL_EXTRACTOR` env var, when set,
    # overrides this for ops/tests. The encoder heads fail open to legacy when
    # their model artifacts are absent, so a non-legacy value is always safe.
    extractor: str = "legacy"

    # Sprint L — cross-platform capture from Codex CLI rollouts. When enabled,
    # Claude's SessionStart (and `cognikernel codex-sync`) scans ~/.codex/sessions for
    # rollouts whose recorded cwd maps to this project and captures the delta, so a
    # Codex session's decisions travel back into the shared store. Fail-open: if the
    # dir is absent or this is off, sync is a no-op. codex_home overrides the root
    # (else $CODEX_HOME or ~/.codex); the scan window bounds rescan cost.
    codex_sync_enabled: bool = True
    codex_home: Path | None = None
    codex_scan_window_days: int = 30
    # Optional stable identity shared by multiple checkouts or OS-specific mount
    # paths for the same logical project. When set to the same value in each
    # checkout's .cognikernel/config.toml, all clients resolve to the same project DB.
    project_identity: str | None = None

    section_budgets: SectionBudgets = field(default_factory=SectionBudgets)

    @property
    def projects_dir(self) -> Path:
        return self.cognikernel_dir / "projects"

    @property
    def logs_dir(self) -> Path:
        return self.cognikernel_dir / "logs"

    @classmethod
    def load(
        cls,
        config_path: Path | None = None,
        *,
        project_path: str | Path | None = None,
    ) -> Config:
        """Load config from disk. Never raises on bad config — see load_with_issues."""
        return cls.load_with_issues(config_path, project_path=project_path)[0]

    @classmethod
    def load_with_issues(
        cls,
        config_path: Path | None = None,
        *,
        project_path: str | Path | None = None,
    ) -> tuple[Config, list[str]]:
        """Load config from disk, returning (config, issues).

        Precedence (highest first):
          1. `<project_path>/.cognikernel/config.toml`  (when project_path is given)
          2. `~/.cognikernel/config.toml`  (the global file, or `config_path` if provided)
          3. Built-in defaults

        Each layer overrides only the keys it specifies, including individual
        section budgets.

        COGNIKERNEL_DIR replaces the global config layer. Project settings
        still apply.

        FAIL-OPEN, per key: an invalid value (bad type, unknown hook_policy /
        extractor, malformed TOML) degrades to the layer below / the built-in
        default instead of raising. Every hook wraps Config.load in a fail-open
        try/except, so a raise here used to silently disable the entire memory
        system for the project — while `doctor`, loading only the global file,
        still reported OK. `issues` carries one human-readable line per problem
        so the config health check can surface them.
        """
        issues: list[str] = []
        # COGNIKERNEL_DIR env var lets tests (and CI) redirect the data directory
        # without touching ~/.cognikernel. It overrides cognikernel_dir specifically,
        # but project-local overlays still apply on top of it.
        env_dir = os.environ.get("COGNIKERNEL_DIR")

        if config_path is None:
            config_path = Path.home() / ".cognikernel" / "config.toml"

        def overlay(base: Config, path: Path) -> Config:
            values = cls._read_toml_kwargs(path, issues)
            if "section_budgets" in values:
                values["section_budgets"] = replace(
                    base.section_budgets, **values["section_budgets"]
                )
            return replace(base, **values)

        base = cls(cognikernel_dir=Path(env_dir)) if env_dir else cls()
        if not env_dir and config_path.exists():
            base = overlay(base, config_path)

        # Layer 1 — project-local overlay (if any).
        if project_path is not None:
            project_cfg_path = Path(project_path) / ".cognikernel" / "config.toml"
            if project_cfg_path.exists():
                base = overlay(base, project_cfg_path)

        return base, issues

    @staticmethod
    def _read_toml_kwargs(config_path: Path, issues: list[str] | None = None) -> dict:
        """Parse one config file into Config kwargs. Fail-open per key.

        An invalid value is skipped (the layer below / default applies), logged
        at WARNING, and appended to `issues` for the doctor config check. Only
        keys that parse cleanly land in the returned dict.
        """
        def _note(msg: str) -> None:
            _log.warning("config.invalid: %s", msg)
            if issues is not None:
                issues.append(msg)

        try:
            with open(config_path, "rb") as f:
                data = tomllib.load(f)
        except Exception as exc:
            _note(f"{config_path}: unreadable or malformed TOML ({exc}) — file ignored")
            return {}

        kwargs: dict = {}

        def _invalid(key: str, value, exc: Exception) -> None:
            _note(f"{config_path}: invalid {key} = {value!r} ({exc}) — using lower-precedence value")

        def _take(key: str, convert, dest: str | None = None) -> None:
            if key not in data:
                return
            try:
                kwargs[dest or key] = convert(data[key])
            except Exception as exc:
                _invalid(key, data[key], exc)

        def _parse_bool(value) -> bool:
            if type(value) is not bool:
                raise ValueError("expected a TOML boolean (true or false)")
            return value

        def _parse_int(value) -> int:
            if type(value) is not int:
                raise ValueError("expected a TOML integer")
            return value

        def _parse_nonnegative_int(value) -> int:
            number = _parse_int(value)
            if number < 0:
                raise ValueError("expected a nonnegative integer")
            return number

        def _parse_identity(value) -> str | None:
            if not isinstance(value, str):
                raise ValueError("expected a string")
            return value.strip() or None

        def _parse_hook_policy(v) -> str:
            policy = str(v)
            if policy not in VALID_HOOK_POLICIES:
                raise ValueError(
                    f"invalid hook_policy {policy!r}; expected one of {sorted(VALID_HOOK_POLICIES)}"
                )
            return policy

        def _parse_tool_guidance(v) -> str:
            guidance = str(v)
            if guidance not in VALID_TOOL_GUIDANCE:
                raise ValueError(
                    f"invalid tool_guidance {guidance!r}; expected one of "
                    f"{sorted(VALID_TOOL_GUIDANCE)}"
                )
            return guidance

        def _parse_extractor(v) -> str:
            extractor = str(v).lower()
            if extractor not in VALID_EXTRACTORS:
                raise ValueError(
                    f"invalid extractor {extractor!r}; expected one of {sorted(VALID_EXTRACTORS)}"
                )
            return extractor

        def _parse_section_budgets(v) -> dict[str, int]:
            if not isinstance(v, dict):
                raise ValueError("section_budgets must be a table")
            budgets = {}
            for key, value in v.items():
                if key in SectionBudgets.__dataclass_fields__:
                    try:
                        budgets[key] = _parse_nonnegative_int(value)
                    except ValueError as exc:
                        _invalid(f"section_budgets.{key}", value, exc)
            return budgets

        _take("cognikernel_dir", Path)
        _take("wal_warning_threshold_mb", lambda v: _parse_nonnegative_int(v) * 1024 * 1024,
              dest="wal_warning_threshold_bytes")
        _take("hook_policy", _parse_hook_policy)
        _take("tool_guidance", _parse_tool_guidance)
        _take("extractor", _parse_extractor)
        _take("query_injection_threshold", float)
        for key in (
            "grep_cache_enabled", "ckl_mode", "ckl_v2", "embedding_enabled",
            "cross_encoder_supersession", "merge_diagnostics", "query_time_injection",
            "pretool_prohibition_surface_enabled", "capture_subagents", "codex_sync_enabled",
        ):
            _take(key, _parse_bool)
        for key in (
            "token_budget", "skeleton_budget", "read_cache_ttl_hours", "deny_retry_window_seconds",
            "query_injection_max_tokens", "ck1_dense_rank_max", "ck1_bm25_rank_max",
            "ck1_min_term_overlap", "ck1_dual_anchor_terms", "ck1_max_events",
            "pretool_bm25_rank_max", "pretool_min_term_overlap", "pretool_max_surface", "pretool_pool_size",
        ):
            _take(key, _parse_nonnegative_int)
        _take("codex_home", Path)
        _take("codex_scan_window_days", _parse_int)  # Nonpositive values request a full scan.
        _take("project_identity", _parse_identity)
        _take("section_budgets", _parse_section_budgets)

        return kwargs
