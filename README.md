<div align="center">

# CogniKernel

**Pick up where you left off. See what your agents actually checked.**

CogniKernel gives your project local memory. Keep decisions, rules, and
previous attempts available when you open a fresh session or switch between
Claude Code and Codex. When a swarm reports back, trace each claim to its
source and see which tests actually ran.

Open-source project memory and swarm auditing for AI coding agents.

[![PyPI](https://img.shields.io/pypi/v/cognikernel.svg)](https://pypi.org/project/cognikernel/)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/cognikernel?period=total&units=NONE&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/cognikernel)
[![Python](https://img.shields.io/pypi/pyversions/cognikernel.svg)](https://pypi.org/project/cognikernel/)
[![License](https://img.shields.io/github/license/KanishkNoir/cognikernel.svg)](LICENSE)

![Exa logo](https://exa.imgix.net/site/brand/exa-mark-email.png)

Sponsored by **Exa**, the search engine for AI. [Try Exa Search →](<https://exa.ai/?utm_source=github&utm_medium=readme&utm_campaign=oss_builder_grant&utm_content=oss_215698e462f216afa6189a61813e6261>)

[Quickstart](#quickstart) · [How it works](#the-memory-loop) · [Benchmarks](#what-it-saves-you) · [Hosted overview](https://kanishknoir.github.io/cognikernel/)

</div>

<div align="center">

<a href="site/assets/cognikernel-demo.mp4">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="site/assets/cognikernel-demo-poster.png">
    <source srcset="site/assets/cognikernel-demo-preview.webp" type="image/webp">
    <img src="site/assets/cognikernel-demo-poster.png" width="860" alt="A fresh Codex thread reads the rule, test plan, and rejected approach originally recorded in Claude Code for the same migration PR.">
  </picture>
</a>

[Watch the 72-second product demo (MP4, with narration and captions)](site/assets/cognikernel-demo.mp4)

</div>

You close your laptop halfway through a PR. Tomorrow you open a fresh coding
chat, even in a different tool, and need to pick up the same work. CogniKernel
brings the project decisions and constraints back into context. In the demo,
a fresh Codex thread retrieves memory from the earlier Claude Code session.

You delegate the PR review to four agents. CogniKernel shows that two read
the same note saying the upgrade test passed, one ran an upgrade test
against existing data, and another
checked a clean install. You can see the shared source and each observed
test result.

<details>
<summary>See the commands and evidence behind the demo</summary>

```text
Fresh Codex thread · cognikernel.get_session_state

### Hard constraints — never violate
- Never discard existing evidence during a database upgrade.

### Key decisions
1. We abandoned rebuilding the database because it erased the data we need to check.
2. We decided to use an empty database for the initial migration smoke test.
```

```text
$ cognikernel why . test_v22_upgrade_preserves_evidence_references_and_sequence
  tests/reliability/test_migration_023.py::test_v22_upgrade_preserves_evidence_references_and_sequence passes
  verification checked · 1 supporting check · 1 independent method · … · 2 repeats

$ cognikernel why . test_fresh_schema_and_idempotency
  tests/unit/storage/test_migrations.py::test_fresh_schema_and_idempotency passes
  verification checked · 1 supporting check · 1 independent method · … · 0 repeats
```

The animation uses [captured Claude CLI output](site/demo/src/live-handoff.json),
an [actual Codex MCP response in a fresh thread](site/demo/src/codex-handoff.json),
and the [swarm audit](site/demo/src/swarm-run.json). The Codex pickup panel shows
the returned tool context. The narration was generated offline with Kokoro.
See [how the demo was recorded](site/demo/README.md).

</details>

## Quickstart

Run these from your project root.

```sh
pip install "cognikernel[embedding]"
cognikernel init .
cognikernel doctor .
```

Start Claude Code in the project. The Stop hook queues captures, and the MCP
worker processes them so later sessions can use them. Codex can read the same
project memory through MCP when host permissions allow the call. See
[Codex setup and capture permissions](#cross-platform-codex).

Use `pip install cognikernel` for the core package with lexical retrieval.
`cognikernel install-heads` optionally downloads the fine-tuned encoders
once. See [Setup details](#setup-details) for model and host options.

Try `cognikernel show .` to see the session block and `cognikernel why . <topic>`
to inspect a decision.

---

## What's new in 0.3.0

- Swarm auditing tracks repeated reports, independent checks, unknown
  evidence origins and disputes. `why` shows how each report was supported.
- Capture is scoped to the owning project and worker. Enable Codex sync and
  subagent capture explicitly when using those routes.
- Incomplete handoffs are surfaced before prior memory is delivered.
  Competing proposals remain inspectable, and verification follows its
  recorded revision.

### Improvements retained from 0.2.0

- Claude and Codex captures keep their evidence links across retries. A worker
  can resume captured work after an interruption without applying the same merge
  or decay twice.
- CogniKernel handles reversed decisions separately from repeated ones. `why`
  can show the extraction and supersession policy recorded for a claim.
- Recall and inspection commands open initialized stores read-only. Windows and
  Ubuntu CI exercise clean installs, cross-harness recovery, and recall.

**v0.3.0 uses schema 28.** Stop older writers and back up existing stores
before upgrading from v0.2.0 or an experimental swarm build. Follow the
[swarm upgrade and rollback steps](CHANGELOG.md#schema-28-swarm-upgrade-and-rollback).

---

## How CogniKernel works

CogniKernel extracts structured claims from transcripts and stores them with
their evidence in a project SQLite database. It retrieves what fits the current
session or question. A coding agent can use that memory through a startup
context block, a prompt hook, or an MCP tool.

Extraction and retrieval run locally. Optional encoders score text on CPU, and
CogniKernel uses no separate generative model. Memory included in agent context
follows the host's normal provider settings.

## The fine-tuned models

| Encoder | Job |
|---|---|
| `salience_v2` | Classifies transcript sentences as decisions, constraints, abandoned approaches, or text to skip. |
| `supersession_xenc` | Scores whether a newer statement replaces an earlier claim. |

`cognikernel init` configures the fine-tuned path. The model files are optional
and total roughly 270 MB. Without them, CogniKernel uses a lexical fallback,
which can miss some phrasing and paraphrased corrections. `cognikernel doctor .`
shows which path is active. The encoders are evaluated on held-out project data.

## The memory loop

```mermaid
flowchart LR
    A["Host transcript"] --> B["Capture and queue"]
    B --> C["Extract and merge"]
    C --> D[("Project SQLite store")]
    D --> E["Session context"]
    D --> F["Targeted MCP recall"]
```

Captures stay linked to the claims they support. When processing falls behind,
CogniKernel shows an [incomplete handoff](#incomplete-handoffs).

## The four hook surfaces

CogniKernel registers these core hooks for Claude Code.

| Hook | When it helps |
|---|---|
| `SessionStart` | Shows project decisions, constraints, and a code skeleton at startup. |
| `UserPromptSubmit` | Adds relevant prior memory when the prompt matches it. |
| `PreToolUse` | Surfaces previous prohibitions before edits. Strict read gating is opt-in. |
| `Stop` | Queues the session transcript for background processing. |

See [setup details](#setup-details) for the remaining configuration.

---

## What gets remembered

Memory is **typed**, not free-text chunks. The type drives ranking, rendering,
and supersession:

- `DECISION` — a choice that was made ("use Redis for the rate limiter")
- `CONSTRAINT_HARD` / `CONSTRAINT_SOFT` — rules, graded by deontic force
- `APPROACH_ABANDONED_DO_NOT_RETRY` — a dead end, kept in the **graveyard** so
  the agent doesn't re-attempt it
- conventions, config facts, schema decisions (canonical role keys)

A **decision key** links claims about the same topic. An authorized correction
can supersede an earlier choice. The optional cross-encoder helps recognize
paraphrases. [Worker conflicts](#worker-conflicts-and-revisions) stay available
for review.

---

## Retrieval

Lexical-primary, with dense as a fused signal — never pure vector:

- **Hybrid core** — FTS5 BM25 ∪ optional dense embeddings → Reciprocal Rank Fusion
- **prohibition_search** — a type-restricted lexical pool so a "do not do X" rule
  can't be crowded out by topically-similar prose at the moment you're about to do X
- **Skeleton** — an AST symbol graph ranked by PageRank; `find_related` unions
  **semantic (embedding) neighbours** with **import-graph-adjacent** events to
  surface what a change touches (the semantic axis needs the `embedding` extra)
- **Scoped delivery** — current decisions come through with the relevant
  revision and evidence. Unresolved worker alternatives stay in the audit.

---

## What it saves you

Benchmarked in a three-arm comparison — CogniKernel vs flat curated notes vs no
memory — with real agent sessions across four multi-session projects. Full
methodology, per-project tables, and the honest caveats (including where
CogniKernel ties or loses) are in [`docs/benchmark.md`](docs/benchmark.md):

```
  Orientation reads — reads before the first line of code, i.e. the cost of
  working out where you are. CogniKernel vs. Claude Code native auto-memory.
  (bar scale: 20 chars = 40%; see docs/benchmark.md §3)

  project stresses…      CK / auto    reduction vs auto-memory

  evolving decisions     27 / 39   ███████████████░░░░░  -30.8%
  small, re-readable     17 / 20   ████████░░░░░░░░░░░░  -15.0%
  quality invariants     97 / 104  ███░░░░░░░░░░░░░░░░░   -6.7%
  self-authored API      90 / 92   █░░░░░░░░░░░░░░░░░░░   -2.2%
```

- **Orientation reads: the one win that holds everywhere.** Lower on **4 of 4**
  projects. This is precisely what an injected block is for — the agent starts
  already knowing the repo's shape instead of paying to rediscover it. Fewer
  round-trips also means more of the context window left for actual work, so
  your session runs *longer* before compaction, not just cheaper.
- **Total reads and tokens: a split result, not a sweep.** Once you count every
  read rather than just orientation, CogniKernel is ahead on one project of four
  (Relay, −38.1%) and slightly behind on the rest. Against native auto-memory,
  price-weighted cost is **−25.0% on Relay** and **−19.3% on Toolbelt**, and within
  a few percent on Conductor (+3.0%) and Taskflow (+4.2%). Against no memory at
  all it is not a sweep: on Relay CogniKernel costs **23% more than the no-memory
  arm**, from round-trips its own tools add. Structured memory repays its overhead
  on projects with several evolving decisions and several abandoned approaches; on
  small re-readable ones it adds little. *(Corrected 2026-09-10 — earlier figures
  double-counted token usage; see `docs/benchmark.md` §3.)*

- **Recall instead of re-derivation.** Where memory earns its keep is projects
  whose state is too large, too evolving, or too long-lived to re-derive
  cheaply: the agent starts already knowing the decisions, constraints, and
  dead ends, instead of spending the first quarter of the session rediscovering
  them.

---

## Reliability — the spine

The system is designed to degrade *legibly*, never silently:

- **Atomic migrations** — each numbered migration applies its body + version bump
  in one transaction; safe to crash mid-script
- **Idempotent replay** — a re-run worker job can't double-count or drift decay (evidence-provenance guard)
- **Fail-open hooks** — every surface swallows its own failure *and logs at WARNING*; silence never reads as success
- **`cognikernel doctor --strict`** — per-subsystem health (schema, FTS5, embeddings, symbols, worker queue); non-zero exit when degraded
- **Enqueue-only Stop hook** — captures evidence and queues extraction; the
  long-lived MCP server drains the queue and keeps its ONNX models warm between
  jobs. If MCP is not running, jobs remain queued until the next worker/CLI drain.
- **Architecture enforcement** — `import-linter` layered contracts, guarded by a meta-test so a typo can't silently disable them
- **CI promotion gate** — lint + full suite (incl. `tests/reliability/` failure-injection) on every PR; see [`CONTRIBUTING.md`](CONTRIBUTING.md)

---

## Cross-platform (Codex)

The store is platform-neutral — one SQLite DB per logical project, so Claude Code
and Codex working in the same directory share one memory. Project resolution is
**alias-aware**: `C:\repo` and `/mnt/c/repo` resolve to the same store, so memory
follows the checkout across Windows, WSL, and native mounts; for genuinely
different checkout paths, an opt-in `project_identity` key in
`.cognikernel/config.toml` pins them to one shared store. Codex reads memory through
the registered MCP server (`get_session_state` / `recall`). The server serves
the project it was registered for. Set `codex_sync_enabled = true` in that
project's `.cognikernel/config.toml` to allow rollout capture.

- **`cognikernel codex-sync <project>`** scans `~/.codex/sessions` for rollouts whose
  recorded `cwd` maps to the project and captures the delta through the *same*
  extraction pipeline. Child rollouts also carry their parent thread and the
  recorded Git revision when available.
- **Capture at the handoff when enabled** — Claude's SessionStart scans Codex
  rollouts and queues new evidence before building the block. The MCP worker
  polls for new rollouts and processes the queue. On the Codex side, `init`
  writes an `AGENTS.md` instruction to call the memory tool and installs the
  `ck-sync` skill. Delivery depends on the host allowing MCP and making the call.
- **`init` provisions both** — `.mcp.json` (Claude) and `.codex/config.toml`
  (with the server's `cwd` + project env pinned) + `AGENTS.md` (Codex),
  idempotently and without clobbering existing settings.
- **`cognikernel doctor`** reports a `codex` health line (sessions dir + rollout
  count, or "nothing to sync" — Codex is optional, so its absence is healthy).

After capture and processing, both hosts can read the same decisions.
CogniKernel installs the CK-1 and PreToolUse hooks for Claude Code. Codex can
read the shared block and use MCP recall when its host permissions allow it.

---

## Interfaces

**MCP tools** (the session block is injected automatically; these are for targeted use):
`recall` · `find_related` · `skeleton` · `get_session_state`

**CLI:**
- `cognikernel init <project>` — register the project and install the session hooks
- `cognikernel doctor [--strict] <project>` — subsystem health report
- `cognikernel codex-sync <project>` — capture Codex CLI sessions for this project
- `cognikernel install-heads` — install the trained encoder artifacts (salience + cross-encoder ONNX bodies): downloaded from the [`heads-v1` release](https://github.com/KanishkNoir/cognikernel/releases/tag/heads-v1) and sha256-verified, or copied from a local `models/` export when present
- `cognikernel show <project> [--as-of <date|commit>]` / `cognikernel reset <project>` — inspect stored memory (or what it believed at a past date or commit) / clear it
- `cognikernel why <project> <#id or words>` — where a claim came from, why it ranks where it does, and what it replaced or was replaced by
- `cognikernel report <project> <id>` — attach a worker report to an existing claim
- `cognikernel explain-recall <project> <query> [--claim #id]` — why `recall` and the per-prompt push retrieved what they did, or didn't
- `cognikernel telemetry <project>` — count Claude Code session usage (once per API response) for `doctor`'s cache and round-trip figures

---

## Incomplete handoffs

CogniKernel checks whether the project's recorded transcript captures have
finished processing before presenting prior memory. A current projection can
still miss a queued correction. Session context, recall and prompt injection
show a warning when recent memory may be stale or incomplete.

`show --json`, `why --json`, and `explain-recall --json` include a `handoff`
object with processing counts and disabled capture routes. It distinguishes
pending captures, failures, policy exclusions, missing processing records,
and committed merges that still lack final acknowledgement. A ready handoff
covers the captures recorded in the project store. Events a host never
delivered are outside that coverage.

---

## Worker conflicts and revisions

Worker findings remain proposals. When workers disagree about the same topic
in overlapping recorded scopes, session context and recall withhold the
alternatives and show a review notice. Use `cognikernel why . <topic>` to
inspect the alternatives, their reports and their revisions. A user's recorded
decision takes precedence over worker proposals on that topic.

A check from a different recorded revision or checkout stays available in
the audit. Current memory qualifies verification with its recorded revision
and omits positive verification labels if the revision is unknown or the
worktree has changed. Host records can identify a commit. They do not certify
the exact working-tree contents a worker observed during execution.
A recorded worker command that may change Git HEAD causes CogniKernel to
withhold that mixed-scope transcript. Previously captured evidence stays
available. Changes hidden inside arbitrary scripts or external actions cannot
be inferred from the transcript alone.

---

## Tracking independent checks across agents

Sixteen workers can repeat a single brief. CogniKernel keeps those mentions
for history and tracks evidence separately. These settings in the project's
`.cognikernel/config.toml` enable automatic child capture.

```toml
capture_subagents = true
# Enable this too if you want to capture Codex CLI rollouts.
codex_sync_enabled = true
```

Both settings default to `false`. After upgrading, rerun `cognikernel init .`
from the checkout to bind the managed capture hooks and MCP servers to the
project, then restart the hosts. Capture runs without per-agent commands.

- Codex workers are detected during each rollout scan. Claude Code's
  `SubagentStop` hook queues the child transcript. The MCP worker drains
  the queue after startup and polls approximately every 15 seconds. Capture
  requires a transcript that matches the reported worker and parent. Automatic
  capture skips transcripts larger than 32 MiB and records a reason code when
  it rejects evidence. Turning off a
  capture setting stops new ingestion for that source. Previously captured
  evidence and queued jobs remain in the project store.
- An exact statement from a visible delegation brief or a file read
  (`Read`, plain `cat` or `Get-Content`) counts as a repeat. Hidden briefs,
  unmatched statements and unsupported tools leave independence unknown.
- For a test claim such as `tests/test_cache.py::test_redis passes`, a
  matching pytest result paired with a recorded tool call can support or
  dispute that claim. Verbose output identifies individual nodes. A quiet
  run needs a single explicitly selected node and a one-test summary.
  Another worker in the same swarm can verify the assertion just by running
  the test, even if the result arrives first. Matching uses the host, parent,
  checkout path and recorded revision when available. An invocation shared
  by several workers counts once. A different checkout, an unpaired call,
  or unsupported command syntax earns no credit. Running the same pytest
  node again, even with different flags or a different agent, counts as a
  **reproduction**. It adds no independent method.
- For an assertion like `settings.json is valid JSON.`, two workers can
  independently parse the same relative path with `python -m json.tool settings.json`
  and `node -e "JSON.parse(require('fs').readFileSync('settings.json','utf8'))"`.
  These specific commands use different parsers. A parse error disputes
  the claim. A missing file or runtime leaves it unresolved. CogniKernel
  cannot detect uncommitted changes to the file between runs.
- Use `cognikernel why . test_redis --json` to inspect the worker, evidence
  row, origin and method for each report. One known method yields
  `checked`, another run of it yields `reproduced`, and two or more
  independent methods yield `verified`. Passing a test never verifies
  unrelated design claims.

### Optional reports from other hosts

Find the exact decision, constraint or abandoned approach with `cognikernel why . Redis`.
If the relevant claim is **#42**, a coordinator could record two copies of the
brief and a separate test run like this.

```sh
cognikernel report . 42 --report-id run7/a --kind repeat --origin brief/7
cognikernel report . 42 --report-id run7/b --kind repeat --origin brief/7
cognikernel report . 42 --report-id run7/c --kind check --origin test/918 --method cache-probe
cognikernel why . 42 --json
```

- Reuse the report ID on retries. Each delivery has one immutable result per claim.
- Reuse the original observation ID across copies. Use `check` only for a
  first-hand observation of that exact claim in the applicable environment.
  Use `unknown` without `--origin` when lineage is missing. Never use a worker
  or session ID as proof of independence. Use opaque IDs without secrets.
- Reuse `--method` for every run of the same procedure. Shared origins or
  methods link checks into a single group, even through intermediate reports.
  Checks with missing methods, including historical reports, remain visible
  but receive no independent credit on their own.
- Add `--outcome dispute` for contrary evidence. The default is `support`.
  A dispute remains visible in recall and the session block when the claim
  appears, and suspends its verification boost. Reports cannot change authority
  or replace a decision. A corrected claim starts with its own evidence.

The example earns one supporting check. The claim ranking factor named
`repetition` is now `1 + 0.3 × ln(1 + independent supporting method groups)`,
or 1 when disputed. File activity and thread recurrence still use mentions.
CogniKernel reads local host records. It never executes transcript commands
or authenticates the host's assertions. Earlier captures keep their existing
history. Automatic attribution starts with new worker captures.

## Setup details

The [Quickstart](#quickstart) above is the whole flow; this expands on the two
steps worth understanding.

**`install-heads` is the easiest to skip and most worth not skipping.**
`cognikernel init` already configured the project to use the fine-tuned path
(`extractor = "v2-broad"`, `cross_encoder_supersession = true` in
`.cognikernel/config.toml`) — `install-heads` is what actually supplies the model
weights those settings call for. Skip it and CogniKernel still runs, just on the
weaker deterministic fallback (fail-open, not a hard error). The download pulls
from the [`heads-v1` release](https://github.com/KanishkNoir/cognikernel/releases/tag/heads-v1)
and is sha256-verified; pass `--source <dir>` to install from a local `models/`
export instead, or `--no-download` to rely on the fallback deliberately. The
fine-tuned runtime (onnxruntime + tokenizers) ships with the `[embedding]` extra,
so install with `pip install "cognikernel[embedding]"` for the full path.

**`cognikernel doctor` tells you which path is active** — its subsystem-health
block reports `salience_head` and `supersession_head` by name:

```
-- subsystem health -----------------------------------------
  [OK] salience_head    : installed, loads from ~/.cognikernel/models/salience_v2
  [OK] supersession_head: installed, loads from ~/.cognikernel/models/supersession_xenc
```

If you skipped `install-heads` (or installed core-only, without the `[embedding]`
extra that provides the ONNX runtime), the same lines say `not installed` and
name the exact command to fix it — always informational, never a `doctor
--strict` failure, since the legacy fallback is a fully supported mode.

**Working from a clone instead of PyPI?** Substitute `uv sync --extra embedding`
for the install and prefix the commands with `uv run` (e.g. `uv run cognikernel
init .`).

### Local merge timings

To collect merge timings for a project, add this to `.cognikernel/config.toml`.

```toml
merge_diagnostics = true
```

Inline merges and workers append one JSON record per merge to
`logs/merge-timing-<pid>.jsonl` in the configured CogniKernel data directory.
Each record is limited to a timestamp, an outcome, timings, and aggregate
counts of prepared, reused, and unused cross-encoder pairs.

- `lock_acquire_ms` measures `BEGIN IMMEDIATE`, including time waiting for SQLite.
- `lock_hold_ms` measures the interval from acquiring the lock through commit or rollback.
- `merge_ms` also includes preparation before the transaction.

Both lock timings are `null` when the caller already holds a transaction.
A failed acquisition records its duration and leaves `lock_hold_ms` as `null`.
Pair counts cover successful inference prepared before the write lock.

---

## Project layout

```
src/cognikernel/
  integration/   hooks, CLI, MCP server, session/worker orchestration
  extraction/    sanitize -> classify -> salience -> decision-key pipeline
  delta/         delta-merge + supersession (latest-wins; cross-encoder optional)
  retrieval/     hybrid BM25 + dense -> RRF
  storage/       event-sourced SQLite, FTS5, migrations, render ledger
  embedding/     optional dense vectors (fastembed)
  symbols/       AST skeleton + PageRank graph
  compression/   authority-weighted drop-to-fit budget
  injection/     block template assembly
  quality/       admission gate + defect detectors (a dependency-free leaf)
  telemetry/     Claude Code usage ingest: cache and round-trip figures
  utils/         shared helpers
  model.py       Event — the dependency-free domain primitive
tests/
  unit/          per-subsystem
  reliability/   crash-replay · worker-contention · corrupt-input injection
```

---

## Status

**0.3.0** uses schema **28**. The earlier **0.2.0** release uses schema **27**.
CI runs the full suite on Ubuntu with
Python 3.11 and 3.12 and on Windows with Python 3.12. See
[`CONTRIBUTING.md`](CONTRIBUTING.md) for the release and development checks.
