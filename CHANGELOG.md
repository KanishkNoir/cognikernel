# Changelog

All notable changes to CogniKernel are documented here.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

## [0.3.0]

### Dependency compatibility

- Keep `tree-sitter-language-pack` on its supported 1.x API. Version 2.x
  removed `get_parser`, which disabled TypeScript and JavaScript symbol
  extraction on fresh installs. The latest compatible 1.x release is
  verified by the unpinned fresh-install CI job.

### Recovery and rebuild

- Preserve historical same-project evidence chains from before occurrence-based
  storage, while rejecting mixed worker ownership and cross-project chains.
- Preserve reports for claims regenerated from later evidence in partial
  rebuilds, including observations from copied report-source dependencies.
  Rebuild output includes counts of restored and unmatched reports.

### Swarm evidence and audit

- Track the origin of worker reports, unverified claims, independent test
  methods, reproductions, and disputes. Repetition of a shared brief or file
  remains visible without inflating independent verification credit.
- Derive attribution from supported host transcript tool calls and their
  observed results. CogniKernel correlates evidence with the named assertion,
  project, swarm, and recorded Git revision.
- Retain the raw occurrence that contains the observation, including when an
  assertion arrives in a later transcript delta. Reject a report retry that
  changes its source identity.
- Expose the underlying reports, evidence origins, method counts and outcomes
  through `cognikernel why` and its JSON output.

### Worker conflicts and revisions

- Keep competing worker proposals and their scoped reports available for audit.
  Current memory withholds unresolved alternatives, gives recorded user decisions
  precedence, and qualifies checks with their recorded Git revision.
- Keep worker proposals separate from policy and component state. Older or dirty
  checkouts cannot lend current verification credit. Rebuild cached projections
  on first use with the new format.
- Treat recorded worker commands that may change Git HEAD as a mixed scope.
  Withhold the mixed transcript while retaining any previously captured prefix.
  Host records cannot establish revisions changed by arbitrary scripts or
  external actions, or certify the working-tree state when a check ran.
- Keep legacy worker claims identified by their original evidence out of
  policy deduplication and supersession. A conflicting historical content hash
  is moved into worker scope while its event and audit links are retained,
  allowing the user's rule to retain its canonical identity. Previously
  folded user claims may need a rebuild from their retained source transcripts.
- Restore a missing worker scope on a legacy claim when both original and
  retry evidence corroborate its recorded revision. Keep inconsistent historical
  attribution separate from a newly corroborated claim so its checks are retained.

### Handoff readiness

- Session context, MCP memory, and prompt injection flag incomplete handoffs
  before presenting prior claims. Checks cover recorded evidence, extraction
  jobs, merge receipts, and final acknowledgements in the same read snapshot.
- `show --json`, `why --json`, and `explain-recall --json` expose the handoff
  status, capture counts, and disabled capture routes. This uses the existing
  schema and separates projection freshness from capture processing.

### Capture permissions and attribution

- Codex rollout scanning and child transcript capture now require explicit opt-in
  through `codex_sync_enabled` and `capture_subagents`. Both default to `false`.
  Disabling capture affects future ingestion. Stored evidence and existing jobs
  remain available.
- Rerun `cognikernel init .` to refresh managed Claude hooks and MCP registration,
  then restart the hosts. Re-init also updates recognized older generated
  memory instructions while preserving surrounding project text. Managed hooks
  and the MCP server limit memory access to the bound project. Capture rejects
  conflicting worker ownership, and retries preserve
  separate evidence occurrences for different workers even when the bytes match.

### Schema 28 swarm upgrade and rollback

Version 0.3.0 introduces schema 28. Version 0.2.0 supports schema 27.
Check the runtime used by each writer before opening any shared store.

1. Stop the CLI, hooks and MCP workers for the project. Make and verify a
   standalone SQLite backup as described [below](#schema-27-upgrade-and-rollback).
   Keep the original transcripts. Test the upgrade against a copy first.
2. Use v0.3.0 for every writer. The first store setup runs
   the published migrations through 027 and adds swarm evidence in 028.
   It clears cached rankings so they can be rebuilt with independent checks.
   Existing merge receipts and their recorded policy stay intact.
3. Earlier experimental swarm databases used versions 23–25 for unrelated
   tables. The upgrader recognizes those layouts, applies the missing release
   migrations, and copies the reports and observations in one transaction.
   A missing method remains unknown. Earlier captures that already lost
   worker identity cannot be reconstructed from a shared evidence row.
   If the layout is mixed or unfamiliar, keep the database for inspection
   and restore a known backup. Never edit the schema version by hand.
4. Verify database integrity, drain queued captures and check a known claim
   with `cognikernel why . <id> --json`. To roll back, stop writers, retain
   the upgraded store and restore the verified snapshot into a separate
   data directory. Use the matching old runtime on the restored copy only.
   Changes after the snapshot require separate recovery.

## [0.2.0]

### Schema 27 upgrade and rollback

1. Stop Claude and Codex capture and any other CogniKernel writers for the
   affected stores. Create a standalone backup of each project database with
   SQLite's backup API or the SQLite CLI's `.backup` command. Verify the backup
   with `PRAGMA integrity_check` and `PRAGMA foreign_key_check`.
2. Upgrade the store, then verify that queued jobs complete and that recall
   returns expected claims.
3. To roll back, stop writers again and keep the upgraded store. Restore the
   backup into a separate data directory under `projects/` with its original
   database filename. Check that the effective project configuration points
   the previous runtime at that directory before resuming capture. The backup
   contains work through the backup point. Preserve the original transcripts
   for any later captures that need replay.

### Fixed

- Identical transcript chunks now keep their own evidence IDs when they belong
  to different sessions, sources, or predecessor records. Schema 23 preserves
  existing IDs and links as recorded.
- `cognikernel reset` now clears the project's search index, render ledger,
  write cache, and quality counters along with its stored claims and evidence.
- Reworded decisions go through supersession checks before they can replace an
  older claim. Reversing the direction of a decision no longer counts as a
  repeat of the original.
- The worker records when it archives a claim, so `cognikernel show --as-of`
  can place that claim accurately before and after its archive time.
- Project setup merges the CogniKernel MCP server into existing Claude
  configuration, uses the Python environment that ran `init`, and reports
  malformed harness settings before writing configuration files.
- Project config reports mistyped flags and invalid budgets and uses the
  next available value. Section budget overrides apply per section.
- Capture now commits evidence and its extraction job together. Schema 24
  records committed merges for each capture, including empty and rejected
  batches. It preserves existing replay markers from provenance and job
  acknowledgements. Stop older workers before opening the store with schema 24.
- Inline extraction, queue workers, and manual replay now normalize captured
  transcripts the same way and use the stored Git diff and commit SHA. Manual
  replay completes the original job, and malformed JSONL records no longer
  prevent valid records in the same capture from being processed.
- Rebuilds read the source database without upgrading it and preserve capture
  metadata in a separate database. Partial rebuilds copy the older evidence
  they need to reconstruct selected captures.
- The operating system holds each project's worker lock for the life of the
  drain. Recovery can resume jobs as soon as the previous worker exits.
- Schema 25 records decay once per project and session, including interleaved
  sessions. It carries forward the last recorded decay session for each
  project. Stop older CogniKernel workers and writers before upgrading a shared store.
- Project registration records the path that owns the selected store. Codex
  sync includes subdirectory sessions owned by that store and respects
  independently registered projects. Doctor reports conflicting legacy
  registrations without editing them.
- Projection rebuilds save the watermark and rendered inputs from a single
  transaction. The newest event advances the watermark even when it is
  hidden. Event and import-graph changes invalidate cached projections.
- Evidence receipts now record the effective extractor, any fallback, and
  the supersession settings used by the merge. `cognikernel why` reports this
  policy when available. Installation and doctor fingerprint local encoder
  files for reuse during inference. Worker logs follow the project data directory.
- Writable connections reject stores with a newer schema. Workers stop
  without retrying, and `cognikernel doctor` reports both versions through
  a read-only check.
- Extraction jobs reuse their database connection through merge and recheck the
  schema before writing. Workers also reuse the claim connection to check for
  queued work when a claim returns empty.
- Recall and related-memory lookups open initialized stores read-only.
  Older stores still run migrations before querying.
- `doctor`, `failures`, `show --as-of`, `explain-recall`, and `why` use the
  same read-only path for initialized stores. `doctor` reuses its inspection
  connection for subsystem checks. `failures --replay` can still recover and
  complete a dead-lettered job.
- Merge reuses an event's computed embedding when scoring supersession
  candidates. Broad and filtered extraction both apply captured Git changes
  after transcript classification.
- Codex sync stops its bounded header read as soon as it finds session
  metadata, reducing how much content it reads from unrelated rollouts.
- Supersession skips model scoring for pairs that cannot affect the result.
  The original cross-encoder shortlist still bounds which pairs can match.
- Merge can score cross-encoder batches before taking the SQLite write lock.
  It rebuilds each shortlist inside the transaction and reuses scores for
  identical ordered model inputs. With a cold embedding model, preparation
  is limited to the first candidate.
- When the embedding model is warm, merge prepares eligible event vectors
  before taking the SQLite write lock. It persists vectors with the admitted
  events and computes any missing vectors on demand.
- Lexical supersession stops edit-distance comparisons once they cannot reach
  the existing match threshold.
- Opt-in merge diagnostics record SQLite lock acquisition, lock hold, elapsed
  merge time, and cross-encoder preparation counts in local JSON Lines files.
- Broad extraction preserves explicit user declarations that name the next
  thread when the salience head marks them as noise.

---

## [0.1.3] — 2026-09-14

Memory that is more careful about what it keeps, and can explain itself. This
release fixes a fresh-install break that left the memory tools missing, picks the
right open work item for the session block, stops keeping the assistant's own
narration as decisions, keeps memory together when a session changes into a
subdirectory, and corrects the token figures CogniKernel and its benchmark
reported. It adds three commands for asking memory why.

### Changed

- **New projects no longer refuse the first read of every file in the
  skeleton.** `cognikernel init` used to switch on "strict" mode, which turns
  away Claude's first attempt to read any file listed in the project skeleton
  and lets a second attempt through, on the idea that the skeleton's
  signatures would often be enough. They rarely were: across the four-project
  benchmark, 89% of those refusals were followed straight away by the same
  read, so each one cost an extra round trip — more time and more tokens — and
  saved nothing. New projects now start in "advisory" mode. The rule that did
  work stays on for everyone: re-reading a file already read in the same
  session is still refused, and that refusal was almost never retried.
  Existing projects keep whatever their `.cognikernel/config.toml` says; set
  `hook_policy = "strict"` there to opt back in.

### Fixed

- **The assistant's own running commentary was being remembered as project
  decisions.** Two kinds of it reached the session block. Lines like
  "Now let's run the full test suite." or "Let me check the frontend structure
  first." were stored as decisions and open work items. They now count as the
  assistant narrating its next step and rank at half weight, including ones
  already in your store; a sentence that gives a reason ("…instead, because it
  matches production") is still kept as a decision. And short "Label: value"
  lines that frame an answer or report a result — "Summary: …", "Verified:
  13/13 tests pass", "Answer: …" — are no longer rescued as settings, while
  settings written that way ("Max attempts: 2") still are. Found in the micro
  benchmark, where the top two decisions in one session were the agent's own
  answer lines.

- **The assistant narrating CogniKernel itself still ranked like a project
  fact.** Extraction marks lines like "CogniKernel's Stop hook will persist
  this", and since 0.1.1 the quality gate has marked statements whose subject
  is missing and file paths that don't exist. The 0.1.1 notes said marked
  claims fall out of the session block. They never did: the marks lowered a
  stored number the ranking doesn't read. Memory narration now lowers the
  claim's rank directly, to 0.15, and `cognikernel why` shows it as a `quality`
  factor. Measured on 59 real project stores, it keeps 28 lines out of 15
  projects' blocks, mostly narration and pasted tool output. The check was
  narrowed first, so a project that discusses CogniKernel in its own design, or
  says "from memory" or "graveyard" in its ordinary sense, is no longer marked.
  The gate's other marks still record what it noticed but don't change rank:
  switched on, they changed nothing or pushed out more real facts than junk.
  Hard constraints, do-not-retry entries and anything you stated keep their
  place ahead of other claims.

- **A fresh install had no memory tools at all.** CogniKernel asked for any
  version of the `mcp` library from 1.0 up. `mcp` 2.0, released 2026-07-28,
  removed a module CogniKernel's server is built on, so a new
  `pip install cognikernel` pulled in 2.x and the server stopped at startup.
  Claude Code showed it as "failed": the session-context block still arrived,
  but `recall`, `find_related`, `skeleton` and `get_session_state` were
  missing. This hit 0.1.2 for anyone who didn't already have `mcp` 1.x
  installed. The requirement is now capped below 2, and the fresh-install
  check in CI now starts the real server and requires it to list its tools.
  On 0.1.2, run `pip install "mcp<2"` to get the tools back.

- **`cognikernel telemetry` counted most API responses two or three times.**
  Claude Code writes one transcript line per piece of a response (text,
  thinking, each tool call) and repeats the response's token usage on every
  one of those lines. Telemetry added them all up, so the cache and token
  figures `cognikernel doctor` showed were inflated — by 1.9× to 3.0× on the
  benchmark projects, and by different amounts on different projects, so they
  could not even be compared with each other. Usage is now counted once per
  response. Rows recorded the old way are labelled and kept out of the
  figures; running `cognikernel telemetry <project_path>` again re-counts any
  session whose transcript still exists.

- **The session block often showed the wrong open work item.** Several
  defects compounded:
  - Every "now doing X" line the assistant wrote during a session was stored as
    a separate open work item, and nothing retired the earlier ones.
  - An ordinary instruction from you ("Add the Pydantic response schema") sat on
    the same top tier as work you had actually deferred, and could win.
  - A sentence that only pointed at a work item ("This is the active work item
    for the next session.") could replace the very item it pointed at.
  - Enough decisions could crowd the work item out of the block entirely.

  Now:
  - A later "now doing X" retires the earlier ones from the same session.
  - An explicit handoff to a later session ("Next session we will build the
    replay command") survives that and ranks above narration.
  - A plain instruction no longer outranks deferred work.
  - A pointer no longer deletes what it points at.
  - The chosen work item's space in the block is reserved before anything else
    is packed.

  Checked against all 133 work-item events from four real benchmark stores,
  kept as a frozen held-out set.

- **A replacement loop could silently delete claims.** If claims ended up each
  marked as replaced by another in a loop, which concurrent captures could
  cause, every claim in the loop dropped out of memory at once. Every
  replacement now goes through one guarded write that refuses a link that
  would close a loop, including under real concurrent writes.

- **Changing into a subdirectory mid-session split memory into a second
  project.** Memory was keyed on whichever directory a session ended in, so an
  agent that ran `cd packages/core` wrote the rest of its decisions to a
  separate, empty store; on one real project, 7 of 8 captures went there.
  Captures from a subdirectory now go to the store that already exists for the
  enclosing git repository. A store is never created automatically at the
  repository root, so projects inside a larger repository (a dotfiles or
  `~/code` repo) don't collapse into one store.

- **Published benchmark costs were overstated.** The benchmark harness counted
  token usage once per transcript line, the same bug as `cognikernel
  telemetry` above. `docs/benchmark.md` and the README now use corrected
  figures. Against native auto-memory, CogniKernel is cheaper on Relay (−25.0%)
  and Toolbelt (−19.3%) and within a few percent on Conductor and Taskflow.
  Against no memory at all, it costs 23% more on Relay.

- **`cognikernel doctor` pointed at the wrong folder for missing models.** When
  the fine-tuned models weren't installed, `doctor` said they were "expected
  at" a path inside the Python install, which is not where `cognikernel
  install-heads` puts them. It now names `~/.cognikernel/models/…` (or the
  override you set). Loading was never affected.

### Added

- **The session block says which session an unfinished work item came from.**
  When the open work item was started in an earlier session, it is tagged with
  that session's place and day, like `Working on: build the replay command
  (S1 · 09-12)`. Measured on 60 project stores, 31 blocks carry the tag and
  they grow by 0.8%.

- **`cognikernel why <project_path> <subject>` explains a claim.** Give it a claim id
  (`#123`) or words from the claim, and it shows what the claim says, which
  session it came from — as "session 2 of 4", in the order the sessions
  happened, not as an opaque id — and the sentence in the conversation it was
  extracted from, and who said it. It also shows what the quality gate noted
  when the claim was admitted, why it ranks where it does — its weight in the
  session block broken into the factors that produce it (type, how recently
  and how often it came up, how central and how active its files are, and any
  quality demote), or which claim it was folded into — and its history: the claims it
  replaced or was replaced by, when, and which rule decided it. Replaced claims can be looked
  up too, which is the point when you are asking why memory changed its mind.
  Anything the store did not record — the commit a claim was captured
  against, or a precise sentence position, which the current extractor never
  saves — is named as "not recorded" instead of being left out. The source
  sentence is found by searching the claim's own evidence, so it is shown as
  located, not as recorded. Long histories are shortened around the claim;
  `--json` keeps everything. It changes nothing in memory, but like every
  command it first brings an older store's schema up to date.

- **`cognikernel show --as-of <when>` shows what memory believed at a past
  time.** Give it a date (the end of that day), a date and time, or a git
  commit, and it lists the claims that were live then: anything created later
  is left out, and anything replaced or archived at a recorded time by then is
  counted as ended.
  It also says how far back it can be trusted. CogniKernel only started
  recording *when* a claim was replaced or archived in this release, so on an
  older store every replaced claim has no end time. Those are listed
  separately under "Timing unknown" — never guessed to be live or gone — and
  the output states from which date end times exist. Ranking is rebuilt from
  the sessions up to that time; how central a file is still comes from
  today's code, and the output says so.

- **`cognikernel explain-recall <project_path> <query>` shows why memory
  retrieved what it did — and why it didn't retrieve something.** It lists the words actually
  searched, whether each search method was available (keyword search, and
  meaning-based search, which needs the embedding model loaded), and every
  candidate each method found, with its rank and whether it made the cut for
  the `recall` tool. It then walks the per-prompt push step by step: what was
  dropped for just repeating the prompt, what the session had already seen,
  and a reason for every accept or reject ("dense rank 7 > 5", "only 1 shared
  term, needs 2"), and which claims the injection size limit leaves out. Add
  `--claim #123` to ask about one claim — including one that was replaced,
  which recall never searches. The explanation runs the
  same code recall and the push run, so it can't describe something they
  don't do.

- **`cognikernel doctor` shows how many extra round trips CogniKernel's own
  tools caused.** It now reports how many API responses a project's sessions
  took, and what share of them CogniKernel added: responses that only called
  a memory tool, reads it refused, and retries of those refused reads. This is
  the cost that matters for "does memory cost more than not having it" — the
  injected block itself is only 1–2% of a session's cost.

- **A `tool_guidance` setting in `.cognikernel/config.toml`.** `"eager"` (the
  default, unchanged) tells Claude to check the skeleton or call `recall`
  before reading files. `"lean"` keeps the tools and the skeleton but stops
  asking for a check before every read: on the benchmark, a `skeleton` call
  was followed by a read of the same file 41–67% of the time anyway. It exists
  to measure whether that advice pays for itself; the default changes only if
  it does.

### Notes

- Schema migrates automatically on first open (v20 → v22): belief-history
  columns (021) and round-trip telemetry columns (022). Existing rows are not
  rewritten.

---

## [0.1.2] — 2026-08-15

Four fixes to how CogniKernel decides which files belong in your project
skeleton (the summary Claude sees instead of reading every file), one fix
to a tool that was silently missing an entire category of edits, and one
promise the `skeleton` tool made that it wasn't actually keeping.

### Fixed

- **Large projects got worse file rankings than small ones, for no reason
  related to the code itself.** A scoring bug meant a file's "how central
  is this file to the rest of the codebase" score counted for a lot on a
  small project and almost nothing on a large one — so the same file could
  rank very differently depending only on how many files were around it,
  not on anything about the file. This is now scale-independent: a file's
  importance is measured the same way regardless of project size.

- **CogniKernel was making files worse before it removed them.** When a
  project had too many files to fit in the budget, it used to first strip
  detail (methods, signatures) from *every* file, and only then start
  removing whole files. That meant you'd sometimes get thin, stripped-down
  summaries of files you'd never touch, while a file you actually needed
  got cut anyway. It now drops the least useful whole files first, and only
  trims detail as a last resort if one remaining file still doesn't fit.

- **Test files were pushing real source code out of the picture.** Test
  files naturally contain lots of small functions (one per test case), which
  made them look "important" by the old scoring and let them outrank the
  actual application code — in this project's own skeleton, a test file
  ranked *above every real source file*. Test and tooling files are now
  deliberately weighted lower (not hidden — you still work on tests), so
  real source code wins the limited space by default.

- **A "this file was recently worked on" bonus couldn't tell files apart.**
  Any file mentioned a couple of times got the exact same boost, whether
  that activity was from an hour ago or several sessions back — and a file
  touched only once, even in the session that just ended, got no boost at
  all. In a real, measured case this caused a file someone had *just
  edited* to be dropped from the skeleton in favor of an older file that
  happened to be mentioned more times, further in the past. The boost is
  now a sliding scale that weighs both how recently and how often a file
  came up, so a just-edited file reliably outranks a stale one it previously
  lost to.

- **Editing files with `MultiEdit` didn't update CogniKernel's understanding
  of them at all.** `MultiEdit` — the tool Claude Code uses for most
  multi-part edits — was never wired up to refresh a file's entry after a
  change, so its skeleton listing could silently go stale the moment you
  used it. This is now treated exactly like a normal edit.

- **The `skeleton` tool's "you'll get the full picture" promise wasn't
  fully true.** This tool exists so you can ask for one file's complete,
  unabridged details — notably, it's what CogniKernel itself tells you to
  use after declining to let you re-read a file it's already summarized.
  But a separate internal limit meant a class with, say, 18 methods still
  only showed 5 of them, even through this "full detail" path. It now
  genuinely returns everything for that file.

- **Trimmed-down file listings didn't say anything was missing.** If a file
  had more methods or functions than fit in the summary, the extra ones were
  quietly dropped with no indication anything had been cut — it just looked
  complete. Listings now say so explicitly, e.g. `(+3 more public symbols
  not shown)`, so you know to look closer instead of assuming you've seen
  everything.

### Added

- **The groundwork for smarter "recently active" tracking.** CogniKernel now
  records every real file edit per work session in its own dedicated table.
  Nothing uses this data yet in this release — it's being collected so a
  future release can rank files by genuine edit activity instead of the
  current mention-based heuristic.

### Notes

- Schema migrates automatically on first open (v19 → v20). Existing stores
  are not rewritten.
- Adaptive per-project token budgets remain designed but not shipped in this
  release.

---

## [0.1.1] — 2026-08

### Fixed

- **TypeScript/JavaScript symbol extraction was dead for every `pip install`.**
  `tree-sitter-language-pack` changed its binding at 1.13.0 — the native
  `parse_bytes()` / `root_node()` / `kind()` *methods* became py-tree-sitter
  `parse()` / `.root_node` / `.type` *properties*. `pyproject.toml` declared an
  unbounded `>=1.0`, so a fresh install resolved 1.14.0 and every accessor
  raised `AttributeError`. Extraction fails open by design, so the failure was
  silent: `typescript_support_status()` returned `False` and valid TypeScript
  produced **0 nodes, 0 edges**. Our own environment was pinned to 1.9.1 by
  `uv.lock`, which is why CI never saw it.

  Extraction now routes through adapters that accept **both** binding shapes,
  so no one on an older pack is stranded. Verified producing identical output
  on 1.9.1 and 1.14.0.

- **Grounding penalised languages the symbol walk cannot parse.** The path
  inventory is built from a discovery walk that globs only
  `.py/.ts/.tsx/.js/.jsx`, so a real `internal/db/pool.go` was absent for
  reasons unrelated to whether it exists — and was marked `unverified` with its
  weight halved. Every component event in a Go, Rust, Java, or C# project would
  have been pushed off the budget-ranked block. Grounding now applies only to
  file types the inventory actually covers.

- **File paths written as dotfiles, `./`-relative, absolute, or with Windows
  separators were invisible.** The path pattern's lookbehind blocked any path
  preceded by `.`, `/`, or `\`, and its body class carried no backslash, so
  `.claude/settings.json`, `./src/foo.py`, `/srv/app/main.py`, and every
  `C:\...\file.py` produced no match at all. Absolute paths additionally
  required a project root to resolve, which is now threaded through.

- **Catastrophic backtracking in the path pattern.** A run such as
  `a./a./a./…` with no valid extension backtracked exponentially — 3.3 s at 22
  repetitions and climbing, enough to stall extraction on a hostile transcript.
  The pre-existing pattern shared the flaw. Now linear, with regression tests.

- **Descriptions beginning with a file path were corrupted** by sentence-case
  capitalisation rewriting `src/…` to `Src/…`, which then matched nothing in
  the codebase.

- **Vendored and cached files crowded out first-party code in the skeleton.**
  Discovery now respects `.gitignore`, skips `.uv-cache`, `.claude`,
  `.pytest_tmp`, `.ruff_cache`, `target`, `vendor` and similar, and ranks
  candidates so project code wins the file budget rather than walk order
  deciding. Stale out-of-scope nodes are pruned from existing graphs. Measured
  on this repository: the symbol graph went from 4,655 of 4,934 nodes (94%)
  vendored to zero, and the Codebase skeleton section changed from describing
  the `attrs` library to describing the project.

### Added

- **Quality gate on the event write path.** Every extracted event now passes
  through admission control before storage, returning admit / downgrade /
  reject. Harness and compaction boilerplate is rejected outright; statements
  whose subject exists only in unstated context are downgraded so they fall off
  the ranked block while remaining reachable through `recall` and
  `find_related`. Measured across 8,840 real stored statements: 0.42% rejected,
  3.98% downgraded.

- **Path grounding** — referential integrity between stored memory and the
  actual codebase. Unknown paths are downgraded rather than dropped, since new
  files are legitimate; only near-miss truncations of a known path are
  rejected.

- **`quality_telemetry` table** (schema v19) recording per-rule gate activity,
  surfaced by `cognikernel doctor`.

- **Render-time structural invariants** — box-drawing artifacts and cross-type
  duplicate statements are filtered from the injected block. The filter runs
  over the event set before assembly so the render ledger stays accurate.

### Notes

- Multi-language symbol extraction (Go, Rust, Java) is **designed but not
  shipped** in this release. Those files are tracked in the component map but
  produce no symbols.
- Schema migrates from v18 to v19 automatically on first open. Existing stores
  are not rewritten; the fixes prevent new defects rather than repairing old
  ones, and existing low-quality entries decay out.

---

## [0.1.0] — 2026-07

Initial public release.
