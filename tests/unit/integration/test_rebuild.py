"""Tests for cognikernel.integration.session.rebuild_from_raw (sidecar mode)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cognikernel.config import Config
from cognikernel.integration.session import rebuild_from_raw, session_end
from cognikernel.storage.connection import get_connection, get_db_path, hash_project_path
from cognikernel.storage.migrations import run_migrations


TRANSCRIPT_A = (
    "We decided to use SQLite for local storage because it requires no external server. "
    "This is a hard constraint: never store secrets in plain text configuration files."
)
TRANSCRIPT_B = (
    "We decided to adopt async/await throughout the API layer. "
    "This is a hard constraint: all database calls must use connection pooling."
)


# ── fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    return Config(cognikernel_dir=tmp_path / "cognikernel")


@pytest.fixture
def project_path(tmp_path: Path) -> Path:
    p = tmp_path / "myproject"
    p.mkdir()
    return p


@pytest.fixture
def seeded_project(project_path: Path, cfg: Config) -> tuple[Path, Config]:
    """Project with two sessions of evidence already written."""
    session_end(project_path, "sess1", TRANSCRIPT_A, config=cfg)
    session_end(project_path, "sess2", TRANSCRIPT_B, config=cfg)
    return project_path, cfg


# ── dry-run ───────────────────────────────────────────────────────────────────

class TestDryRun:
    def test_dry_run_reports_evidence_and_path_without_creating_sidecar(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        result = rebuild_from_raw(project_path, dry_run=True, config=cfg)
        assert result["dry_run"] is True
        assert result["evidence_count"] == 2
        sidecar = Path(result["sidecar_path"])
        assert sidecar.suffix == ".rebuild"
        assert not sidecar.exists()

    def test_dry_run_empty_project_returns_zero(
        self, project_path: Path, cfg: Config
    ) -> None:
        result = rebuild_from_raw(project_path, dry_run=True, config=cfg)
        assert result["evidence_count"] == 0
        assert not cfg.projects_dir.exists()


# ── sidecar creation ──────────────────────────────────────────────────────────

class TestSidecarCreation:
    def test_creates_sidecar_at_expected_path(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        project_id = hash_project_path(project_path)
        db_path = get_db_path(cfg, project_id)
        result = rebuild_from_raw(project_path, config=cfg)
        assert result["sidecar_path"] == str(db_path.parent / (db_path.name + ".rebuild"))
        assert Path(result["sidecar_path"]).is_file()

    def test_source_db_is_untouched(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        project_id = hash_project_path(project_path)
        db_path = get_db_path(cfg, project_id)

        with get_connection(db_path) as conn:
            before = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]

        rebuild_from_raw(project_path, config=cfg)

        with get_connection(db_path) as conn:
            after = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]

        assert before == after

    def test_sidecar_schema_and_source_metadata(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        result = rebuild_from_raw(project_path, config=cfg)
        sidecar_path = Path(result["sidecar_path"])
        with get_connection(sidecar_path) as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            src = conn.execute(
                "SELECT value FROM meta WHERE key='rebuild_source'"
            ).fetchone()
        assert {"events", "raw_evidence", "event_provenance"} <= tables
        assert src is not None


# ── content integrity ─────────────────────────────────────────────────────────

class TestContentIntegrity:
    def test_sidecar_preserves_equal_chunks_at_different_positions(
        self, project_path: Path, cfg: Config
    ) -> None:
        from cognikernel.storage.evidence import load_full_transcript, store_evidence

        project_id = hash_project_path(project_path)
        with get_connection(get_db_path(cfg, project_id)) as conn:
            run_migrations(conn)
            chunk = b"We decided to use SQLite for local storage.\n"
            root = store_evidence(conn, project_id, "s", "transcript", chunk)
            tail = store_evidence(
                conn, project_id, "s", "transcript", chunk, prev_evidence_id=root
            )
            conn.execute("UPDATE raw_evidence SET llm_extractor_version='old' WHERE id=?", (tail,))
            conn.commit()
            original = conn.execute("SELECT * FROM raw_evidence ORDER BY id").fetchall()

        result = rebuild_from_raw(project_path, config=cfg)
        with get_connection(Path(result["sidecar_path"])) as conn:
            assert conn.execute("SELECT * FROM raw_evidence ORDER BY id").fetchall() == original
            assert load_full_transcript(conn, tail) == chunk * 2

    def test_partial_rebuild_copies_ancestors_and_linked_diff(self, project_path, cfg, monkeypatch):
        from cognikernel.extraction import pipeline
        from cognikernel.storage.evidence import load_evidence, load_full_transcript

        prefix = "\n".join(f"Status update {i}" for i in range(26)) + "\n"
        root = session_end(project_path, "s", prefix, config=cfg)["evidence_id"]
        head = "a" * 40
        diff = "diff --git a/archive.py b/archive.py\n"
        full_text = prefix + TRANSCRIPT_A
        tail = session_end(project_path, "s", full_text, config=cfg, git_diff=diff, head_sha=head)
        cutoff = tail["evidence_id"] - 1
        original_extract = pipeline.extract_session
        inputs = []

        def record_input(transcript, meta, git_diff=None, **kwargs):
            inputs.append((transcript, git_diff))
            return original_extract(transcript, meta, git_diff=git_diff, **kwargs)

        monkeypatch.setattr(pipeline, "extract_session", record_input)
        result = rebuild_from_raw(project_path, since_evidence_id=cutoff, config=cfg)
        assert result["evidence_count"] == 1
        assert result["errors"] == 0
        assert inputs == [("\n".join(full_text.splitlines()[6:]), diff)]
        with get_connection(Path(result["sidecar_path"])) as conn:
            evidence = load_evidence(conn, tail["evidence_id"])
            assert evidence.prev_evidence_id == root
            assert load_full_transcript(conn, evidence.id).decode().rstrip("\n") == full_text
            assert load_evidence(conn, evidence.metadata["git_diff_evidence_id"]).content == diff.encode()
            events = conn.execute("SELECT DISTINCT evidence_id, captured_at_sha FROM events").fetchall()
            assert [tuple(row) for row in events] == [(evidence.id, head)]

    def test_rebuild_reports_bad_evidence_and_continues(self, seeded_project):
        project_path, cfg = seeded_project
        with get_connection(get_db_path(cfg, hash_project_path(project_path))) as conn, conn:
            conn.execute("UPDATE raw_evidence SET content_blob=x'00' WHERE session_id='sess1'")
        result = rebuild_from_raw(project_path, config=cfg)
        assert result["errors"] == 1
        assert result["sessions_processed"] == 1
        assert result["total_inserted"] > 0

    def test_rebuild_reports_missing_chain_predecessor(self, seeded_project):
        project_path, cfg = seeded_project
        with get_connection(get_db_path(cfg, hash_project_path(project_path))) as conn, conn:
            conn.execute("UPDATE raw_evidence SET prev_evidence_id=9999 WHERE session_id='sess1'")

        result = rebuild_from_raw(project_path, config=cfg)

        assert result["errors"] == 1
        with get_connection(Path(result["sidecar_path"])) as conn:
            assert conn.execute(
                "SELECT prev_evidence_id FROM raw_evidence WHERE session_id='sess1'"
            ).fetchone()[0] == 9999
            assert conn.execute("SELECT COUNT(*) FROM events WHERE session_id='sess1'").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM events WHERE session_id='sess2'").fetchone()[0] > 0

    def test_preview_and_rebuild_leave_legacy_source_file_untouched(self, project_path, cfg, tmp_path, monkeypatch):
        import shutil
        import zlib

        from cognikernel.storage import migrations

        legacy_migrations = tmp_path / "legacy"
        legacy_migrations.mkdir()
        for migration in sorted(migrations._MIGRATIONS_DIR.glob("*.sql"))[:5]:
            shutil.copyfile(migration, legacy_migrations / migration.name)
        project_id = hash_project_path(project_path)
        db_path = get_db_path(cfg, project_id)
        with monkeypatch.context() as patch, get_connection(db_path) as conn, conn:
            patch.setattr(migrations, "_MIGRATIONS_DIR", legacy_migrations)
            run_migrations(conn)
            conn.execute(
                """INSERT INTO raw_evidence (project_id, session_id, source_type, captured_at,
                       content_sha256, content_encoding, content_blob, original_size_bytes,
                       stored_size_bytes, metadata)
                   VALUES (?, 'legacy', 'transcript', 1, 'digest', 'zlib', ?, 0, 0, ?)""",
                (project_id, zlib.compress(TRANSCRIPT_A.encode()), json.dumps({"head_sha": "a" * 40})),
            )
        before = db_path.read_bytes(), db_path.stat().st_mtime_ns

        preview = rebuild_from_raw(project_path, dry_run=True, config=cfg)
        assert preview["evidence_count"] == 1
        assert (db_path.read_bytes(), db_path.stat().st_mtime_ns) == before
        result = rebuild_from_raw(project_path, config=cfg)
        assert result["evidence_count"] == 1
        assert result["total_inserted"] > 0
        assert (db_path.read_bytes(), db_path.stat().st_mtime_ns) == before

    def test_sidecar_evidence_rows_match_source(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        project_id = hash_project_path(project_path)
        db_path = get_db_path(cfg, project_id)

        with get_connection(db_path) as conn:
            src_count = conn.execute(
                "SELECT COUNT(*) FROM raw_evidence WHERE project_id=?",
                (project_id,),
            ).fetchone()[0]

        result = rebuild_from_raw(project_path, config=cfg)
        sidecar_path = Path(result["sidecar_path"])
        with get_connection(sidecar_path) as conn:
            sidecar_count = conn.execute(
                "SELECT COUNT(*) FROM raw_evidence WHERE project_id=?",
                (project_id,),
            ).fetchone()[0]

        assert sidecar_count == src_count == result["evidence_count"]

    def test_determinism_content_hash_set_matches(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        """Core audit invariant: (event_type, content_hash) set is identical."""
        project_path, cfg = seeded_project
        project_id = hash_project_path(project_path)
        db_path = get_db_path(cfg, project_id)

        with get_connection(db_path) as conn:
            src_keys = {
                (row["event_type"], row["content_hash"])
                for row in conn.execute(
                    "SELECT event_type, content_hash FROM events WHERE project_id=?",
                    (project_id,),
                ).fetchall()
            }

        result = rebuild_from_raw(project_path, config=cfg)
        sidecar_path = Path(result["sidecar_path"])
        with get_connection(sidecar_path) as conn:
            sidecar_keys = {
                (row["event_type"], row["content_hash"])
                for row in conn.execute(
                    "SELECT event_type, content_hash FROM events WHERE project_id=?",
                    (project_id,),
                ).fetchall()
            }

        assert src_keys
        assert src_keys == sidecar_keys

    def test_sidecar_provenance_links_valid(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        result = rebuild_from_raw(project_path, config=cfg)
        sidecar_path = Path(result["sidecar_path"])
        with get_connection(sidecar_path) as conn:
            # Every provenance row must reference an existing event and evidence.
            orphans = conn.execute(
                """
                SELECT COUNT(*) FROM event_provenance ep
                LEFT JOIN events e ON e.id = ep.event_id
                LEFT JOIN raw_evidence re ON re.id = ep.raw_evidence_id
                WHERE e.id IS NULL OR re.id IS NULL
                """
            ).fetchone()[0]
        assert orphans == 0

    def test_rebuild_stats_for_two_sessions(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        result = rebuild_from_raw(project_path, config=cfg)
        assert result["sidecar_path"]
        assert result["since_evidence_id"] == 0
        assert result["evidence_count"] == result["sessions_processed"] == 2
        assert result["total_extracted"] >= result["total_inserted"] > 0
        assert result["total_updated"] >= 0
        assert result["errors"] == 0


# ── since filter ──────────────────────────────────────────────────────────────

class TestSinceFilter:
    def test_partial_rebuild_keeps_report_on_claim_repeated_after_cutoff(self, project_path, cfg):
        from cognikernel.storage.reports import record_report, verifications

        text = "We decided to use SQLite for local storage because it requires no server."
        first = session_end(project_path, "first", text, config=cfg)["evidence_id"]
        second = session_end(project_path, "second", text, config=cfg)["evidence_id"]
        pid = hash_project_path(project_path)
        with get_connection(get_db_path(cfg, pid)) as conn:
            event, = conn.execute("SELECT id, evidence_id FROM events").fetchall()
            assert event["evidence_id"] == first
            assert record_report(conn, pid, event["id"], report_id="independent-check",
                                 kind="check", origin_id="run", method_id="query",
                                 source_evidence_id=first)
            expected = verifications(conn, pid)[event["id"]]

        rebuilt = rebuild_from_raw(project_path, since_evidence_id=first, config=cfg)
        assert rebuilt["errors"] == rebuilt["reports_unmatched"] == 0
        assert rebuilt["reports_restored"] == 1
        with get_connection(Path(rebuilt["sidecar_path"])) as conn:
            event, = conn.execute("SELECT id, evidence_id FROM events").fetchall()
            assert event["evidence_id"] == second
            assert verifications(conn, pid)[event["id"]] == expected
            assert conn.execute("SELECT source_evidence_id FROM claim_reports").fetchone()[0] == first

    @pytest.mark.parametrize("after_reports", [False, True])
    def test_partial_swarm_rebuild_keeps_prior_dissent_and_original_receipt(
        self, project_path, cfg, monkeypatch, after_reports,
    ):
        from dataclasses import replace

        from cognikernel.integration import swarm
        from cognikernel.integration.session import process_jobs, session_capture
        from cognikernel.integration.why import explain_claims
        from cognikernel.storage import jobs

        def item(kind, **fields):
            return json.dumps({"type": "response_item", "payload": {"type": kind, **fields}}) + "\n"

        node = "tests/test_cache.py::test_redis"
        observer = item("function_call", call_id="run", name="exec_command",
                        arguments=json.dumps({"cmd": "pytest -v"}))
        observer += item("function_call_output", call_id="run",
                         output=json.dumps({"exit_code": 1, "output": f"{node} FAILED [100%]"}))
        cfg = replace(cfg, capture_subagents=True, codex_sync_enabled=True)
        kwargs = dict(config=cfg, evidence_source_type="codex_rollout", swarm_parent="lead")
        first = session_end(project_path, "observer", observer, **kwargs)
        claim = item("message", role="assistant", content=f"{node} passes.")
        second = session_capture(project_path, "claimant", claim, **kwargs)
        pid = hash_project_path(project_path)
        db = get_db_path(cfg, pid)

        original_ack = jobs.ack_stage

        def interrupt(*args, **kwargs):
            raise RuntimeError("interrupted worker")

        def ack_until_merge(conn, job_id, stage, **kwargs):
            if stage == "MERGED":
                interrupt()
            return original_ack(conn, job_id, stage, **kwargs)

        with monkeypatch.context() as patch:
            if after_reports:
                patch.setattr(jobs, "ack_stage", ack_until_merge)
            else:
                patch.setattr(swarm, "capture_reports", interrupt)
            assert process_jobs(project_path, config=cfg, max_jobs=1)["failed"] == 1
        receipt = "SELECT policy FROM evidence_merge_receipts WHERE evidence_id=?"
        with get_connection(db) as conn:
            policy, = conn.execute(receipt, (second["evidence_id"],)).fetchone()
            assert json.loads(policy)["input_format"] == "codex_rollout"
            before = conn.execute("SELECT COUNT(*) FROM claim_reports").fetchone()[0]
            assert bool(before) == after_reports
        assert process_jobs(project_path, config=cfg)["processed"] == 1
        with get_connection(db) as conn:
            assert conn.execute(receipt, (second["evidence_id"],)).fetchone()[0] == policy
            current, = explain_claims(conn, pid, "test_redis")
            assert current["mention_count"] == 1
            assert current["verification"]["status"] == "disputed"
            if after_reports:
                assert conn.execute("SELECT COUNT(*) FROM claim_reports").fetchone()[0] == before

        partial = rebuild_from_raw(project_path, since_evidence_id=first["evidence_id"], config=cfg)
        assert partial["errors"] == 0
        assert partial["evidence_count"] == partial["dependency_count"] == 1
        with get_connection(Path(partial["sidecar_path"])) as conn:
            rebuilt, = explain_claims(conn, pid, "test_redis")
            assert rebuilt["verification"] == current["verification"]
            assert conn.execute(
                "SELECT source_evidence_id, passed FROM swarm_observations"
            ).fetchone()[:] == (first["evidence_id"], 0)
            assert not conn.execute("PRAGMA foreign_key_check").fetchall()

    def test_since_high_id_processes_nothing(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        result = rebuild_from_raw(project_path, since_evidence_id=999999, config=cfg)
        assert result["evidence_count"] == 0

    def test_since_filters_to_subset(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        project_id = hash_project_path(project_path)
        db_path = get_db_path(cfg, project_id)

        with get_connection(db_path) as conn:
            first_id = conn.execute(
                "SELECT MIN(id) FROM raw_evidence WHERE project_id=?",
                (project_id,),
            ).fetchone()[0]

        full = rebuild_from_raw(project_path, since_evidence_id=0, config=cfg)
        partial = rebuild_from_raw(project_path, since_evidence_id=first_id, config=cfg)
        assert full["evidence_count"] == 2
        assert partial["evidence_count"] == 1


# ── idempotency ───────────────────────────────────────────────────────────────

class TestIdempotency:
    def test_repeated_rebuild_reuses_path_and_preserves_key_set(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project

        def _key_set(sidecar_path: str) -> set:
            with get_connection(Path(sidecar_path)) as conn:
                return {
                    (row["event_type"], row["content_hash"])
                    for row in conn.execute(
                        "SELECT event_type, content_hash FROM events"
                    ).fetchall()
                }

        r1 = rebuild_from_raw(project_path, config=cfg)
        # Snapshot the first output before the second rebuild replaces it.
        first_keys = _key_set(r1["sidecar_path"])
        assert first_keys
        r2 = rebuild_from_raw(project_path, config=cfg)
        assert r1["sidecar_path"] == r2["sidecar_path"]
        assert Path(r2["sidecar_path"]).is_file()
        assert first_keys == _key_set(r2["sidecar_path"])


# ── empty project ─────────────────────────────────────────────────────────────

class TestEmptyProject:
    def test_rebuild_empty_project_succeeds(
        self, project_path: Path, cfg: Config
    ) -> None:
        result = rebuild_from_raw(project_path, config=cfg)
        assert result["evidence_count"] == 0
        assert result["errors"] == 0
        assert not (cfg.projects_dir / f"{hash_project_path(project_path)}.db").exists()
        sidecar_path = Path(result["sidecar_path"])
        assert sidecar_path.is_file()
        with get_connection(sidecar_path) as conn:
            count = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        assert count == 0
