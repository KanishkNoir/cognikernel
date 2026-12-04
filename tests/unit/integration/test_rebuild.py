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
    def test_dry_run_returns_evidence_count(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        result = rebuild_from_raw(project_path, dry_run=True, config=cfg)
        assert result["dry_run"] is True
        assert result["evidence_count"] >= 1

    def test_dry_run_does_not_create_sidecar(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        result = rebuild_from_raw(project_path, dry_run=True, config=cfg)
        # sidecar_path is reported but the file must not exist
        sidecar = Path(result["sidecar_path"])
        assert not sidecar.exists()

    def test_dry_run_reports_sidecar_path(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        result = rebuild_from_raw(project_path, dry_run=True, config=cfg)
        assert result["sidecar_path"].endswith(".rebuild")

    def test_dry_run_empty_project_returns_zero(
        self, project_path: Path, cfg: Config
    ) -> None:
        result = rebuild_from_raw(project_path, dry_run=True, config=cfg)
        assert result["evidence_count"] == 0
        assert not cfg.projects_dir.exists()


# ── sidecar creation ──────────────────────────────────────────────────────────

class TestSidecarCreation:
    def test_creates_sidecar_db_file(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        result = rebuild_from_raw(project_path, config=cfg)
        assert Path(result["sidecar_path"]).exists()

    def test_sidecar_path_format(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        project_id = hash_project_path(project_path)
        db_path = get_db_path(cfg, project_id)
        result = rebuild_from_raw(project_path, config=cfg)
        assert result["sidecar_path"] == str(db_path.parent / (db_path.name + ".rebuild"))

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

    def test_sidecar_has_valid_schema(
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
        assert {"events", "raw_evidence", "event_provenance"} <= tables

    def test_rebuild_records_source_in_meta(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        result = rebuild_from_raw(project_path, config=cfg)
        sidecar_path = Path(result["sidecar_path"])
        with get_connection(sidecar_path) as conn:
            src = conn.execute(
                "SELECT value FROM meta WHERE key='rebuild_source'"
            ).fetchone()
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

    def test_sidecar_has_events(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        result = rebuild_from_raw(project_path, config=cfg)
        sidecar_path = Path(result["sidecar_path"])
        with get_connection(sidecar_path) as conn:
            count = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        assert count > 0
        assert result["total_extracted"] >= 0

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

    def test_returns_stats_dict_with_expected_keys(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        result = rebuild_from_raw(project_path, config=cfg)
        for key in (
            "sidecar_path",
            "evidence_count",
            "sessions_processed",
            "total_extracted",
            "total_inserted",
            "total_updated",
            "errors",
            "since_evidence_id",
        ):
            assert key in result

    def test_stats_values_are_non_negative(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        result = rebuild_from_raw(project_path, config=cfg)
        for key in ("evidence_count", "sessions_processed", "total_extracted",
                    "total_inserted", "total_updated", "errors"):
            assert result[key] >= 0


# ── since filter ──────────────────────────────────────────────────────────────

class TestSinceFilter:
    def test_since_zero_processes_all_evidence(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        result = rebuild_from_raw(project_path, since_evidence_id=0, config=cfg)
        assert result["evidence_count"] >= 2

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
        assert partial["evidence_count"] < full["evidence_count"]


# ── idempotency ───────────────────────────────────────────────────────────────

class TestIdempotency:
    def test_second_rebuild_overwrites_first(
        self, seeded_project: tuple[Path, Config]
    ) -> None:
        project_path, cfg = seeded_project
        r1 = rebuild_from_raw(project_path, config=cfg)
        r2 = rebuild_from_raw(project_path, config=cfg)
        # Both runs succeed and produce a valid sidecar at the same path.
        assert r1["sidecar_path"] == r2["sidecar_path"]
        sidecar_path = Path(r2["sidecar_path"])
        assert sidecar_path.exists()

    def test_repeated_rebuild_produces_same_key_set(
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
        r2 = rebuild_from_raw(project_path, config=cfg)
        assert _key_set(r1["sidecar_path"]) == _key_set(r2["sidecar_path"])


# ── empty project ─────────────────────────────────────────────────────────────

class TestEmptyProject:
    def test_rebuild_empty_project_succeeds(
        self, project_path: Path, cfg: Config
    ) -> None:
        result = rebuild_from_raw(project_path, config=cfg)
        assert result["evidence_count"] == 0
        assert result["errors"] == 0
        assert Path(result["sidecar_path"]).exists()
        assert not (cfg.projects_dir / f"{hash_project_path(project_path)}.db").exists()

    def test_rebuild_empty_project_zero_events(
        self, project_path: Path, cfg: Config
    ) -> None:
        result = rebuild_from_raw(project_path, config=cfg)
        sidecar_path = Path(result["sidecar_path"])
        with get_connection(sidecar_path) as conn:
            count = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        assert count == 0
