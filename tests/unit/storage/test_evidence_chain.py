"""Tests for chained delta evidence (Sprint I / I3).

AUDIT INVARIANT (from session.py §6.5(c) + I3 spec):
  load_full_transcript(evidence_id) must produce byte-exact reconstruction of
  the original JSONL, regardless of whether evidence was stored as:
    (a) a single full-content blob (legacy / compaction fallback), or
    (b) a chain of delta chunks (root + N deltas).

  Given the same reconstructed bytes + extractor version, the extraction
  pipeline produces the same (event_type, content_hash, payload) set.
"""
from __future__ import annotations

import pytest

from cognikernel.storage.cursors import (
    IngestCursor,
    compute_anchor,
    slice_storage_delta,
)
from cognikernel.storage.evidence import load_full_transcript, store_evidence


def _make_jsonl(n: int) -> str:
    return "\n".join(f'{{"seq":{i},"type":"user","text":"turn {i}"}}' for i in range(n)) + "\n"


class TestChainReconstruction:
    def test_each_chain_prefix_roundtrips(self, conn):
        lines = _make_jsonl(60).splitlines(keepends=True)
        tail = None
        for start in (0, 20, 40):
            chunk = "".join(lines[start : start + 20]).encode("utf-8")
            tail = store_evidence(conn, "p", "s", "transcript", chunk, prev_evidence_id=tail)
            assert load_full_transcript(conn, tail) == _make_jsonl(start + 20).encode("utf-8")

    def test_root_load_equals_chain_load(self, conn):
        """A single full-content store must produce the same bytes as a two-chunk chain."""
        full = _make_jsonl(30)
        lines = [ln for ln in full.splitlines() if ln.strip()]

        # Full blob.
        full_bytes = full.encode("utf-8")
        e_full = store_evidence(conn, "p", "s1", "transcript", full_bytes)

        # Two-chunk chain producing identical content.
        root = ("\n".join(lines[:15]) + "\n").encode("utf-8")
        delta = ("\n".join(lines[15:]) + "\n").encode("utf-8")
        e_root = store_evidence(conn, "p", "s2", "transcript", root)
        e_delta = store_evidence(conn, "p", "s2", "transcript", delta, prev_evidence_id=e_root)

        assert load_full_transcript(conn, e_full) == load_full_transcript(conn, e_delta)

    def test_cycle_detection_raises(self, conn):
        """A malformed chain with a cycle must raise ValueError."""
        bad_id = store_evidence(conn, "p", "s", "transcript", b"cycle")
        conn.execute("UPDATE raw_evidence SET prev_evidence_id=? WHERE id=?", (bad_id, bad_id))
        conn.commit()
        with pytest.raises(ValueError, match="Cycle"):
            load_full_transcript(conn, bad_id)

    def test_broken_chain_raises(self, conn):
        with pytest.raises(ValueError, match="not found"):
            load_full_transcript(conn, 9999)

    @pytest.mark.parametrize("change", ["project", "actor", "source", "parent", "revision", "checkout"])
    def test_replay_rejects_delta_from_different_owner(self, conn, change):
        keys = {"project": "p", "actor": "worker", "source": "jsonl_transcript"}
        scope = {"swarm_parent": "lead", "swarm_cwd": "/checkout", "head_sha": "abc"}
        first = store_evidence(conn, *keys.values(), b"first\n", metadata=scope)
        if change in keys:
            keys[change] = "codex_rollout" if change == "source" else "other"
        else:
            scope[{"parent": "swarm_parent", "checkout": "swarm_cwd", "revision": "head_sha"}[change]] = "other"
        second = store_evidence(conn, *keys.values(), b"second\n", metadata=scope, prev_evidence_id=first)
        with pytest.raises(ValueError, match="crosses capture owners"):
            load_full_transcript(conn, second)

    @pytest.mark.parametrize("worker_first", [False, True])
    def test_replay_rejects_mixed_worker_and_ordinary_chain(self, conn, worker_first):
        worker = {"swarm_parent": "lead", "swarm_cwd": "/checkout", "head_sha": "abc"}
        first_metadata, second_metadata = (worker, {}) if worker_first else ({}, worker)
        first = store_evidence(conn, "p", "s", "transcript", b"first\n", metadata=first_metadata)
        second = store_evidence(
            conn, "p", "s", "transcript", b"second\n", metadata=second_metadata, prev_evidence_id=first,
        )
        with pytest.raises(ValueError, match="crosses capture owners"):
            load_full_transcript(conn, second)

    def test_replay_rejects_ordinary_chain_across_projects(self, conn):
        first = store_evidence(conn, "p", "s", "transcript", b"first\n")
        second = store_evidence(conn, "other", "s", "transcript", b"second\n", prev_evidence_id=first)
        with pytest.raises(ValueError, match="crosses capture owners"):
            load_full_transcript(conn, second)


class TestSliceStorageDelta:
    def test_no_cursor_returns_full_and_not_delta(self):
        jsonl = _make_jsonl(20)
        content, is_delta, has_new = slice_storage_delta(jsonl, cursor=None)
        assert not is_delta
        assert has_new
        assert content == jsonl.encode("utf-8")

    def test_delta_returns_only_new_lines(self):
        full = _make_jsonl(40)
        lines = [ln for ln in full.splitlines() if ln.strip()]
        anchor = compute_anchor(lines, 20)
        cursor = IngestCursor("p", "s", last_line_count=20, anchor_sha256=anchor,
                               updated_at=0, last_evidence_id=1)
        content, is_delta, has_new = slice_storage_delta(full, cursor)
        assert is_delta
        assert has_new
        delta_lines = [ln for ln in content.decode("utf-8").splitlines() if ln.strip()]
        assert len(delta_lines) == 20
        assert all(f'"seq":{i}' in delta_lines[i - 20] for i in range(20, 40))

    def test_compaction_fallback_not_delta(self):
        full = _make_jsonl(40)
        cursor = IngestCursor("p", "s", last_line_count=20, anchor_sha256="bad",
                               updated_at=0, last_evidence_id=1)
        _, is_delta, has_new = slice_storage_delta(full, cursor)
        assert not is_delta
        assert has_new

    def test_no_new_lines_signals_skip(self):
        """Same content as the cursor high-water mark — caller must skip storage."""
        full = _make_jsonl(30)
        lines = [ln for ln in full.splitlines() if ln.strip()]
        anchor = compute_anchor(lines, 30)
        cursor = IngestCursor("p", "s", last_line_count=30, anchor_sha256=anchor,
                               updated_at=0, last_evidence_id=1)
        content, is_delta, has_new = slice_storage_delta(full, cursor)
        assert not has_new
        assert not is_delta
        assert content == b""

    def test_delta_plus_root_concat_equals_full(self):
        """The storage invariant: root_bytes + delta_bytes = full transcript bytes."""
        full = _make_jsonl(50)
        lines = [ln for ln in full.splitlines() if ln.strip()]

        anchor = compute_anchor(lines, 25)
        cursor = IngestCursor("p", "s", last_line_count=25, anchor_sha256=anchor,
                               updated_at=0, last_evidence_id=None)

        root_bytes = ("\n".join(lines[:25]) + "\n").encode("utf-8")
        delta_bytes, is_delta, has_new = slice_storage_delta(full, cursor)
        assert is_delta and has_new
        assert root_bytes + delta_bytes == full.encode("utf-8")

    def test_raw_root_without_trailing_newline_joins_safely(self, conn):
        """Gamma post-mortem F6: a root stored raw (no trailing newline) must not
        corrupt the boundary line when concatenated with a delta chunk."""
        full = _make_jsonl(20)
        lines = [ln for ln in full.splitlines() if ln.strip()]

        root_raw = "\n".join(lines[:10])          # NO trailing newline (raw on-disk form)
        delta = ("\n".join(lines[10:]) + "\n")

        e0 = store_evidence(conn, "p", "s", "transcript", root_raw.encode("utf-8"))
        e1 = store_evidence(conn, "p", "s", "transcript", delta.encode("utf-8"),
                            prev_evidence_id=e0)

        reconstructed = load_full_transcript(conn, e1).decode("utf-8")
        rec_lines = [ln for ln in reconstructed.splitlines() if ln.strip()]
        assert len(rec_lines) == 20              # boundary line NOT merged into one
        assert rec_lines[9] == lines[9]
        assert rec_lines[10] == lines[10]
