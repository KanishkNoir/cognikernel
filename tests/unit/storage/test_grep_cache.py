"""Unit tests for the grep result cache."""
from __future__ import annotations

import time

from cognikernel.storage.grep_cache import (
    cache_key,
    invalidate_project_cache,
    lookup_grep_result,
    store_grep_result,
)


PROJECT = "proj1"


class TestCacheKey:
    def test_key_matches_persisted_cache_entry(self) -> None:
        assert cache_key("class Foo", "src/", "*.py") == "c8ecd31aa9bf50ad650a78bb"

    def test_different_pattern_different_key(self) -> None:
        assert cache_key("class Foo", "", "") != cache_key("class Bar", "", "")

    def test_different_path_different_key(self) -> None:
        assert cache_key("foo", "src/", "") != cache_key("foo", "lib/", "")

    def test_different_glob_different_key(self) -> None:
        assert cache_key("foo", "", "*.py") != cache_key("foo", "", "*.ts")


class TestLookupGrep:
    def test_miss_returns_none(self, conn) -> None:
        result = lookup_grep_result(conn, PROJECT, "missing", "", "")
        assert result is None

    def test_hits_return_cached_text_and_increment_count(self, conn) -> None:
        key = (PROJECT, "def foo", "src/", "*.py")
        text = "src/models.py:5:def foo():"
        store_grep_result(conn, *key, text)
        assert lookup_grep_result(conn, *key) == text
        assert lookup_grep_result(conn, *key) == text
        row = conn.execute("SELECT hit_count FROM grep_cache WHERE project_id=?", (PROJECT,)).fetchone()
        assert row["hit_count"] == 2

    def test_empty_result_cached(self, conn) -> None:
        store_grep_result(conn, PROJECT, "rare", "", "", "")
        result = lookup_grep_result(conn, PROJECT, "rare", "", "")
        assert result == ""

    def test_different_project_isolated(self, conn) -> None:
        store_grep_result(conn, PROJECT, "shared", "", "", "result A")
        result = lookup_grep_result(conn, "other-project-id", "shared", "", "")
        assert result is None


class TestStoreGrep:
    def test_upsert_replaces_result_and_resets_hits(self, conn) -> None:
        key = (PROJECT, "foo", "", "")
        store_grep_result(conn, *key, "old result")
        assert lookup_grep_result(conn, *key) == "old result"
        assert lookup_grep_result(conn, *key) == "old result"
        store_grep_result(conn, *key, "new result")
        row = conn.execute("SELECT hit_count FROM grep_cache WHERE project_id=?", (PROJECT,)).fetchone()
        assert row["hit_count"] == 0
        assert lookup_grep_result(conn, *key) == "new result"

    def test_sets_cached_at(self, conn) -> None:
        before = int(time.time() * 1000)
        store_grep_result(conn, PROJECT, "ts", "", "", "result")
        after = int(time.time() * 1000)
        ts = conn.execute(
            "SELECT cached_at FROM grep_cache WHERE project_id = ? AND pattern = 'ts'",
            (PROJECT,),
        ).fetchone()[0]
        assert before <= ts <= after

    def test_independent_cache_key_separation(self, conn) -> None:
        store_grep_result(conn, PROJECT, "foo", "src/", "*.py", "python result")
        store_grep_result(conn, PROJECT, "foo", "src/", "*.ts", "ts result")
        assert lookup_grep_result(conn, PROJECT, "foo", "src/", "*.py") == "python result"
        assert lookup_grep_result(conn, PROJECT, "foo", "src/", "*.ts") == "ts result"


class TestInvalidateCache:
    def test_clears_all_entries_for_project(self, conn) -> None:
        store_grep_result(conn, PROJECT, "a", "", "", "r1")
        store_grep_result(conn, PROJECT, "b", "", "", "r2")
        store_grep_result(conn, PROJECT, "c", "x/", "", "r3")
        count = invalidate_project_cache(conn, PROJECT)
        assert count == 3
        assert lookup_grep_result(conn, PROJECT, "a", "", "") is None

    def test_only_affects_target_project(self, conn) -> None:
        store_grep_result(conn, PROJECT, "pat", "", "", "result")
        # Invalidate a different project
        invalidate_project_cache(conn, "other-id")
        # Original project still has its entry
        assert lookup_grep_result(conn, PROJECT, "pat", "", "") == "result"

    def test_empty_cache_returns_zero(self, conn) -> None:
        count = invalidate_project_cache(conn, PROJECT)
        assert count == 0


class TestPathAwareInvalidation:
    def test_mixed_rows_selective_invalidation(self, conn) -> None:
        invalidated = [
            ("TODO", "", ""),  # whole project
            ("def foo", "src/models.py", ""),
            ("import", "", "*.py"),
        ]
        preserved = [
            ("class Bar", "src/views.py", ""),
            ("interface Foo", "", "*.ts"),
        ]
        for key in invalidated + preserved:
            store_grep_result(conn, PROJECT, *key, "match")

        count = invalidate_project_cache(conn, PROJECT, changed_path="src/models.py")
        assert count == len(invalidated)
        for key in invalidated:
            assert lookup_grep_result(conn, PROJECT, *key) is None, key
        for key in preserved:
            assert lookup_grep_result(conn, PROJECT, *key) == "match", key

        assert invalidate_project_cache(conn, PROJECT, changed_path="src/config.py") == 0
        for key in preserved:
            assert lookup_grep_result(conn, PROJECT, *key) == "match", key

    def test_directory_path_filter_invalidated_by_file_inside(self, conn) -> None:
        # Grep scoped to a directory (path_filter = "src/") should be invalidated
        # when any file inside that directory changes
        store_grep_result(conn, PROJECT, "def foo", "src/", "", "match")
        count = invalidate_project_cache(conn, PROJECT, changed_path="src/models.py")
        assert count == 1
