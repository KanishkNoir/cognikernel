import os
import shutil
from pathlib import Path

import pytest

# `cognikernel init` now bundles a one-time embedding-model download (~130MB). Each
# init test uses a fresh COGNIKERNEL_DIR, so without this guard the suite would
# re-download per test. Disable the auto-warm for the whole test session;
# embedding behavior is covered explicitly by the embedding tests.
os.environ.setdefault("COGNIKERNEL_DISABLE_AUTO_WARM", "1")

from cognikernel.storage.connection import get_connection
from cognikernel.storage.migrations import run_migrations


@pytest.fixture(scope="session")
def embedding_model() -> None:
    """Only probe the optional model when a real-model test actually runs."""
    from cognikernel.embedding.model import is_available

    if not is_available():
        pytest.skip("embedding model not installed")


@pytest.fixture(autouse=True)
def _isolate_cognikernel_home(tmp_path: Path, monkeypatch) -> None:
    """Tests must never touch the user's real ~/.cognikernel.

    Without this, any test that exercises session_capture/process_jobs against
    a tmp_path project writes state into the user-global store keyed by the
    project-path hash — which both pollutes the user's data and makes runs
    order/`--basetemp`-dependent (observed: dead-letter state from a previous
    run failing a later one). Tests that need a specific home still win: a
    test-level monkeypatch.setenv or an explicit subprocess env overrides this.
    """
    monkeypatch.setenv("COGNIKERNEL_DIR", str(tmp_path / "_cognikernel_home"))


@pytest.fixture(scope="session")
def _empty_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Migrate once per pytest worker. Closing the last connection checkpoints WAL."""
    db_path = tmp_path_factory.mktemp("empty-store") / "template.db"
    with get_connection(db_path) as conn:
        run_migrations(conn)
    return db_path


@pytest.fixture
def tmp_db(tmp_path: Path, _empty_store: Path) -> Path:
    """Give every test a private database, including its own journal and locks."""
    return shutil.copyfile(_empty_store, tmp_path / "test.db")


@pytest.fixture
def conn(tmp_db: Path):
    """Yield an open, migrated connection for use within a single test."""
    with get_connection(tmp_db) as c:
        yield c
