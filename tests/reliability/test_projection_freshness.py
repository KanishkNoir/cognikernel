"""Projection reads stay coherent across invisible events and concurrent writes."""
from threading import Event as ThreadEvent, Thread

from cognikernel.delta.merge import execute_merge
from cognikernel.model import Event
from cognikernel.storage.connection import get_connection
from cognikernel.storage.events import insert_event, mark_archived
from cognikernel.storage import projections


def test_hidden_newest_event_counts_in_projection_watermark(project, monkeypatch):
    text = "Never retry requests that return a bad signature."
    older = Event(
        project.pid, "first", "APPROACH_ABANDONED_DO_NOT_RETRY",
        {"description": text}, "older",
    )
    newer = Event(project.pid, "later", "CONSTRAINT_HARD", {"description": text}, "newer")

    with get_connection(project.db) as conn:
        execute_merge(conn, "first", [older])
        assert execute_merge(conn, "later", [newer])["superseded"] == 1
        result = projections.load_or_rebuild(conn, project.pid)
        assert result.event_id_high_water == newer.id
        assert [item["id"] for item in result.graveyard] == [older.id]
        assert result.hard_constraints == []

        def unexpected_rebuild(*_):
            raise AssertionError("The saved projection must remain fresh")

        monkeypatch.setattr(projections, "rebuild_projection", unexpected_rebuild)
        assert projections.load_or_rebuild(conn, project.pid) == result


def test_concurrent_same_id_write_cannot_leave_a_stale_projection_marked_fresh(project, monkeypatch):
    build = projections.build_projection
    start_write = ThreadEvent()
    writer_ready = ThreadEvent()
    writer_done = ThreadEvent()
    errors = []
    with get_connection(project.db) as conn:
        event_id = insert_event(conn, Event(
            project.pid, "s", "DECISION", {"description": "Use Postgres for storage"}, "claim",
        ))

    def write():
        try:
            with get_connection(project.db) as conn:
                writer_ready.set()
                if not start_write.wait(10):
                    raise TimeoutError("projection never read the snapshot")
                mark_archived(conn, event_id)
        except Exception as exc:
            errors.append(exc)
        finally:
            writer_done.set()

    def build_while_writer_waits(*args, **kwargs):
        start_write.set()
        assert not writer_done.wait(0.2)
        return build(*args, **kwargs)

    writer = Thread(target=write)
    writer.start()
    try:
        assert writer_ready.wait(10)
        with monkeypatch.context() as patch, get_connection(project.db) as conn:
            patch.setattr(projections, "build_projection", build_while_writer_waits)
            assert len(projections.load_or_rebuild(conn, project.pid).ranked_decisions) == 1
    finally:
        start_write.set()
        writer.join(timeout=15)

    assert not writer.is_alive()
    assert not errors
    with get_connection(project.db) as conn:
        assert projections.needs_rebuild(conn, project.pid)
        fresh = projections.load_or_rebuild(conn, project.pid)
        assert fresh.ranked_decisions == []
        assert fresh.event_id_high_water == event_id
        assert not projections.needs_rebuild(conn, project.pid)
