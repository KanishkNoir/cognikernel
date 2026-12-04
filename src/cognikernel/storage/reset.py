"""Logical reset of a database owned by one project."""
from __future__ import annotations

import sqlite3

from cognikernel.storage.fts import clear_fts_index


def reset_project_store(conn: sqlite3.Connection) -> None:
    """Clear project data atomically, retaining schema and project identity."""
    with conn:
        conn.execute("DELETE FROM extraction_job_acks")
        conn.execute("DELETE FROM extraction_jobs")
        conn.execute("DELETE FROM enrichment_jobs")
        conn.execute("DELETE FROM event_provenance")
        conn.execute("DELETE FROM event_embeddings")
        conn.execute("DELETE FROM events")
        clear_fts_index(conn)
        conn.execute("DELETE FROM state_projections")
        conn.execute("DELETE FROM extraction_failures")
        conn.execute("DELETE FROM evidence_merge_receipts")
        conn.execute("DELETE FROM session_decay_receipts")
        conn.execute("DELETE FROM raw_evidence")
        conn.execute("DELETE FROM ingest_cursors")

        conn.execute("DELETE FROM symbol_nodes")
        conn.execute("DELETE FROM symbol_edges")
        conn.execute("DELETE FROM symbol_files")

        conn.execute("DELETE FROM grep_cache")
        conn.execute("DELETE FROM read_session_cache")
        conn.execute("DELETE FROM write_session_cache")
        conn.execute("DELETE FROM denied_reads")
        conn.execute("DELETE FROM render_ledger")
        conn.execute("DELETE FROM quality_telemetry")
        conn.execute("DELETE FROM api_telemetry")
        conn.execute(
            "DELETE FROM meta WHERE key NOT IN "
            "('schema_version', 'projection_version', 'project_path', 'project_registration', 'fts_enabled')"
        )
