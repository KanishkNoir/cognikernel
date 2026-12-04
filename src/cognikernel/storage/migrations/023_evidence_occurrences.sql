-- Replace project-wide byte deduplication with occurrence-level deduplication.
-- Preserve evidence IDs and columns so jobs, cursors and provenance still
-- point at the same records. Historical associations are copied as recorded.
CREATE TABLE raw_evidence_new (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id            TEXT    NOT NULL,
    session_id            TEXT    NOT NULL,
    source_type           TEXT    NOT NULL CHECK (source_type IN (
                              'transcript',
                              'jsonl_transcript',
                              'codex_rollout',
                              'git_diff',
                              'tool_payload',
                              'manual'
                          )),
    source_path           TEXT    NOT NULL DEFAULT '',
    captured_at           INTEGER NOT NULL,
    content_sha256        TEXT    NOT NULL,
    content_encoding      TEXT    NOT NULL CHECK (content_encoding IN ('zlib')),
    content_blob          BLOB    NOT NULL,
    original_size_bytes   INTEGER NOT NULL,
    stored_size_bytes     INTEGER NOT NULL,
    metadata              TEXT    NOT NULL DEFAULT '{}',
    llm_extractor_version TEXT    NOT NULL DEFAULT '',
    prev_evidence_id      INTEGER
);

INSERT INTO raw_evidence_new (
    id, project_id, session_id, source_type, source_path, captured_at,
    content_sha256, content_encoding, content_blob, original_size_bytes,
    stored_size_bytes, metadata, llm_extractor_version, prev_evidence_id
)
SELECT
    id, project_id, session_id, source_type, source_path, captured_at,
    content_sha256, content_encoding, content_blob, original_size_bytes,
    stored_size_bytes, metadata, llm_extractor_version, prev_evidence_id
FROM raw_evidence;

-- Keep the original sequence, including IDs assigned to rows since deleted.
DELETE FROM sqlite_sequence WHERE name = 'raw_evidence_new';
UPDATE sqlite_sequence SET name = 'raw_evidence_new' WHERE name = 'raw_evidence';
DROP TABLE raw_evidence;
ALTER TABLE raw_evidence_new RENAME TO raw_evidence;

CREATE UNIQUE INDEX idx_raw_evidence_occurrence
    ON raw_evidence (project_id, session_id, source_type, content_sha256,
                     (prev_evidence_id IS NULL), COALESCE(prev_evidence_id, 0));
CREATE INDEX idx_raw_evidence_project_session
    ON raw_evidence (project_id, session_id, captured_at DESC);
CREATE INDEX idx_raw_evidence_llm_version
    ON raw_evidence (project_id, llm_extractor_version);
CREATE INDEX idx_raw_evidence_chain
    ON raw_evidence (prev_evidence_id)
    WHERE prev_evidence_id IS NOT NULL;
