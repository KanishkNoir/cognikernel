-- The old marker only proves that the most recent session applied decay.
CREATE TABLE session_decay_receipts (
    project_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    PRIMARY KEY (project_id, session_id)
) WITHOUT ROWID;

INSERT INTO session_decay_receipts (project_id, session_id)
SELECT substr(key, length('last_decay_session:') + 1), value
FROM meta
WHERE key GLOB 'last_decay_session:?*';
