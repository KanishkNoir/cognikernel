-- A report belongs to one claim. Forwarded copies share the observation ID.
CREATE TABLE claim_reports (
    event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    report_id TEXT NOT NULL,
    origin_id TEXT,
    kind TEXT NOT NULL CHECK (kind IN ('repeat', 'check', 'unknown')),
    outcome TEXT NOT NULL CHECK (outcome IN ('support', 'dispute')),
    recorded_at INTEGER NOT NULL,
    source_evidence_id INTEGER REFERENCES raw_evidence(id) ON DELETE CASCADE,
    method_id TEXT CHECK (method_id IS NULL OR
        (kind = 'check' AND length(trim(method_id)) BETWEEN 1 AND 256)),
    PRIMARY KEY (event_id, report_id),
    CHECK ((kind = 'unknown') = (origin_id IS NULL))
);
CREATE INDEX idx_report_source ON claim_reports(source_evidence_id)
    WHERE source_evidence_id IS NOT NULL;

-- Retain observations that arrive before an assertion from a sibling worker.
CREATE TABLE swarm_observations (
    scope TEXT NOT NULL,
    node TEXT NOT NULL,
    origin_id TEXT NOT NULL,
    source_evidence_id INTEGER NOT NULL REFERENCES raw_evidence(id) ON DELETE CASCADE,
    passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
    pythonpath_src INTEGER NOT NULL CHECK (pythonpath_src IN (0, 1)),
    method_id TEXT,
    PRIMARY KEY (scope, node, origin_id, source_evidence_id)
);
CREATE INDEX idx_swarm_source ON swarm_observations(source_evidence_id);

-- Earlier projections counted mentions or executions as corroboration.
DELETE FROM state_projections;
