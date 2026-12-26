-- Manual reports and older stores have no captured source. Automatic reports
-- point at the worker's own evidence chain, including tool-only observations.
ALTER TABLE claim_reports ADD COLUMN source_evidence_id INTEGER
    REFERENCES raw_evidence(id) ON DELETE CASCADE;
CREATE INDEX idx_report_source ON claim_reports(source_evidence_id)
    WHERE source_evidence_id IS NOT NULL;

-- A worker can finish before the assertion it checks is extracted. Index
-- observed test outcomes independently of claim arrival order.
CREATE TABLE swarm_observations (
    scope TEXT NOT NULL,
    node TEXT NOT NULL,
    origin_id TEXT NOT NULL,
    source_evidence_id INTEGER NOT NULL REFERENCES raw_evidence(id) ON DELETE CASCADE,
    passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
    pythonpath_src INTEGER NOT NULL CHECK (pythonpath_src IN (0, 1)),
    PRIMARY KEY (scope, node, origin_id, source_evidence_id)
);
CREATE INDEX idx_swarm_source ON swarm_observations(source_evidence_id);
