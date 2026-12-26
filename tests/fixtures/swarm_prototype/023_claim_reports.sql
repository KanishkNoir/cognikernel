-- A report is about one exact claim. Neither a topic nor a session identifies
-- an observation. The host must reuse origin_id when forwarding an observation.
CREATE TABLE claim_reports (
    event_id    INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    report_id   TEXT NOT NULL,
    origin_id   TEXT,
    kind        TEXT NOT NULL CHECK (kind IN ('repeat', 'check', 'unknown')),
    outcome     TEXT NOT NULL CHECK (outcome IN ('support', 'dispute')),
    recorded_at INTEGER NOT NULL,
    PRIMARY KEY (event_id, report_id),
    CHECK ((kind = 'unknown') = (origin_id IS NULL))
);

-- Old projections ranked claims by raw mentions.
UPDATE state_projections SET event_id_high_water = -1;
