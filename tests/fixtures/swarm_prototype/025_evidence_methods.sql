-- A run ID identifies an observation, not the method that produced it.
-- Historical reports retain their provenance with unknown method.
ALTER TABLE claim_reports ADD COLUMN method_id TEXT
    CHECK (method_id IS NULL OR (kind='check' AND length(trim(method_id)) BETWEEN 1 AND 256));
ALTER TABLE swarm_observations ADD COLUMN method_id TEXT;

-- The old projection awarded credit per execution.
UPDATE state_projections SET event_id_high_water = -1;
