-- Record a committed merge for each capture, even when it produced no events.
CREATE TABLE evidence_merge_receipts (
    evidence_id INTEGER PRIMARY KEY REFERENCES raw_evidence(id) ON DELETE CASCADE
);

-- Preserve the previous replay guard and include jobs with a durable
-- merge acknowledgement. Older rejected jobs without either remain unmarked.
INSERT INTO evidence_merge_receipts (evidence_id)
SELECT p.raw_evidence_id
FROM event_provenance AS p
JOIN raw_evidence AS e ON e.id = p.raw_evidence_id
UNION
SELECT j.evidence_id
FROM extraction_jobs AS j
JOIN extraction_job_acks AS a ON a.job_id = j.id
JOIN raw_evidence AS e ON e.id = j.evidence_id
WHERE j.job_category = 'extract.transcript'
  AND a.stage IN ('MERGED', 'PROJECTED', 'INJECTED', 'COMPLETED');
