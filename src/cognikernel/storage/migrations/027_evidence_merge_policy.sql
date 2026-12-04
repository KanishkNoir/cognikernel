-- Older receipts deliberately have no recorded effective policy.
ALTER TABLE evidence_merge_receipts ADD COLUMN policy TEXT;
