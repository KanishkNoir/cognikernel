"""Capture the policy that committed a merge, including model fallback."""
import json
from dataclasses import replace

from cognikernel.delta import supersede_xenc
from cognikernel.extraction import pipeline
from cognikernel.integration.session import process_jobs, session_capture, session_end
from cognikernel.integration.why import explain_claims, render_claims
from cognikernel.storage import jobs
from cognikernel.storage.connection import get_connection
from cognikernel.storage.provenance import claim_provenance


def test_worker_retry_keeps_original_fallback_policy(project, monkeypatch):
    class MissingHead:
        def is_available(self):
            return False

    monkeypatch.setenv("COGNIKERNEL_EXTRACTOR", "v2-broad")
    monkeypatch.setattr(pipeline, "_head_module", MissingHead)
    capture = session_capture(
        project.path, "s", "We decided to use SQLite for the invoice archive.",
        config=project.cfg, evidence_source_type="transcript",
    )
    ack = jobs.ack_stage

    def interrupt_after_merge(conn, job_id, stage, **kwargs):
        if stage == "MERGED":
            raise RuntimeError("fixture interruption after commit")
        ack(conn, job_id, stage, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(jobs, "ack_stage", interrupt_after_merge)
        assert process_jobs(project.path, config=project.cfg, max_jobs=1)["failed"] == 1
    monkeypatch.setenv("COGNIKERNEL_EXTRACTOR", "legacy")
    assert process_jobs(project.path, config=project.cfg)["processed"] == 1
    assert project.cfg.logs_dir.joinpath(f"worker-{project.pid}.log").is_file()

    with get_connection(project.db) as conn:
        assert jobs.get_job(conn, capture["job_id"]).state == "completed"
        event_id, = conn.execute("SELECT id FROM events").fetchone()
        evidence, = claim_provenance(conn, event_id)
        assert evidence["extractor_version"] == "legacy"
        assert evidence["policy"]["input_format"] == "transcript"
        assert evidence["policy"]["extractor"] == {
            "configured_mode": "legacy",
            "requested_mode": "v2-broad",
            "effective_mode": "legacy",
            "fallback": "head_unavailable",
        }
        assert "SQLite" not in json.dumps(evidence["policy"])
        claims = explain_claims(conn, project.pid, "invoice archive")
        assert "v2-broad requested, head unavailable" in render_claims(claims)


def test_successful_heads_and_deployed_cross_encoder_policy_are_recorded(project, monkeypatch):
    class Head:
        def is_available(self):
            return True

        def classify_scored_batch(self, texts):
            return [("DECISION", 0.98) for _ in texts]

        def loaded_fingerprints(self):
            return {"body.onnx": "a" * 64}

    monkeypatch.setenv("COGNIKERNEL_EXTRACTOR", "legacy")
    session_end(
        project.path, "s1", "We decided to use SQLite for the invoice archive.", config=project.cfg,
    )
    monkeypatch.setenv("COGNIKERNEL_EXTRACTOR", "v2-broad")
    monkeypatch.setattr(pipeline, "_head_module", Head)
    monkeypatch.setattr(supersede_xenc, "is_available", lambda: True)
    monkeypatch.setattr(supersede_xenc, "deployed_min", lambda: 0.985)
    monkeypatch.setattr(supersede_xenc, "loaded_fingerprints", lambda: {"body.onnx": "b" * 64})
    monkeypatch.setattr(supersede_xenc, "prob_supersedes_batch", lambda pairs, **_: [0.995 for _ in pairs])
    cfg = replace(project.cfg, cross_encoder_supersession=True)
    raw = json.dumps({
        "type": "response_item",
        "payload": {
            "type": "message", "role": "user",
            "content": "We decided to use Postgres for the invoice archive.",
        },
    })
    result = session_end(project.path, "s2", raw, config=cfg, evidence_source_type="codex_rollout")
    assert result["inserted"] == 1
    with get_connection(project.db) as conn:
        event_id, = conn.execute("SELECT id FROM events WHERE session_id='s2'").fetchone()
        row, = claim_provenance(conn, event_id)
        assert row["extractor_version"] == "v2-broad"
        assert row["policy"]["input_format"] == "codex_rollout"
        assert row["policy"]["extractor"]["artifacts"] == {"body.onnx": "a" * 64}
        assert row["policy"]["merge"]["cross_encoder"] == {
            "requested": True,
            "available": True,
            "scored_pairs": 1,
            "unscored_pairs": 0,
            "artifacts": {"body.onnx": "b" * 64},
            "min_probability": 0.985,
            "min_jaccard": 0.3,
        }
