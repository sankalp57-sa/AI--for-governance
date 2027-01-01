"""End-to-end integration tests covering the CivicAI complaint journey.

Uses a deterministic sklearn-compatible stub pipeline so routing, explainability,
Pydantic schemas, FastAPI HTTP handlers, and the actual frontend JS validators
can be verified together without duplicating unit tests or adding dependencies.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from api.schemas import (
    ClassifyComplaintResponse,
    ErrorResponse,
    HealthResponse,
)
from api.service import ComplaintRoutingService

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_ROOT = ROOT / "frontend"
CLASSES = [
    "drainage",
    "needs_review",
    "roads",
    "sanitation",
    "street_lighting",
    "water_supply",
]
VOCAB = ["water", "tap", "drain", "pothole", "garbage", "help"]


class _DeterministicRow:
    """Minimal sparse-row adapter matching TfidfVectorizer.transform output."""

    def __init__(self, weights: dict[int, float]) -> None:
        self._weights = weights

    def nonzero(self):
        cols = np.array(sorted(self._weights.keys()), dtype=int)
        rows = np.zeros(len(cols), dtype=int)
        return rows, cols

    def __getitem__(self, key):
        _row, col = key
        return float(self._weights.get(int(col), 0.0))


class _DeterministicVectorizer:
    def transform(self, texts):
        text = str(texts[0] if texts else "").lower()
        weights: dict[int, float] = {}
        for idx, token in enumerate(VOCAB):
            if token in text:
                weights[idx] = 0.65
        return _DeterministicRow(weights)

    def get_feature_names_out(self):
        return np.array(VOCAB)


class _DeterministicClassifier:
    def __init__(self) -> None:
        self.classes_ = np.array(CLASSES)
        # Rows align with CLASSES, columns align with VOCAB.
        self.coef_ = np.array([
            [-0.4, -0.2, 1.3, 0.2, -0.1, 0.0],   # drainage
            [-0.3, -0.3, -0.2, -0.2, -0.2, 1.1],  # needs_review
            [-0.3, -0.3, 0.1, 1.2, -0.1, 0.0],    # roads
            [-0.2, -0.2, -0.1, -0.1, 1.3, 0.0],   # sanitation
            [-0.2, -0.2, -0.2, -0.1, -0.2, 0.0],  # street_lighting
            [1.4, 0.9, -0.2, -0.3, -0.2, 0.0],    # water_supply
        ], dtype=float)

    def predict_proba(self, texts):
        text = str(texts[0] if texts else "").lower()
        if "conflict" in text:
            # Rule matches roads ("pothole"), ML favors drainage with low score + close margin.
            probs = [0.34, 0.08, 0.30, 0.10, 0.09, 0.09]
        elif "vague" in text:
            # Vague phrasing + needs_review class predicted.
            probs = [0.12, 0.42, 0.11, 0.12, 0.11, 0.12]
        elif "drain" in text and "pothole" in text:
            # Multi-rule ambiguous complaint.
            probs = [0.46, 0.06, 0.30, 0.06, 0.06, 0.06]
        elif "tap water" in text or "no water" in text:
            # High-score agreed case above default threshold (0.55) and margin (0.10).
            probs = [0.06, 0.03, 0.03, 0.03, 0.03, 0.82]
        else:
            # No rule match, low uncalibrated score.
            probs = [0.18, 0.16, 0.17, 0.21, 0.15, 0.13]
        return np.array([probs], dtype=float)


class _DeterministicPipeline:
    def __init__(self) -> None:
        self.named_steps = {
            "tfidf": _DeterministicVectorizer(),
            "clf": _DeterministicClassifier(),
        }

    def predict_proba(self, texts):
        return self.named_steps["clf"].predict_proba(texts)


def _create_client(service: ComplaintRoutingService):
    pytest.importorskip("fastapi", reason="fastapi is not installed in this environment")
    from fastapi.testclient import TestClient
    from api.main import create_app

    return TestClient(create_app(service=service), raise_server_exceptions=False)


def _ready_service() -> ComplaintRoutingService:
    data_path = ROOT / "data" / "synthetic_grievance_dataset_v0_7.csv"
    return ComplaintRoutingService(data_path=data_path, model=_DeterministicPipeline())


def _run_node_bridge(payload: dict) -> dict:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed in this environment")

    script = r"""
import { interpretHealthResponse } from './src/utils/apiHealth.js';
import {
  classifyErrorDetails,
  normalizeClassificationResult,
} from './src/utils/complaintClassification.js';
import { ApiError } from './src/services/api.js';

const input = JSON.parse(process.argv[1]);
const output = {
  healthOk: interpretHealthResponse(input.healthOk, { isMockDataMode: true }),
  healthDegraded: interpretHealthResponse(input.healthDegraded, { isMockDataMode: false }),
  agreed: normalizeClassificationResult(input.agreed, { requestedMock: false }),
  conflict: normalizeClassificationResult(input.conflict, { requestedMock: false }),
  vague: normalizeClassificationResult(input.vague, { requestedMock: false }),
  err422: classifyErrorDetails(
    new ApiError(input.err422.message, {
      status: 422,
      errorCode: input.err422.error_code,
      details: input.err422.details,
    })
  ),
  err503: classifyErrorDetails(
    new ApiError(input.err503.message, {
      status: 503,
      errorCode: input.err503.error_code,
    })
  ),
};
console.log(JSON.stringify(output));
"""
    completed = subprocess.run(
        [node, "--input-type=module", "-e", script, json.dumps(payload)],
        cwd=str(FRONTEND_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, f"Node bridge failed:\nSTDOUT:{completed.stdout}\nSTDERR:{completed.stderr}"
    return json.loads(completed.stdout)


def test_e2e_deterministic_classification_journey_and_cross_stack_contract(tmp_path):
    svc = _ready_service()
    svc_degraded = ComplaintRoutingService(data_path=tmp_path / "missing_dataset.csv")

    with _create_client(svc) as client:
        # 1. Health check before submitting complaints.
        health_resp = client.get("/health", headers={"Origin": "http://localhost:5173"})
        assert health_resp.status_code == 200
        assert health_resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
        health_ok = HealthResponse.model_validate(health_resp.json()).model_dump()
        assert health_ok["status"] == "ok"
        assert health_ok["components"] == {
            "api": "ok",
            "routing_model": "ready",
            "dataset": "available",
        }

        # 2. High-score agreed case: no extra review trigger fired.
        agreed_resp = client.post(
            "/complaints/classify",
            headers={"Origin": "http://localhost:5173"},
            json={
                "complaint_text": "No water in the tap water line since morning.",
                "threshold": 0.55,
                "margin_threshold": 0.10,
                "source_channel": "Portal",
            },
        )
        assert agreed_resp.status_code == 200
        assert agreed_resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
        agreed = ClassifyComplaintResponse.model_validate(agreed_resp.json()).model_dump()
        assert agreed["suggested_label"] == "water_supply"
        assert agreed["score"] == pytest.approx(0.82)
        assert agreed["score_is_calibrated"] is False
        assert agreed["review_required"] is False
        assert agreed["reason_codes"] == ["no_extra_review_triggered_by_demo_policy"]
        assert len(agreed["alternatives"]) == 3
        assert agreed["explanation"]["routing_method"] == "hybrid_agreed"
        assert agreed["explanation"]["rule_ml_agreement"]["agree"] is True
        assert agreed["explanation"]["ml_evidence"]["top_feature_contributions"]

        # 3. Rule/ML conflict + below threshold + close margin case.
        conflict_resp = client.post(
            "/complaints/classify",
            json={
                "complaint_text": "Conflict test: large pothole near drain edge.",
                "threshold": 0.55,
                "margin_threshold": 0.10,
                "source_channel": "Phone",
            },
        )
        assert conflict_resp.status_code == 200
        conflict = ClassifyComplaintResponse.model_validate(conflict_resp.json()).model_dump()
        assert conflict["suggested_label"] == "drainage"
        assert conflict["review_required"] is True
        assert "below_review_threshold" in conflict["reason_codes"]
        assert "top_two_model_scores_close" in conflict["reason_codes"]
        assert "multiple_rule_categories_matched" in conflict["reason_codes"]
        assert conflict["explanation"]["routing_method"] == "ml_with_rule_conflict"
        assert conflict["explanation"]["rule_ml_agreement"]["agree"] is False

        # 4. Vague complaint triggering needs_review.
        vague_resp = client.post(
            "/complaints/classify",
            json={"complaint_text": "Vague report: please help, something is wrong."},
        )
        assert vague_resp.status_code == 200
        vague = ClassifyComplaintResponse.model_validate(vague_resp.json()).model_dump()
        assert vague["suggested_label"] == "needs_review"
        assert vague["review_required"] is True
        assert "vague_complaint_text" in vague["reason_codes"]
        assert "model_predicted_needs_review" in vague["reason_codes"]
        assert "please help" in vague["explanation"]["rule_evidence"]["vague_phrases_matched"]

        # 5. Malformed raw JSON returns safe 422 ErrorResponse without echoing text.
        err422_resp = client.post(
            "/complaints/classify",
            content=b'{"complaint_text": "PII_CANARY_422", "threshold": "not-a-number"}',
            headers={"Content-Type": "application/json"},
        )
        assert err422_resp.status_code == 422
        assert "PII_CANARY_422" not in err422_resp.text
        err422 = ErrorResponse.model_validate(err422_resp.json()).model_dump()
        assert err422["error_code"] == "validation_error"

    # 6. Degraded backend /health + 503 /complaints/classify.
    with _create_client(svc_degraded) as degraded_client:
        health_down_resp = degraded_client.get("/health")
        assert health_down_resp.status_code == 200
        health_degraded = HealthResponse.model_validate(health_down_resp.json()).model_dump()
        assert health_degraded["status"] == "degraded"
        assert health_degraded["components"]["routing_model"] == "unavailable"
        assert health_degraded["components"]["dataset"] == "missing"

        err503_resp = degraded_client.post(
            "/complaints/classify",
            json={"complaint_text": "There is no water supply today"},
        )
        assert err503_resp.status_code == 503
        err503 = ErrorResponse.model_validate(err503_resp.json()).model_dump()
        assert err503["error_code"] == "model_unavailable"

    # 7. Feed REAL FastAPI JSON payloads directly through actual frontend JS validators.
    bridge = _run_node_bridge({
        "healthOk": health_ok,
        "healthDegraded": health_degraded,
        "agreed": agreed,
        "conflict": conflict,
        "vague": vague,
        "err422": err422,
        "err503": err503,
    })

    assert bridge["healthOk"]["status"] == "connected"
    assert bridge["healthOk"]["isMockDataMode"] is True
    assert bridge["healthDegraded"]["status"] == "disconnected"
    assert bridge["healthDegraded"]["failureKind"] == "degraded"

    assert bridge["agreed"]["predictedDepartmentDisplay"] == "Water Supply"
    assert bridge["agreed"]["scorePercent"] == "82.0%"
    assert bridge["agreed"]["scoreIsCalibrated"] is False
    assert bridge["agreed"]["reviewRequired"] is False
    assert bridge["agreed"]["persisted"] is False
    assert bridge["agreed"]["lowScoreSignals"]["isLowScore"] is False
    assert len(bridge["agreed"]["topAlternatives"]) == 3

    assert bridge["conflict"]["routingMethodRaw"] == "ml_with_rule_conflict"
    assert bridge["conflict"]["lowScoreSignals"]["isLowScore"] is True
    assert bridge["conflict"]["lowScoreSignals"]["isBelowThreshold"] is True
    assert bridge["conflict"]["lowScoreSignals"]["isCloseMargin"] is True

    assert bridge["vague"]["suggestedLabel"] == "needs_review"
    assert bridge["vague"]["reviewRequired"] is True

    assert bridge["err422"]["kind"] == "validation"
    assert bridge["err422"]["canRetry"] is False
    assert bridge["err503"]["kind"] == "unavailable"
    assert bridge["err503"]["canRetry"] is True


@pytest.mark.parametrize(
    "raw_body,content_type",
    [
        (b"{malformed-json", "application/json"),
        (b'["array-not-object"]', "application/json"),
        (b'{"complaint_text": "PII_CANARY_EXTRA", "extra": true}', "application/json"),
        (b"plain text body", "text/plain"),
    ],
)
def test_e2e_malformed_requests_return_safe_422(raw_body, content_type):
    svc = _ready_service()
    with _create_client(svc) as client:
        resp = client.post(
            "/complaints/classify",
            content=raw_body,
            headers={"Content-Type": content_type},
        )
    assert resp.status_code == 422
    assert "PII_CANARY_EXTRA" not in resp.text
    err = ErrorResponse.model_validate(resp.json())
    assert err.error_code == "validation_error"


def test_e2e_unexpected_500_cors_gap_documented_safely():
    """Verify 500 error body stays sanitized without exposing stack details or PII."""
    class ExplodingService(ComplaintRoutingService):
        def classify(self, request):
            raise RuntimeError("INTERNAL_SECRET_TRACE")

    svc = ExplodingService(
        data_path=ROOT / "data" / "synthetic_grievance_dataset_v0_7.csv",
        model=_DeterministicPipeline(),
    )
    with _create_client(svc) as client:
        resp = client.post(
            "/complaints/classify",
            headers={"Origin": "http://localhost:5173"},
            json={"complaint_text": "PII_CANARY_500"},
        )
    assert resp.status_code == 500
    assert "INTERNAL_SECRET_TRACE" not in resp.text
    assert "PII_CANARY_500" not in resp.text
    err = ErrorResponse.model_validate(resp.json())
    assert err.error_code == "internal_error"
