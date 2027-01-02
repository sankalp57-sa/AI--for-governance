"""Comprehensive AI/ML robustness, department coverage, and regression tests.

Covers gaps not addressed by `test_routing.py`, `test_explainability.py`, or `test_api.py`:
- All 5 supported departments + `needs_review` rule/ML coverage.
- Probability invariants (finite, [0, 1], sum ≈ 1, descending top-3 alternatives).
- Malformed model outputs and corrupt/empty dataset initialization failures.
- Word-boundary regressions across multiple rule categories.
- Real trained pipeline classification through FastAPI `POST /complaints/classify`.

Does not modify or override ML model behavior.
"""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import pandas as pd
import pytest

from api.schemas import ClassifyComplaintResponse, HealthResponse
from api.service import ComplaintRoutingService, ModelNotReadyError
from routing.engine import (
    RULES,
    prepare_training_dataframe,
    route_complaint,
    rule_candidates,
    train_routing_model,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_grievance_dataset_v0_7.csv"


@lru_cache(maxsize=1)
def _real_trained_model():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    model, _ = train_routing_model(df, random_state=42)
    return model


@pytest.mark.parametrize(
    "department,complaint_text",
    [
        ("sanitation", "Garbage and trash bins are overflowing on our lane."),
        ("water_supply", "There is a severe water shortage and no water in taps."),
        ("roads", "A deep pothole damaged the footpath and road."),
        ("street_lighting", "The streetlight outside our house is not working."),
        ("drainage", "Sewage from the blocked drain is overflowing."),
    ],
)
def test_all_five_supported_departments_match_rules_and_produce_valid_probabilities(
    department: str, complaint_text: str
):
    hits = rule_candidates(complaint_text)
    assert department in hits

    result = route_complaint(_real_trained_model(), complaint_text)
    assert result["suggested_label"] in set(RULES.keys()) | {"needs_review"}
    assert math.isfinite(result["score"])
    assert 0.0 <= result["score"] <= 1.0
    assert result["second_label"] is not None
    assert 0.0 <= result["second_score"] <= result["score"]

    alts = result["alternatives"]
    assert 1 <= len(alts) <= 3
    scores = [a["score"] for a in alts]
    assert all(math.isfinite(s) and 0.0 <= s <= 1.0 for s in scores)
    assert scores == sorted(scores, reverse=True)
    assert alts[0]["label"] == result["suggested_label"]
    assert alts[0]["score"] == pytest.approx(result["score"])


def test_real_model_probabilities_sum_to_one_and_cover_all_six_classes():
    model = _real_trained_model()
    expected_classes = set(RULES.keys()) | {"needs_review"}
    actual_classes = set(str(c) for c in model.named_steps["clf"].classes_)
    assert actual_classes == expected_classes

    probs = model.predict_proba(["Garbage has not been collected from our street."])[0]
    assert len(probs) == len(expected_classes)
    assert all(math.isfinite(float(p)) and 0.0 <= float(p) <= 1.0 for p in probs)
    assert sum(float(p) for p in probs) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(
    "department,complaint_text",
    [
        ("sanitation", "Garbage has not been collected."),
        ("water_supply", "The tap water supply has stopped."),
        ("roads", "There is a pothole on the main road."),
        ("street_lighting", "The street lamp is broken tonight."),
        ("drainage", "Blocked sewer and drain water overflow."),
        ("needs_review", "Something is wrong, please help."),
    ],
)
def test_real_model_end_to_end_via_fastapi_for_all_classes(department: str, complaint_text: str):
    pytest.importorskip("fastapi", reason="fastapi is not installed in this environment")
    from fastapi.testclient import TestClient
    from api.main import create_app

    service = ComplaintRoutingService(data_path=DATA_PATH, model=_real_trained_model())
    with TestClient(create_app(service=service), raise_server_exceptions=False) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health = HealthResponse.model_validate(health_resp.json())
        assert health.status == "ok"
        assert health.model_loaded is True

        resp = client.post(
            "/complaints/classify",
            json={"complaint_text": complaint_text, "source_channel": "Portal"},
        )
        assert resp.status_code == 200
        parsed = ClassifyComplaintResponse.model_validate(resp.json())
        assert parsed.score_is_calibrated is False
        assert parsed.data_classification == "synthetic_demo"
        assert 0.0 <= parsed.score <= 1.0
        assert parsed.explanation.ml_evidence.available is True
        assert parsed.explanation.human_review.required == parsed.review_required
        assert 1 <= len(parsed.alternatives) <= 3
        if department != "needs_review":
            assert department in parsed.rule_candidates
        else:
            assert parsed.review_required is True
            assert "vague_complaint_text" in parsed.reason_codes


@pytest.mark.parametrize(
    "negative_text,excluded_dept",
    [
        ("We felt completely drained after waiting.", "drainage"),
        ("That movie was trashy and loud.", "sanitation"),
        ("The broadcast reached a broad audience.", "roads"),
    ],
)
def test_rule_word_boundaries_prevent_substring_false_positives(
    negative_text: str, excluded_dept: str
):
    assert excluded_dept not in rule_candidates(negative_text)


def test_known_devanagari_rule_gap_is_flagged_for_human_review():
    # Regression guard documenting current limitation: configured rules are Latin-script only,
    # so Devanagari street-lighting text triggers `no_rule_evidence` and requires human review.
    result = route_complaint(_real_trained_model(), "सड़क की लाइट बंद है।")
    assert result["rule_candidates"] == {}
    assert result["review_required"] is True
    assert "no_rule_evidence" in result["reason_codes"]


def test_malformed_model_outputs_fail_safely_in_api_layer():
    class RaisingModel:
        def predict_proba(self, _texts):
            raise RuntimeError("corrupt model weights")

    class EmptyProbaModel:
        named_steps = {"clf": type("Clf", (), {"classes_": ["roads", "sanitation"]})()}

        def predict_proba(self, _texts):
            return [[]]

    class MissingPredictProbaModel:
        named_steps = {"clf": type("Clf", (), {"classes_": ["roads"]})()}

    pytest.importorskip("fastapi", reason="fastapi is not installed in this environment")
    from fastapi.testclient import TestClient
    from api.main import create_app

    for broken_model in (RaisingModel(), EmptyProbaModel(), MissingPredictProbaModel()):
        service = ComplaintRoutingService(data_path=DATA_PATH, model=broken_model)
        with TestClient(create_app(service=service), raise_server_exceptions=False) as client:
            resp = client.post(
                "/complaints/classify",
                json={"complaint_text": "SENSITIVE_CANARY_BROKEN_MODEL"},
            )
        assert resp.status_code == 500
        assert resp.json()["error_code"] == "internal_error"
        assert "corrupt model weights" not in resp.text
        assert "SENSITIVE_CANARY_BROKEN_MODEL" not in resp.text


def test_corrupt_or_insufficient_datasets_mark_service_degraded(tmp_path):
    # Missing required columns.
    bad_csv = tmp_path / "bad_columns.csv"
    bad_csv.write_text("foo,bar\n1,2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required columns"):
        prepare_training_dataframe(pd.read_csv(bad_csv))

    svc_bad = ComplaintRoutingService(data_path=bad_csv)
    svc_bad.load()
    assert svc_bad.is_ready is False
    health_bad = svc_bad.health()
    assert health_bad.status == "degraded"
    assert health_bad.components.routing_model == "unavailable"
    assert health_bad.components.dataset == "available"

    # Too few examples per label for stratified split.
    tiny_csv = tmp_path / "tiny.csv"
    tiny_csv.write_text("complaint_text,label\nno water,water_supply\n", encoding="utf-8")
    svc_tiny = ComplaintRoutingService(data_path=tiny_csv)
    svc_tiny.load()
    assert svc_tiny.is_ready is False
    with pytest.raises(ModelNotReadyError):
        from api.schemas import ClassifyComplaintRequest

        svc_tiny.classify(ClassifyComplaintRequest(complaint_text="No water supply"))


def test_single_class_model_still_returns_valid_route_and_zero_second_score():
    class SingleClassClf:
        classes_ = ["sanitation"]

    class SingleClassModel:
        named_steps = {"clf": SingleClassClf()}

        def predict_proba(self, _texts):
            return [[1.0]]

    result = route_complaint(SingleClassModel(), "Garbage overflowing", threshold=0.55, margin_threshold=0.10)
    assert result["suggested_label"] == "sanitation"
    assert result["score"] == pytest.approx(1.0)
    assert result["second_label"] is None
    assert result["second_score"] == 0.0
    assert result["alternatives"] == [{"label": "sanitation", "score": 1.0}]
    assert result["review_required"] is False
