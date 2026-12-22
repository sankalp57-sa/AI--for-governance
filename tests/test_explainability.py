import json
from pathlib import Path
import pandas as pd
import pytest

from routing.engine import build_routing_pipeline, route_complaint, train_routing_model
from routing.explainability import (
    SCHEMA_VERSION,
    explain_complaint_routing,
    extract_tfidf_logreg_contributions,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synthetic_grievance_dataset_v0_7.csv"


def _fitted_synthetic_model():
    df = pd.read_csv(DATA, encoding="utf-8-sig")
    return train_routing_model(df, random_state=42)[0]


def test_rule_based_explanations_when_model_missing():
    single = explain_complaint_routing("There is no water supply today", model=None)
    assert single["schema_version"] == SCHEMA_VERSION
    assert single["routing_method"] == "rule_only"
    assert single["predicted_department"] == "water_supply"
    assert single["rule_evidence"]["matched"] is True
    assert single["rule_evidence"]["matched_rules"][0]["rule_name"] == "water_supply"
    assert "no water" in single["rule_evidence"]["matched_rules"][0]["matched_phrases"]
    assert single["ml_evidence"]["available"] is False
    assert single["ml_evidence"]["top_feature_contributions"] == []
    assert single["rule_ml_agreement"]["status"] == "ml_unavailable"
    assert single["rule_ml_agreement"]["agree"] is None
    assert single["human_review"]["required"] is True
    assert "ml_model_unavailable" in single["human_review"]["reason_codes"]
    json.dumps(single)

    ambiguous = explain_complaint_routing("The drain is blocked and the road is flooded", model=None)
    assert ambiguous["routing_method"] == "rule_only_ambiguous"
    assert ambiguous["predicted_department"] is None
    assert "multiple_rule_categories_matched" in ambiguous["human_review"]["reason_codes"]

    no_match = explain_complaint_routing("Area has an unspecified issue", model=None)
    assert no_match["routing_method"] == "rule_only_no_match"
    assert no_match["predicted_department"] is None
    assert "no_rule_evidence" in no_match["human_review"]["reason_codes"]


def test_empty_input_with_and_without_model():
    for mdl in (None, _fitted_synthetic_model()):
        res = explain_complaint_routing("   \n\t ", model=mdl)
        assert res["routing_method"] == "empty_input_abstained"
        assert res["predicted_department"] is None
        assert res["ml_evidence"]["available"] is False
        assert res["rule_ml_agreement"]["status"] == "not_applicable"
        assert res["human_review"]["required"] is True
        assert res["human_review"]["reason_codes"] == ["empty_input"]
        assert res["human_review"]["reasons"][0]["code"] == "empty_input"
        json.dumps(res)


def test_ml_tfidf_logreg_feature_contributions_for_binary_and_multiclass():
    # Binary LogisticRegression uses a single coef_ row for classes_[1] vs classes_[0].
    binary_pipe = build_routing_pipeline(random_state=42)
    texts = [
        "garbage trash waste overflowing",
        "dustbin garbage collection delayed",
        "pothole broken road surface",
        "damaged road and pavement",
    ]
    labels = ["sanitation", "sanitation", "roads", "roads"]
    binary_pipe.fit(texts, labels)

    exp_roads = explain_complaint_routing("pothole on broken road", model=binary_pipe, threshold=0.20, margin_threshold=0.0)
    assert exp_roads["ml_evidence"]["available"] is True
    assert exp_roads["ml_evidence"]["predicted_department"] == "roads"
    assert exp_roads["ml_evidence"]["score_is_calibrated"] is False
    contribs_roads = exp_roads["ml_evidence"]["top_feature_contributions"]
    assert len(contribs_roads) > 0
    assert any(c["contribution"] > 0 for c in contribs_roads)
    for c in contribs_roads:
        assert c["contribution"] == pytest.approx(c["tfidf_weight"] * c["model_coefficient"])

    exp_san = explain_complaint_routing("garbage overflowing", model=binary_pipe, threshold=0.20, margin_threshold=0.0)
    assert exp_san["ml_evidence"]["predicted_department"] == "sanitation"
    contribs_san = exp_san["ml_evidence"]["top_feature_contributions"]
    assert any(c["feature"] == "garbage" and c["contribution"] > 0 for c in contribs_san)

    # Multiclass pipeline from synthetic dataset.
    multi_model = _fitted_synthetic_model()
    exp_multi = explain_complaint_routing("Garbage has not been collected from our street.", model=multi_model)
    assert exp_multi["ml_evidence"]["available"] is True
    assert len(exp_multi["ml_evidence"]["top_feature_contributions"]) > 0
    assert exp_multi["evidence_nature"] == "model_and_rule_evidence_not_causal"
    json.dumps(exp_multi)


def test_opaque_stub_model_does_not_invent_feature_contributions():
    class StubClassifier:
        classes_ = ["sanitation", "water_supply"]

    class StubModel:
        named_steps = {"clf": StubClassifier()}

        def predict_proba(self, texts):
            return [[0.85, 0.15] for _ in texts]

    contribs, note = extract_tfidf_logreg_contributions(StubModel(), "water supply issue", "sanitation")
    assert contribs == []
    assert "unavailable" in note.lower()


def test_rule_ml_agreement_disagreement_and_review_explanations():
    class StubClassifier:
        classes_ = ["sanitation", "water_supply", "needs_review"]

    class AgreeStub:
        named_steps = {"clf": StubClassifier()}

        def predict_proba(self, texts):
            return [[0.10, 0.85, 0.05] for _ in texts]

    class DisagreeStub:
        named_steps = {"clf": StubClassifier()}

        def predict_proba(self, texts):
            return [[0.52, 0.45, 0.03] for _ in texts]

    class NeedsReviewStub:
        named_steps = {"clf": StubClassifier()}

        def predict_proba(self, texts):
            return [[0.10, 0.15, 0.75] for _ in texts]

    agreed = explain_complaint_routing("No water supply in street", model=AgreeStub(), threshold=0.55, margin_threshold=0.10)
    assert agreed["routing_method"] == "hybrid_agreed"
    assert agreed["rule_ml_agreement"]["status"] == "agree"
    assert agreed["rule_ml_agreement"]["agree"] is True
    assert agreed["human_review"]["required"] is False
    assert agreed["human_review"]["reason_codes"] == ["no_extra_review_triggered_by_demo_policy"]

    disagreed = explain_complaint_routing("No water supply in street", model=DisagreeStub(), threshold=0.55, margin_threshold=0.10)
    assert disagreed["routing_method"] == "ml_with_rule_conflict"
    assert disagreed["rule_ml_agreement"]["status"] == "disagree"
    assert disagreed["rule_ml_agreement"]["agree"] is False
    assert disagreed["human_review"]["required"] is True
    codes = set(disagreed["human_review"]["reason_codes"])
    assert {"below_review_threshold", "top_two_model_scores_close", "rules_and_model_disagree"}.issubset(codes)
    reason_map = {r["code"]: r["detail"] for r in disagreed["human_review"]["reasons"]}
    assert "0.520" in reason_map["below_review_threshold"]
    assert "0.070" in reason_map["top_two_model_scores_close"]
    assert "water_supply" in reason_map["rules_and_model_disagree"]

    vague_nr = explain_complaint_routing(
        "Something is wrong near my house, please help",
        model=NeedsReviewStub(),
        threshold=0.55,
        margin_threshold=0.10,
    )
    assert vague_nr["routing_method"] == "ml_only_no_rule_match"
    assert vague_nr["rule_ml_agreement"]["status"] == "no_rule_match"
    assert vague_nr["rule_ml_agreement"]["agree"] is None
    assert "vague_complaint_text" in vague_nr["human_review"]["reason_codes"]
    assert "model_predicted_needs_review" in vague_nr["human_review"]["reason_codes"]
    assert "something is wrong" in vague_nr["rule_evidence"]["vague_phrases_matched"]


def test_explain_complaint_routing_preserves_existing_routing_decisions():
    model = _fitted_synthetic_model()
    samples = [
        "Garbage has not been collected from our street.",
        "The drain is blocked and the road is flooded",
        "Something is wrong near my house, please help",
        "Nali ka paani sadak par bhar raha hai.",
        "   ",
    ]
    for text in samples:
        raw = route_complaint(model, text, threshold=0.55, margin_threshold=0.10)
        exp = explain_complaint_routing(text, model=model, threshold=0.55, margin_threshold=0.10)
        assert exp["predicted_department"] == raw["suggested_label"]
        assert exp["ml_evidence"]["score"] == raw["score"]
        assert exp["human_review"]["required"] == raw["review_required"]
        assert exp["human_review"]["reason_codes"] == raw["reason_codes"]
        assert exp["ml_evidence"]["alternatives"] == raw["alternatives"]
        assert {
            r["rule_name"]: r["matched_phrases"]
            for r in exp["rule_evidence"]["matched_rules"]
        } == raw["rule_candidates"]


def test_explain_complaint_routing_reuses_routing_result_without_rerunning_predict_proba(monkeypatch):
    model = _fitted_synthetic_model()
    text = "Garbage has not been collected from our street."
    raw = route_complaint(model, text, threshold=0.55, margin_threshold=0.10)

    predict_proba_calls = 0
    orig_predict_proba = model.__class__.predict_proba

    def spy_predict_proba(self, X):
        nonlocal predict_proba_calls
        predict_proba_calls += 1
        return orig_predict_proba(self, X)

    monkeypatch.setattr(model.__class__, "predict_proba", spy_predict_proba)
    exp = explain_complaint_routing(text, model=model, threshold=0.55, routing_result=raw)
    assert predict_proba_calls == 0
    assert exp["ml_evidence"]["score"] == raw["score"]
    assert len(exp["ml_evidence"]["top_feature_contributions"]) > 0
