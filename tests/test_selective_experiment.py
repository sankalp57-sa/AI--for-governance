import json
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from evaluation.selective_experiment import (
    _evaluate_policy_on_pairs,
    compute_selective_metrics,
    render_selective_markdown_report,
    run_selective_experiment,
    save_selective_experiment_outputs,
    select_validation_threshold,
)


def _sample_dataframe() -> pd.DataFrame:
    rows = [
        ("C1", "Garbage is piling up on our street", "sanitation", "English"),
        ("C2", "Waste bins are overflowing near the market", "sanitation", "English"),
        ("C3", "Kachra sadak par pada hai", "sanitation", "Hinglish"),
        ("C4", "Dustbin has not been emptied for days", "sanitation", "English"),
        ("C5", "Trash collection is delayed in our lane", "sanitation", "English"),
        ("C6", "No water supply since morning", "water_supply", "English"),
        ("C7", "Tap water stopped coming in our lane", "water_supply", "English"),
        ("C8", "Paani nahi aa raha hai ghar mein", "water_supply", "Hinglish"),
        ("C9", "Water shortage in the whole block", "water_supply", "English"),
        ("C10", "No water in taps for two days", "water_supply", "English"),
        ("C11", "Deep pothole on the main road", "roads", "English"),
        ("C12", "Footpath and road surface are broken", "roads", "English"),
        ("C13", "Gali ki sadak toot gayi hai", "roads", "Hinglish"),
        ("C14", "Repair the damaged pavement quickly", "roads", "English"),
        ("C15", "Big pothole near bus stop road", "roads", "English"),
        ("C16", "Something is wrong near my house", "needs_review", "English"),
        ("C17", "Please help nobody is fixing it", "needs_review", "English"),
        ("C18", "Area mein bahut problem hai", "needs_review", "Hinglish"),
        ("C19", "Issue is unclear please check", "needs_review", "English"),
        ("C20", "Please help urgent problem here", "needs_review", "English"),
    ]
    return pd.DataFrame(rows, columns=["complaint_id", "complaint_text", "label", "language_group"])


def test_threshold_and_margin_abstention_preserve_rule_safeguards():
    class StubClassifier:
        classes_ = ["roads", "sanitation", "water_supply"]

    class StubModel:
        named_steps = {"clf": StubClassifier()}

        def predict_proba(self, texts):
            # High top score (0.60) but tiny margin over second class (0.05) for first case,
            # moderate score (0.45) with wide margin (0.25) for second case.
            out = []
            for text in texts:
                if "close" in text:
                    out.append([0.60, 0.55, 0.05])
                else:
                    out.append([0.45, 0.20, 0.15])
            return out

    eval_df = pd.DataFrame([
        {"complaint_id": "1", "complaint_text": "pothole on the road close", "label": "roads"},
        {"complaint_id": "2", "complaint_text": "pothole on the road clear", "label": "roads"},
        {"complaint_id": "3", "complaint_text": "pothole on the road and garbage", "label": "roads"},
        {"complaint_id": "4", "complaint_text": "something unclear happened", "label": "roads"},
    ])

    # Strict margin (0.10) abstains on row 1 (margin 0.05), accepts row 2 (score 0.45 >= 0.40, margin 0.25 >= 0.10),
    # and rule safeguards still abstain on row 3 (multiple rules) and row 4 (no rule match).
    res = _evaluate_policy_on_pairs(
        [(StubModel(), eval_df)],
        policy="hybrid_with_rules",
        confidence_threshold=0.40,
        margin_threshold=0.10,
    )
    assert list(res["review_required"]) == [True, False, True, True]
    assert "top_two_model_scores_close" in res.loc[0, "reason_codes"]
    assert "multiple_rule_categories_matched" in res.loc[2, "reason_codes"]
    assert "no_rule_evidence" in res.loc[3, "reason_codes"]


def test_compute_selective_metrics_calculates_coverage_f1_and_wrong_auto_rate():
    pred_df = pd.DataFrame([
        {"actual_label": "roads", "predicted_label": "roads", "review_required": False},
        {"actual_label": "sanitation", "predicted_label": "roads", "review_required": False},
        {"actual_label": "water_supply", "predicted_label": "water_supply", "review_required": True},
        {"actual_label": "needs_review", "predicted_label": "roads", "review_required": True},
    ])
    m = compute_selective_metrics(
        pred_df,
        department_labels=["roads", "sanitation", "water_supply"],
        policy="demo",
        confidence_threshold=0.30,
        margin_threshold=0.05,
    )
    assert m["accepted_count"] == 2
    assert m["automatic_routing_coverage"] == pytest.approx(0.50)
    assert m["human_review_rate"] == pytest.approx(0.50)
    assert m["incorrect_auto_routed_count"] == 1
    assert m["incorrect_automatic_routing_rate"] == pytest.approx(0.50)
    assert m["overall_incorrect_auto_routing_rate"] == pytest.approx(0.25)
    # On accepted rows: roads F1 = 2/3, sanitation F1 = 0 -> macro F1 = 1/3.
    assert m["accepted_macro_f1"] == pytest.approx((2 / 3) / 2)
    assert m["needs_review_recall"] == pytest.approx(1.0)

    all_abstained = pred_df.assign(review_required=True)
    m_none = compute_selective_metrics(
        all_abstained,
        department_labels=["roads", "sanitation", "water_supply"],
        policy="demo",
        confidence_threshold=0.90,
        margin_threshold=0.20,
    )
    assert m_none["accepted_count"] == 0
    assert m_none["automatic_routing_coverage"] == 0.0
    assert m_none["human_review_rate"] == 1.0
    assert m_none["accepted_macro_f1"] is None
    assert m_none["incorrect_automatic_routing_rate"] is None


def test_select_validation_threshold_handles_zero_coverage_honestly():
    empty_cov_grid = pd.DataFrame([
        {
            "policy": "hybrid_with_rules",
            "confidence_threshold": 0.55,
            "margin_threshold": 0.10,
            "accepted_count": 0,
            "automatic_routing_coverage": 0.0,
            "accepted_macro_f1": None,
            "incorrect_automatic_routing_rate": None,
        }
    ])
    selection = select_validation_threshold(empty_cov_grid)
    assert selection["selected"] is False
    assert selection["confidence_threshold"] is None
    assert selection["margin_threshold"] is None


def test_selective_experiment_never_leaks_test_set_into_fit_or_selection(monkeypatch):
    from sklearn.linear_model import LogisticRegression

    df = _sample_dataframe()
    seen_word_fit_docs = []
    seen_clf_sizes = []
    orig_fit_transform = TfidfVectorizer.fit_transform
    orig_clf_fit = LogisticRegression.fit

    def spy_fit_transform(self, raw_documents, y=None):
        if self.analyzer == "word":
            seen_word_fit_docs.append(list(raw_documents))
        return orig_fit_transform(self, raw_documents, y)

    def spy_clf_fit(self, X, y, sample_weight=None):
        seen_clf_sizes.append(X.shape[0])
        return orig_clf_fit(self, X, y, sample_weight=sample_weight)

    monkeypatch.setattr(TfidfVectorizer, "fit_transform", spy_fit_transform)
    monkeypatch.setattr(LogisticRegression, "fit", spy_clf_fit)

    results_1 = run_selective_experiment(
        df,
        confidence_grid=(0.15, 0.25, 0.55),
        margin_grid=(0.00, 0.05),
        random_state=42,
        test_size=0.25,
        max_val_folds=3,
        evaluated_at_utc="2026-12-19T00:00:00+00:00",
    )
    results_2 = run_selective_experiment(
        df,
        confidence_grid=(0.15, 0.25, 0.55),
        margin_grid=(0.00, 0.05),
        random_state=42,
        test_size=0.25,
        max_val_folds=3,
        evaluated_at_utc="2026-12-19T00:00:00+00:00",
    )

    locked_test_texts = set(results_1["test_df"]["complaint_text"])
    assert len(locked_test_texts) > 0
    # 2 runs * (3 inner validation folds + 1 final train_val fit) = 8 pipeline fits.
    assert len(seen_word_fit_docs) == 8
    assert len(seen_clf_sizes) == 8
    for docs in seen_word_fit_docs:
        assert set(docs).isdisjoint(locked_test_texts)
    assert max(seen_clf_sizes) == len(results_1["train_val_df"])

    # Outer and all inner validation folds must have zero exact leakage.
    safeguards = results_1["report_json"]["split_and_leakage_safeguards"]
    assert safeguards["outer_leakage_check"]["has_exact_leakage"] is False
    for fold_check in safeguards["inner_fold_leakage_checks"]:
        assert fold_check["has_exact_leakage"] is False

    # Reproducibility across runs with identical seed.
    pd.testing.assert_frame_equal(results_1["grid_df"], results_2["grid_df"])
    pd.testing.assert_frame_equal(results_1["locked_test_df"], results_2["locked_test_df"])
    assert results_1["selection"] == results_2["selection"]


def test_selective_experiment_groups_duplicate_texts_and_archives_reports(tmp_path):
    df = _sample_dataframe()
    dups = pd.DataFrame([
        ("C21", "  GARBAGE is piling up on our street ", "sanitation", "English"),
        ("C22", "  no water supply since morning ", "water_supply", "English"),
    ], columns=df.columns)
    combined = pd.concat([df, dups], ignore_index=True)

    results = run_selective_experiment(
        combined,
        confidence_grid=(0.15, 0.30),
        margin_grid=(0.00, 0.05),
        random_state=42,
        test_size=0.25,
        max_val_folds=3,
        dataset_name="dup_sample.csv",
        evaluated_at_utc="2026-12-19T01:00:00+00:00",
    )
    safeguards = results["report_json"]["split_and_leakage_safeguards"]
    assert safeguards["outer_split_strategy"] == "group_shuffle_duplicate_safe"
    assert safeguards["validation_cv_strategy"] == "stratified_group_kfold"
    assert safeguards["outer_leakage_check"]["exact_normalized_text_overlap_count"] == 0
    for fold_check in safeguards["inner_fold_leakage_checks"]:
        assert fold_check["exact_normalized_text_overlap_count"] == 0

    run_dir = save_selective_experiment_outputs(results, out_dir=tmp_path)
    report_json = json.loads((run_dir / "selective_experiment_report.json").read_text(encoding="utf-8"))
    md_report = render_selective_markdown_report(report_json)

    assert report_json["data_classification"] == "synthetic_only"
    assert "not calibrated probabilities" in report_json["warning"]
    assert "Validation Score & Margin Distribution (Uncalibrated)" in md_report
    assert "Locked Test-Set Evaluation" in md_report
