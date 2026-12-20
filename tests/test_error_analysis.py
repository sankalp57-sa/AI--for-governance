import json
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from evaluation.error_analysis import (
    categorize_error,
    compare_hindi_vs_english,
    compute_department_metrics_and_confusion,
    extract_misclassified_complaints,
    render_error_analysis_markdown,
    run_error_analysis,
    save_error_analysis_outputs,
)


def _sample_multilingual_df() -> pd.DataFrame:
    rows = [
        ("C1", "Garbage has not been collected", "sanitation", "English"),
        ("C2", "Waste bins are overflowing", "sanitation", "English"),
        ("C3", "कचरा सड़क पर फैल रहा है", "sanitation", "Hindi"),
        ("C4", "कूड़ा कई दिनों से नहीं उठाया", "sanitation", "Hindi"),
        ("C5", "No water supply today", "water_supply", "English"),
        ("C6", "Tap water stopped coming", "water_supply", "English"),
        ("C7", "नल में पानी नहीं आ रहा है", "water_supply", "Hindi"),
        ("C8", "पानी की आपूर्ति बंद है", "water_supply", "Hindi"),
        ("C9", "Deep pothole in the road", "roads", "English"),
        ("C10", "Footpath tiles are broken", "roads", "English"),
        ("C11", "सड़क पर बड़ा गड्ढा है", "roads", "Hindi"),
        ("C12", "मुख्य सड़क क्षतिग्रस्त है", "roads", "Hindi"),
        ("C13", "Something is wrong near house", "needs_review", "English"),
        ("C14", "Please help fix this issue", "needs_review", "English"),
        ("C15", "यहाँ बहुत परेशानी हो रही है", "needs_review", "Hindi"),
        ("C16", "कृपया मदद करें समस्या समझ नहीं आ रही", "needs_review", "Hindi"),
    ]
    return pd.DataFrame(rows, columns=["complaint_id", "complaint_text", "label", "language_group"])


def test_per_department_metrics_confusion_and_missing_classes():
    pred_df = pd.DataFrame([
        {"actual_department": "roads", "predicted_department": "roads"},
        {"actual_department": "roads", "predicted_department": "sanitation"},
        {"actual_department": "sanitation", "predicted_department": "sanitation"},
        {"actual_department": "needs_review", "predicted_department": "roads"},
    ])
    depts = ["roads", "sanitation", "water_supply"]  # water_supply is missing from test rows
    per_dept, dept_cm, full_cm = compute_department_metrics_and_confusion(pred_df, depts)

    by_dept = {row["department"]: row for row in per_dept}
    # roads: TP=1 (row 0), FP=1 (row 3), FN=1 (row 1) -> P=0.5, R=0.5, F1=0.5, support=2
    assert by_dept["roads"]["precision"] == pytest.approx(0.5)
    assert by_dept["roads"]["recall"] == pytest.approx(0.5)
    assert by_dept["roads"]["f1"] == pytest.approx(0.5)
    assert by_dept["roads"]["support"] == 2
    assert by_dept["roads"]["present_in_test"] is True

    # sanitation: TP=1, FP=1, FN=0 -> P=0.5, R=1.0, F1=2/3, support=1
    assert by_dept["sanitation"]["precision"] == pytest.approx(0.5)
    assert by_dept["sanitation"]["recall"] == pytest.approx(1.0)
    assert by_dept["sanitation"]["f1"] == pytest.approx(2 / 3)

    # missing class water_supply must be reported safely with support=0
    assert by_dept["water_supply"]["support"] == 0
    assert by_dept["water_supply"]["present_in_test"] is False
    assert by_dept["water_supply"]["f1"] == 0.0

    cm_map = {
        (r["actual_department"], r["predicted_department"]): r["count"]
        for _, r in dept_cm.iterrows()
    }
    assert cm_map[("roads", "roads")] == 1
    assert cm_map[("roads", "sanitation")] == 1
    assert cm_map[("water_supply", "water_supply")] == 0
    assert full_cm["count"].sum() == 4


def test_error_categorization_and_misclassified_export():
    assert categorize_error("roads", "needs_review", {}) == "abstained_to_needs_review"
    assert categorize_error("needs_review", "roads", {}) == "false_auto_route_on_needs_review"
    assert categorize_error("roads", "sanitation", {}) == "cross_department_with_no_rule_match"
    assert categorize_error("roads", "drainage", {"roads": ["sadak"]}) == "cross_department_despite_matching_rule"
    assert categorize_error("roads", "sanitation", {"sanitation": ["garbage"]}) == "cross_department_with_other_rule_match"

    pred_df = pd.DataFrame([
        {
            "complaint_id": "1",
            "complaint_text": "pothole on road",
            "language": "English",
            "actual_department": "roads",
            "predicted_department": "roads",
            "prediction_score": 0.80,
            "second_department": "drainage",
            "second_score": 0.10,
            "score_margin": 0.70,
            "error_category": "",
            "rule_match_count": 1,
            "matched_rule_departments": "roads",
            "hybrid_review_required": False,
            "hybrid_reason_codes": "no_extra_review_triggered_by_demo_policy",
            "rules_prediction": "roads",
        },
        {
            "complaint_id": "2",
            "complaint_text": "sadak toot gayi",
            "language": "Hinglish",
            "actual_department": "roads",
            "predicted_department": "drainage",
            "prediction_score": 0.25,
            "second_department": "roads",
            "second_score": 0.22,
            "score_margin": 0.03,
            "error_category": "cross_department_despite_matching_rule",
            "rule_match_count": 1,
            "matched_rule_departments": "roads",
            "hybrid_review_required": True,
            "hybrid_reason_codes": "below_review_threshold;rules_and_model_disagree",
            "rules_prediction": "roads",
        },
    ])
    exported = extract_misclassified_complaints(pred_df)
    assert len(exported) == 1
    row = exported.iloc[0]
    assert row["complaint_id"] == "2"
    assert row["actual_department"] == "roads"
    assert row["predicted_department"] == "drainage"
    assert row["prediction_score"] == pytest.approx(0.25)
    assert row["language"] == "Hinglish"
    assert row["error_category"] == "cross_department_despite_matching_rule"


def test_compare_hindi_vs_english_checks_label_reliability():
    base = pd.DataFrame([
        {"actual_department": "roads", "predicted_department": "roads", "rule_match_count": 1, "hybrid_review_required": False},
        {"actual_department": "roads", "predicted_department": "sanitation", "rule_match_count": 0, "hybrid_review_required": True},
    ])
    assert compare_hindi_vs_english(base, ["roads", "sanitation"])["available"] is False

    incomplete = base.assign(language=["English", ""])
    assert compare_hindi_vs_english(incomplete, ["roads", "sanitation"])["available"] is False

    english_only = base.assign(language=["English", "English"])
    res_eng = compare_hindi_vs_english(english_only, ["roads", "sanitation"])
    assert res_eng["available"] is False
    assert "Hindi" in res_eng["reason"]

    both = base.assign(language=["English", "Hindi"])
    res_both = compare_hindi_vs_english(both, ["roads", "sanitation"])
    assert res_both["available"] is True
    assert res_both["small_sample_warning"] is True
    assert res_both["languages"]["English"]["accuracy"] == pytest.approx(1.0)
    assert res_both["languages"]["Hindi"]["accuracy"] == pytest.approx(0.0)


def test_run_error_analysis_isolates_test_data_and_saves_reproducible_reports(monkeypatch, tmp_path):
    df = _sample_multilingual_df()
    seen_word_fit_docs = []
    orig_fit_transform = TfidfVectorizer.fit_transform
    orig_clf_fit = LogisticRegression.fit
    seen_clf_rows = []

    def spy_fit_transform(self, raw_documents, y=None):
        if self.analyzer == "word":
            seen_word_fit_docs.append(list(raw_documents))
        return orig_fit_transform(self, raw_documents, y)

    def spy_clf_fit(self, X, y, sample_weight=None):
        seen_clf_rows.append(X.shape[0])
        return orig_clf_fit(self, X, y, sample_weight=sample_weight)

    monkeypatch.setattr(TfidfVectorizer, "fit_transform", spy_fit_transform)
    monkeypatch.setattr(LogisticRegression, "fit", spy_clf_fit)

    res1 = run_error_analysis(
        df,
        random_state=42,
        test_size=0.25,
        dataset_name="sample_multi.csv",
        evaluated_at_utc="2026-12-20T01:00:00+00:00",
    )
    res2 = run_error_analysis(
        df,
        random_state=42,
        test_size=0.25,
        dataset_name="sample_multi.csv",
        evaluated_at_utc="2026-12-20T01:00:00+00:00",
    )

    locked_test_texts = set(res1["test_df"]["complaint_text"])
    assert len(seen_word_fit_docs) == 2
    assert seen_clf_rows == [len(res1["train_df"]), len(res2["train_df"])]
    for docs in seen_word_fit_docs:
        assert set(docs).isdisjoint(locked_test_texts)

    pd.testing.assert_frame_equal(res1["pred_df"], res2["pred_df"])
    pd.testing.assert_frame_equal(res1["misclassified_ml_df"], res2["misclassified_ml_df"])

    run_dir_1 = save_error_analysis_outputs(res1, out_dir=tmp_path)
    run_dir_2 = save_error_analysis_outputs(res2, out_dir=tmp_path)
    assert run_dir_1 != run_dir_2

    report_json = json.loads((run_dir_1 / "error_analysis_report.json").read_text(encoding="utf-8"))
    md_text = render_error_analysis_markdown(report_json)
    assert report_json["data_classification"] == "synthetic_only"
    assert report_json["split_and_leakage_safeguards"]["leakage_check"]["has_exact_leakage"] is False
    assert "hypothesized_explanations_not_established" in report_json
    assert "Hypothesized Explanations (Not Established by This Split Alone)" in md_text
    assert (run_dir_1 / "misclassified_complaints.csv").exists()
