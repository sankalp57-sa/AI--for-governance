import json
import pandas as pd
import pytest

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from evaluation.audit_dataset import audit_dataframe
from evaluation.evaluate import (
    compute_approach_metrics,
    detect_train_test_leakage,
    evaluate_dataset,
    evaluate_split,
    render_markdown_report,
    save_evaluation_outputs,
)
from routing.engine import build_routing_pipeline, prepare_training_dataframe, train_routing_model


def _sample_dataframe() -> pd.DataFrame:
    rows = [
        ("C1", "Garbage is piling up on our street", "sanitation", "English"),
        ("C2", "Waste bins are overflowing near the market", "sanitation", "English"),
        ("C3", "Kachra sadak par pada hai", "sanitation", "Hinglish"),
        ("C4", "Dustbin has not been emptied for days", "sanitation", "English"),
        ("C5", "No water supply since morning", "water_supply", "English"),
        ("C6", "Tap water stopped coming in our lane", "water_supply", "English"),
        ("C7", "Paani nahi aa raha hai ghar mein", "water_supply", "Hinglish"),
        ("C8", "Water shortage in the whole block", "water_supply", "English"),
        ("C9", "Deep pothole on the main road", "roads", "English"),
        ("C10", "Footpath and road surface are broken", "roads", "English"),
        ("C11", "Gali ki sadak toot gayi hai", "roads", "Hinglish"),
        ("C12", "Repair the damaged pavement quickly", "roads", "English"),
        ("C13", "Something is wrong near my house", "needs_review", "English"),
        ("C14", "Please help nobody is fixing it", "needs_review", "English"),
        ("C15", "Area mein bahut problem hai", "needs_review", "Hinglish"),
        ("C16", "Issue is unclear please check", "needs_review", "English"),
    ]
    return pd.DataFrame(rows, columns=["complaint_id", "complaint_text", "label", "language_group"])


def test_prepare_training_dataframe_validates_columns_and_counts():
    with pytest.raises(ValueError, match="missing required columns"):
        prepare_training_dataframe(pd.DataFrame({"complaint_text": ["a", "b"]}))

    with pytest.raises(ValueError, match="at least two labels"):
        prepare_training_dataframe(
            pd.DataFrame({"complaint_text": ["a", "b"], "label": ["roads", "roads"]})
        )

    with pytest.raises(ValueError, match="at least two examples per label"):
        prepare_training_dataframe(
            pd.DataFrame({"complaint_text": ["a", "b", "c"], "label": ["roads", "roads", "sanitation"]})
        )


def test_compute_approach_metrics_separates_departments_and_triage():
    pred_df = pd.DataFrame([
        {"actual_label": "roads", "pred": "roads", "rev": False},
        {"actual_label": "sanitation", "pred": "roads", "rev": True},
        {"actual_label": "needs_review", "pred": "needs_review", "rev": True},
    ])
    metrics = compute_approach_metrics(
        pred_df,
        approach="demo",
        pred_col="pred",
        review_col="rev",
        all_labels=["needs_review", "roads", "sanitation"],
        department_labels=["roads", "sanitation"],
        note="unit test",
    )
    assert metrics["overall_accuracy"] == pytest.approx(2 / 3)
    assert metrics["auto_routed_count"] == 1
    assert metrics["selective_accuracy_on_auto_routed"] == pytest.approx(1.0)
    assert metrics["review_rate"] == pytest.approx(2 / 3)
    assert metrics["needs_review_recall"] == pytest.approx(1.0)
    assert metrics["review_precision"] == pytest.approx(0.5)
    assert metrics["department_escalation_rate"] == pytest.approx(0.5)
    # Department macro-F1 evaluates only roads (F1=2/3) and sanitation (F1=0.0), excluding needs_review.
    assert metrics["department_macro_f1"] == pytest.approx((2 / 3) / 2)


def test_compute_approach_metrics_handles_zero_auto_routed():
    pred_df = pd.DataFrame([
        {"actual_label": "roads", "pred": "needs_review", "rev": True},
        {"actual_label": "needs_review", "pred": "needs_review", "rev": True},
    ])
    metrics = compute_approach_metrics(
        pred_df,
        approach="all_review",
        pred_col="pred",
        review_col="rev",
        all_labels=["needs_review", "roads"],
        department_labels=["roads"],
        note="all escalated",
    )
    assert metrics["auto_routed_count"] == 0
    assert metrics["selective_accuracy_on_auto_routed"] is None


def test_evaluate_dataset_is_reproducible_and_leakage_free():
    df = _sample_dataframe()
    res1 = evaluate_dataset(df, random_state=42, test_size=0.25, evaluated_at_utc="2026-12-16T00:00:00+00:00")
    res2 = evaluate_dataset(df, random_state=42, test_size=0.25, evaluated_at_utc="2026-12-16T00:00:00+00:00")

    pd.testing.assert_frame_equal(res1["train_df"], res2["train_df"])
    pd.testing.assert_frame_equal(res1["test_df"], res2["test_df"])
    pd.testing.assert_frame_equal(res1["pred_df"], res2["pred_df"])
    pd.testing.assert_frame_equal(res1["metrics_df"], res2["metrics_df"])
    pd.testing.assert_frame_equal(res1["cm_df"], res2["cm_df"])

    assert res1["leakage_check"]["has_exact_leakage"] is False
    assert res1["leakage_check"]["index_overlap_count"] == 0
    assert res1["leakage_check"]["complaint_id_overlap_count"] == 0
    assert res1["leakage_check"]["exact_normalized_text_overlap_count"] == 0

    pred_df = res1["pred_df"]
    flagged = pred_df[pred_df["hybrid_review_required"]]
    assert (flagged["hybrid_effective_prediction"] == "needs_review").all()

    assert set(res1["metrics_df"]["approach"]) == {"rules_only", "ml_only", "hybrid_raw", "hybrid_effective"}
    assert res1["cm_df"].groupby("approach")["count"].sum().eq(len(pred_df)).all()
    assert not res1["lang_df"].empty
    assert res1["cv_folds"] == 4
    assert not res1["cv_df"].empty


def test_detect_train_test_leakage_and_training_only_fit():
    train_df = pd.DataFrame(
        [
            {"complaint_id": "1", "complaint_text": "No water supply today", "label": "water_supply"},
            {"complaint_id": "2", "complaint_text": "Garbage is overflowing", "label": "sanitation"},
        ],
        index=[0, 1],
    )
    test_df = pd.DataFrame(
        [
            {"complaint_id": "1", "complaint_text": "  no water   supply today ", "label": "water_supply"},
            {"complaint_id": "3", "complaint_text": "xyzzqunique_test_token pothole", "label": "roads"},
        ],
        index=[1, 2],
    )
    leak = detect_train_test_leakage(train_df, test_df)
    assert leak["has_exact_leakage"] is True
    assert leak["index_overlap_count"] == 1
    assert leak["complaint_id_overlap_count"] == 1
    assert leak["exact_normalized_text_overlap_count"] == 1

    # Ensure vectorizer vocabulary only sees training text, never test-only tokens.
    model = build_routing_pipeline(random_state=42)
    model.fit(train_df["complaint_text"], train_df["label"])
    assert "xyzzqunique_test_token" not in model.named_steps["tfidf"].vocabulary_


def test_reporting_and_non_overwriting_archive(tmp_path):
    df = _sample_dataframe()
    res1 = evaluate_dataset(
        df,
        dataset_name="synthetic_sample.csv",
        evaluated_at_utc="2026-12-16T01:00:00+00:00",
    )
    run_dir_1 = save_evaluation_outputs(res1, out_dir=tmp_path)

    res2 = evaluate_dataset(
        df,
        dataset_name="synthetic_sample.csv",
        evaluated_at_utc="2026-12-16T01:00:00+00:00",
    )
    run_dir_2 = save_evaluation_outputs(res2, out_dir=tmp_path)

    assert run_dir_1 != run_dir_2
    assert run_dir_1.exists() and run_dir_2.exists()

    report_json = json.loads((run_dir_1 / "evaluation_report.json").read_text(encoding="utf-8"))
    assert report_json["data_classification"] == "synthetic_only"
    assert report_json["dataset_identity"]["dataset_file"] == "synthetic_sample.csv"
    assert report_json["split_config"]["random_state"] == 42
    assert report_json["evaluation_date_utc"] == "2026-12-16T01:00:00+00:00"
    assert "needs_review" not in report_json["scoring_policy"]["department_labels"]

    md_text = render_markdown_report(report_json)
    assert "Synthetic-Data Results Only" in md_text
    assert "`hybrid_effective`" in md_text


def test_audit_dataframe_flags_duplicates_conflicts_and_near_duplicates():
    df = pd.DataFrame([
        {"complaint_id": "1", "complaint_text": "No water in street", "label": "water_supply", "language_group": "English"},
        {"complaint_id": "2", "complaint_text": "  no   water in street ", "label": "drainage", "language_group": "English"},
        {"complaint_id": "3", "complaint_text": "No water in street!", "label": "water_supply", "language_group": "English"},
        {"complaint_id": "4", "complaint_text": "", "label": "roads", "language_group": "English"},
    ])
    original_copy = df.copy()
    summary, exact_dupes, conflict_rows, near_dupes = audit_dataframe(df, dataset_file="sample.csv", near_dup_threshold=0.70)

    pd.testing.assert_frame_equal(df, original_copy)
    assert summary["rows"] == 4
    assert summary["empty_complaint_text_rows"] == 1
    assert summary["duplicate_normalized_text_groups"] == 1
    assert summary["conflicting_label_text_groups"] == 1
    assert summary["near_duplicate_candidate_pairs"] >= 1
    assert len(exact_dupes) == 2
    assert len(conflict_rows) == 2
    assert not near_dupes.empty


def test_evaluate_split_rejects_overlapping_indices_or_ids():
    df = _sample_dataframe()
    with pytest.raises(ValueError, match="row index"):
        evaluate_split(df, df)

    train_df = df.iloc[:8].copy()
    test_df = df.iloc[8:].copy()
    test_df.iloc[0, test_df.columns.get_loc("complaint_id")] = train_df.iloc[0]["complaint_id"]
    with pytest.raises(ValueError, match="complaint_id"):
        evaluate_split(train_df, test_df)


def test_preprocessing_and_model_fit_only_see_training_data(monkeypatch):
    df = _sample_dataframe()
    train_df = df.iloc[[0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]].copy()
    probe_row = df.iloc[[3]].copy()
    sentinel = "only_in_test_split_sentinel_token"
    test_df_a = pd.concat([
        probe_row,
        df.iloc[[7, 11, 15]],
    ])
    test_df_b = pd.concat([
        probe_row,
        pd.DataFrame([
            ("C99", f"{sentinel} pothole road", "roads", "English"),
            ("C100", f"{sentinel} water shortage", "water_supply", "English"),
        ], columns=df.columns, index=[99, 100]),
    ])

    fit_calls = []
    orig_fit_transform = TfidfVectorizer.fit_transform
    orig_clf_fit = LogisticRegression.fit

    def spy_fit_transform(self, raw_documents, y=None):
        fit_calls.append(("tfidf", list(raw_documents)))
        return orig_fit_transform(self, raw_documents, y)

    def spy_clf_fit(self, X, y, sample_weight=None):
        fit_calls.append(("clf", X.shape[0], list(y)))
        return orig_clf_fit(self, X, y, sample_weight=sample_weight)

    monkeypatch.setattr(TfidfVectorizer, "fit_transform", spy_fit_transform)
    monkeypatch.setattr(LogisticRegression, "fit", spy_clf_fit)

    pred_a = evaluate_split(train_df, test_df_a, random_state=42)
    pred_b = evaluate_split(train_df, test_df_b, random_state=42)

    tfidf_docs = [call[1] for call in fit_calls if call[0] == "tfidf"]
    clf_calls = [call for call in fit_calls if call[0] == "clf"]
    assert len(tfidf_docs) == 2
    assert len(clf_calls) == 2
    for docs in tfidf_docs:
        assert docs == train_df["complaint_text"].tolist()
        assert all(sentinel not in doc for doc in docs)
    for _, n_rows, y_vals in clf_calls:
        assert n_rows == len(train_df)
        assert y_vals == train_df["label"].tolist()

    # Predictions and scores on the shared probe row must be invariant to other test rows.
    probe_cols = ["ml_prediction", "hybrid_prediction", "hybrid_top_score_not_calibrated"]
    pd.testing.assert_series_equal(pred_a.iloc[0][probe_cols], pred_b.iloc[0][probe_cols])


def test_train_routing_model_fits_exclusively_on_train_split_and_is_reproducible(monkeypatch):
    df = _sample_dataframe()
    seen_fit_docs = []
    orig_fit_transform = TfidfVectorizer.fit_transform

    def spy_fit_transform(self, raw_documents, y=None):
        seen_fit_docs.append(list(raw_documents))
        return orig_fit_transform(self, raw_documents, y)

    monkeypatch.setattr(TfidfVectorizer, "fit_transform", spy_fit_transform)
    _, metrics_1 = train_routing_model(df, random_state=42)
    _, metrics_2 = train_routing_model(df, random_state=42)

    assert len(seen_fit_docs) == 2
    assert seen_fit_docs[0] == seen_fit_docs[1]
    assert len(seen_fit_docs[0]) + metrics_1["test_rows"] == len(df)
    test_texts = set(df.loc[metrics_1["y_test"].index, "complaint_text"])
    assert set(seen_fit_docs[0]).isdisjoint(test_texts)
    assert list(metrics_1["y_test"]) == list(metrics_2["y_test"])
    assert list(metrics_1["predictions"]) == list(metrics_2["predictions"])


def test_duplicate_normalized_texts_do_not_leak_across_train_and_test():
    df = _sample_dataframe()
    dup_rows = pd.DataFrame([
        ("C17", "  GARBAGE is piling up on our street ", "sanitation", "English"),
        ("C18", "  no water supply since morning ", "water_supply", "English"),
    ], columns=df.columns)
    combined = pd.concat([df, dup_rows], ignore_index=True)

    results = evaluate_dataset(combined, random_state=42, test_size=0.25)
    assert results["report_json"]["dataset_identity"]["total_records"] == len(combined)
    assert results["report_json"]["dataset_identity"]["valid_records_evaluated"] == len(combined)
    assert results["report_json"]["split_config"]["strategy"] == "group_shuffle_duplicate_safe"
    assert results["leakage_check"]["exact_normalized_text_overlap_count"] == 0
    assert results["leakage_check"]["has_exact_leakage"] is False


def test_different_random_seeds_produce_different_splits():
    df = _sample_dataframe()
    res_42 = evaluate_dataset(df, random_state=42, test_size=0.25)
    res_99 = evaluate_dataset(df, random_state=99, test_size=0.25)
    assert list(res_42["test_df"]["complaint_id"]) != list(res_99["test_df"]["complaint_id"])
