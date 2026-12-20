"""Dedicated model error-analysis pipeline for CivicAI.

Evaluates a frozen TF-IDF + Logistic Regression pipeline (fitted strictly on the
training split) against the locked held-out test set without tuning thresholds
on test data or modifying production routing behaviour.

Outputs:
- Department-only and full-outcome confusion matrices
- Per-department precision, recall, and F1 (handling missing/zero-support classes)
- Misclassified complaint export with analytical error categories
- Hindi vs. English comparison (only when reliable language labels exist)
- Reproducible JSON and Markdown reports distinguishing measured errors from
  hypothesized explanations.
"""
from __future__ import annotations
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
from typing import Any

import pandas as pd
import sklearn
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.audit_dataset import audit_dataframe  # noqa: E402
from evaluation.evaluate import (  # noqa: E402
    DATA_PATH,
    HUMAN_REVIEW_LABEL,
    HYBRID_MARGIN_THRESHOLD,
    HYBRID_THRESHOLD,
    OUT_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    _file_sha256,
    assert_disjoint_split,
    detect_train_test_leakage,
    rules_prediction,
)
from evaluation.selective_experiment import _split_train_val_and_test  # noqa: E402
from routing import APP_VERSION  # noqa: E402
from routing.engine import (  # noqa: E402
    RULES,
    build_routing_pipeline,
    prepare_training_dataframe,
    route_complaint,
)

ERROR_CATEGORIES = (
    "abstained_to_needs_review",
    "false_auto_route_on_needs_review",
    "cross_department_with_no_rule_match",
    "cross_department_despite_matching_rule",
    "cross_department_with_other_rule_match",
)


def categorize_error(
    actual_department: str,
    predicted_department: str,
    rule_hits: dict[str, list[str]],
) -> str:
    """Assign an observable analytical error category without guessing unverified causes."""
    if predicted_department == HUMAN_REVIEW_LABEL and actual_department != HUMAN_REVIEW_LABEL:
        return "abstained_to_needs_review"
    if actual_department == HUMAN_REVIEW_LABEL and predicted_department != HUMAN_REVIEW_LABEL:
        return "false_auto_route_on_needs_review"
    if not rule_hits:
        return "cross_department_with_no_rule_match"
    if actual_department in rule_hits:
        return "cross_department_despite_matching_rule"
    return "cross_department_with_other_rule_match"


def compute_department_metrics_and_confusion(
    pred_df: pd.DataFrame,
    department_labels: list[str],
    pred_col: str = "predicted_department",
) -> tuple[list[dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    """Compute per-department P/R/F1 and confusion matrices, tolerating missing classes."""
    if not department_labels:
        empty_cm = pd.DataFrame(columns=["actual_department", "predicted_department", "count"])
        return [], empty_cm, empty_cm

    y_true = pred_df["actual_department"].tolist()
    y_pred = pred_df[pred_col].tolist()

    report = classification_report(
        y_true,
        y_pred,
        labels=department_labels,
        output_dict=True,
        zero_division=0,
    )
    per_department = []
    for dept in department_labels:
        stats = report.get(dept, {"precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 0})
        support = int(stats["support"])
        per_department.append({
            "department": dept,
            "precision": float(stats["precision"]),
            "recall": float(stats["recall"]),
            "f1": float(stats["f1-score"]),
            "support": support,
            "present_in_test": support > 0,
        })

    dept_cm = confusion_matrix(y_true, y_pred, labels=department_labels)
    dept_cm_rows = []
    for i, actual_dept in enumerate(department_labels):
        for j, pred_dept in enumerate(department_labels):
            dept_cm_rows.append({
                "actual_department": actual_dept,
                "predicted_department": pred_dept,
                "count": int(dept_cm[i, j]),
            })

    all_outcomes = department_labels + [HUMAN_REVIEW_LABEL]
    full_cm = confusion_matrix(y_true, y_pred, labels=all_outcomes)
    full_cm_rows = []
    for i, actual_lbl in enumerate(all_outcomes):
        for j, pred_lbl in enumerate(all_outcomes):
            full_cm_rows.append({
                "actual_label": actual_lbl,
                "predicted_label": pred_lbl,
                "count": int(full_cm[i, j]),
            })

    return per_department, pd.DataFrame(dept_cm_rows), pd.DataFrame(full_cm_rows)


def extract_misclassified_complaints(
    pred_df: pd.DataFrame,
    pred_col: str = "predicted_department",
) -> pd.DataFrame:
    """Return misclassified complaints with required export columns and analytical error group."""
    export_cols = [
        "complaint_id",
        "actual_department",
        "predicted_department",
        "prediction_score",
        "second_department",
        "second_score",
        "score_margin",
        "language",
        "error_category",
        "rule_match_count",
        "matched_rule_departments",
        "hybrid_review_required",
        "hybrid_reason_codes",
        "rules_prediction",
        "complaint_text",
    ]
    wrong = pred_df[pred_df["actual_department"] != pred_df[pred_col]].copy()
    if wrong.empty:
        return pd.DataFrame(columns=export_cols)

    if pred_col != "predicted_department":
        wrong["predicted_department"] = wrong[pred_col]
    return wrong[export_cols].sort_values(
        by=["error_category", "actual_department", "complaint_id"]
    ).reset_index(drop=True)


def _extract_language_series(df: pd.DataFrame) -> tuple[pd.Series | None, str | None]:
    """Identify reliable language column if present and populated."""
    for col in ("language_group", "language"):
        if col in df.columns:
            cleaned = df[col].fillna("").astype(str).str.strip()
            if cleaned.ne("").any():
                return cleaned, col
            return cleaned, col
    return None, None


def compare_hindi_vs_english(
    pred_df: pd.DataFrame,
    department_labels: list[str],
    pred_col: str = "predicted_department",
) -> dict[str, Any]:
    """Compare Hindi vs. English performance only if reliable language labels exist."""
    lang_series = pred_df["language"].fillna("").astype(str).str.strip() if "language" in pred_df.columns else pd.Series([], dtype=str)
    if lang_series.empty or lang_series.eq("").all():
        return {
            "available": False,
            "reason": "No reliable language labels available in evaluation dataset.",
            "languages": {},
        }

    missing_count = int(lang_series.eq("").sum())
    if missing_count > 0:
        return {
            "available": False,
            "reason": f"Language labels are incomplete ({missing_count} missing/empty rows).",
            "languages": {},
        }

    working = pred_df.assign(language=lang_series)
    present_languages = set(working["language"].unique())
    if not {"Hindi", "English"}.issubset(present_languages):
        missing_langs = sorted({"Hindi", "English"} - present_languages)
        return {
            "available": False,
            "reason": f"Cannot compare Hindi and English: missing {', '.join(missing_langs)} in evaluated split.",
            "present_languages": sorted(present_languages),
            "languages": {},
        }

    per_lang: dict[str, dict[str, Any]] = {}
    for lang_name in sorted(present_languages):
        sub = working[working["language"] == lang_name]
        correct = (sub["actual_department"] == sub[pred_col])
        dept_sub = sub[sub["actual_department"] != HUMAN_REVIEW_LABEL]
        dept_acc = (
            float((dept_sub["actual_department"] == dept_sub[pred_col]).mean())
            if len(dept_sub) > 0
            else None
        )
        per_lang[lang_name] = {
            "rows": int(len(sub)),
            "department_rows": int(len(dept_sub)),
            "accuracy": float(correct.mean()),
            "department_accuracy": dept_acc,
            "misclassified_count": int((~correct).sum()),
            "rule_matched_rate": float((sub["rule_match_count"] > 0).mean()),
            "hybrid_review_rate": float(sub["hybrid_review_required"].astype(bool).mean()),
        }

    hindi_acc = per_lang["Hindi"]["accuracy"]
    english_acc = per_lang["English"]["accuracy"]
    return {
        "available": True,
        "reason": "Both Hindi and English labels are present and populated in the evaluated split.",
        "small_sample_warning": (
            min(per_lang["Hindi"]["rows"], per_lang["English"]["rows"]) < 10
        ),
        "hindi_minus_english_accuracy_gap": float(hindi_acc - english_acc),
        "languages": per_lang,
    }


def _evaluate_model_predictions(
    model: Any,
    eval_df: pd.DataFrame,
    threshold: float = HYBRID_THRESHOLD,
    margin_threshold: float = HYBRID_MARGIN_THRESHOLD,
) -> pd.DataFrame:
    """Run frozen model + rules on eval_df without altering production routing."""
    lang_series, _ = _extract_language_series(eval_df)
    records = []
    for pos, (_, row) in enumerate(eval_df.iterrows()):
        text = row["complaint_text"]
        actual = str(row["label"])
        hybrid = route_complaint(
            model,
            text,
            threshold=threshold,
            margin_threshold=margin_threshold,
        )
        ml_pred = str(hybrid.get("suggested_label") or HUMAN_REVIEW_LABEL)
        top_score = float(hybrid["score"]) if hybrid["score"] is not None else 0.0
        second_dept = str(hybrid["second_label"]) if hybrid.get("second_label") else ""
        second_score = float(hybrid["second_score"]) if hybrid.get("second_score") is not None else 0.0
        score_margin = top_score - second_score
        rule_hits = hybrid.get("rule_candidates", {})
        rule_pred, _, _ = rules_prediction(text)
        hybrid_review = bool(hybrid.get("review_required", True))
        hybrid_effective = HUMAN_REVIEW_LABEL if hybrid_review else ml_pred
        lang_val = str(lang_series.iloc[pos]) if lang_series is not None else ""

        records.append({
            "complaint_id": str(row.get("complaint_id", "")),
            "complaint_text": str(text),
            "language": lang_val,
            "actual_department": actual,
            "predicted_department": ml_pred,
            "hybrid_effective_prediction": hybrid_effective,
            "rules_prediction": rule_pred,
            "prediction_score": top_score,
            "second_department": second_dept,
            "second_score": second_score,
            "score_margin": score_margin,
            "rule_match_count": int(len(rule_hits)),
            "matched_rule_departments": ";".join(sorted(rule_hits.keys())),
            "hybrid_review_required": hybrid_review,
            "hybrid_reason_codes": ";".join(hybrid.get("reason_codes", [])),
            "error_category": (
                ""
                if actual == ml_pred
                else categorize_error(actual, ml_pred, rule_hits)
            ),
            "hybrid_effective_error_category": (
                ""
                if actual == hybrid_effective
                else categorize_error(actual, hybrid_effective, rule_hits)
            ),
        })
    return pd.DataFrame(records)


def run_error_analysis(
    df: pd.DataFrame,
    department_labels: list[str] | None = None,
    random_state: int = RANDOM_STATE,
    test_size: float = TEST_SIZE,
    threshold: float = HYBRID_THRESHOLD,
    margin_threshold: float = HYBRID_MARGIN_THRESHOLD,
    dataset_name: str = DATA_PATH.name,
    dataset_path: Path | None = None,
    evaluated_at_utc: str | None = None,
) -> dict[str, Any]:
    """Run leakage-isolated model error analysis on the locked held-out test set."""
    audit_summary, _, _, _ = audit_dataframe(df, dataset_file=dataset_name)
    clean = prepare_training_dataframe(df)

    all_present_depts = sorted(lbl for lbl in clean["label"].unique() if lbl != HUMAN_REVIEW_LABEL)
    if department_labels is None:
        department_labels = sorted(set(all_present_depts) | set(RULES.keys()))

    train_df, test_df, split_strategy = _split_train_val_and_test(
        clean, test_size=test_size, random_state=random_state
    )
    assert_disjoint_split(train_df, test_df)
    leakage_check = detect_train_test_leakage(train_df, test_df)

    model = build_routing_pipeline(random_state=random_state)
    model.fit(train_df["complaint_text"], train_df["label"])

    pred_df = _evaluate_model_predictions(
        model, test_df, threshold=threshold, margin_threshold=margin_threshold
    )

    per_dept_ml, dept_cm_ml, full_cm_ml = compute_department_metrics_and_confusion(
        pred_df, department_labels=department_labels, pred_col="predicted_department"
    )
    per_dept_hybrid, dept_cm_hybrid, _ = compute_department_metrics_and_confusion(
        pred_df, department_labels=department_labels, pred_col="hybrid_effective_prediction"
    )

    misclassified_ml = extract_misclassified_complaints(pred_df, pred_col="predicted_department")
    misclassified_hybrid = extract_misclassified_complaints(pred_df, pred_col="hybrid_effective_prediction")

    error_category_counts = {
        cat: int((misclassified_ml["error_category"] == cat).sum())
        for cat in ERROR_CATEGORIES
        if int((misclassified_ml["error_category"] == cat).sum()) > 0
    }
    error_by_language = (
        {str(k): int(v) for k, v in misclassified_ml["language"].value_counts().items()}
        if not misclassified_ml.empty and misclassified_ml["language"].ne("").any()
        else {}
    )
    lang_comparison = compare_hindi_vs_english(
        pred_df, department_labels=department_labels, pred_col="predicted_department"
    )

    eval_timestamp = evaluated_at_utc or datetime.now(timezone.utc).isoformat()
    observed_total = int(len(pred_df))
    observed_wrong = int(len(misclassified_ml))
    observed_correct = observed_total - observed_wrong

    hypothesized_explanations = [
        {
            "hypothesis": "Small training sample per class limits linear decision boundaries.",
            "evidence_status": "consistent_with_data_not_causally_isolated",
            "supporting_observation": f"Training split contains {len(train_df)} rows across {clean['label'].nunique()} labels.",
        },
        {
            "hypothesis": "Word-level TF-IDF lacks cross-script transfer between Devanagari Hindi, Hinglish, and English.",
            "evidence_status": "hypothesized_requires_ablation",
            "supporting_observation": "Default TfidfVectorizer uses word n-grams without cross-lingual embeddings or Devanagari rule phrases.",
        },
        {
            "hypothesis": "Absence of Devanagari phrases in RULES prevents rule-based support on Hindi complaints.",
            "evidence_status": "observable_configuration_gap",
            "supporting_observation": "Configured RULES contain English and Romanized Hindi terms only.",
        },
    ]

    report_json = {
        "analysis": "model_error_analysis",
        "data_classification": "synthetic_only",
        "warning": (
            "Exploratory error analysis on synthetic data only. Measured errors describe this "
            "held-out split only; hypothesized causes require controlled ablations on larger data."
        ),
        "evaluation_date_utc": eval_timestamp,
        "app_version": APP_VERSION,
        "dataset_identity": {
            "dataset_file": dataset_name,
            "dataset_sha256": _file_sha256(dataset_path),
            "total_records": int(len(df)),
            "valid_records_evaluated": int(len(clean)),
            "excluded_invalid_records": int(len(df) - len(clean)),
        },
        "dataset_validation": audit_summary,
        "split_and_leakage_safeguards": {
            "split_strategy": split_strategy,
            "random_state": int(random_state),
            "test_size": test_size,
            "train_rows": int(len(train_df)),
            "locked_test_rows": int(len(test_df)),
            "leakage_check": leakage_check,
        },
        "department_labels": department_labels,
        "measured_summary": {
            "test_rows": observed_total,
            "ml_raw_correct": observed_correct,
            "ml_raw_misclassified": observed_wrong,
            "ml_raw_accuracy": float(observed_correct / observed_total) if observed_total else 0.0,
            "hybrid_effective_escalated_to_review": int(pred_df["hybrid_review_required"].sum()),
            "hybrid_effective_misclassified_including_escalations": int(len(misclassified_hybrid)),
            "error_category_counts_ml_raw": error_category_counts,
            "misclassified_by_language_ml_raw": error_by_language,
        },
        "per_department_metrics": {
            "ml_raw": per_dept_ml,
            "hybrid_effective": per_dept_hybrid,
        },
        "confusion_matrices": {
            "department_only_ml_raw": dept_cm_ml.to_dict(orient="records"),
            "full_outcome_ml_raw": full_cm_ml.to_dict(orient="records"),
            "department_only_hybrid_effective": dept_cm_hybrid.to_dict(orient="records"),
        },
        "hindi_vs_english_comparison": lang_comparison,
        "misclassified_complaints": misclassified_ml.to_dict(orient="records"),
        "hypothesized_explanations_not_established": hypothesized_explanations,
        "environment": {
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
    }

    return {
        "train_df": train_df,
        "test_df": test_df,
        "pred_df": pred_df,
        "per_dept_ml_df": pd.DataFrame(per_dept_ml),
        "dept_cm_ml_df": dept_cm_ml,
        "full_cm_ml_df": full_cm_ml,
        "misclassified_ml_df": misclassified_ml,
        "misclassified_hybrid_df": misclassified_hybrid,
        "report_json": report_json,
    }


def render_error_analysis_markdown(report_json: dict[str, Any]) -> str:
    """Render a readable Markdown error-analysis report separating facts from hypotheses."""
    ds = report_json["dataset_identity"]
    safeguards = report_json["split_and_leakage_safeguards"]
    ms = report_json["measured_summary"]
    lang_cmp = report_json["hindi_vs_english_comparison"]

    lines = [
        "# CivicAI Model Error Analysis Report (Synthetic-Data Results Only)",
        "",
        f"> **SYNTHETIC DATA NOTICE:** {report_json['warning']}",
        "",
        "## 1. Run, Split & Leakage Isolation",
        "",
        f"- **Application version:** `{report_json['app_version']}`",
        f"- **Evaluation date (UTC):** `{report_json['evaluation_date_utc']}`",
        f"- **Dataset:** `{ds['dataset_file']}` (`sha256={ds['dataset_sha256']}`, {ds['valid_records_evaluated']} valid / {ds['total_records']} total rows)",
        f"- **Split:** `{safeguards['split_strategy']}` (`random_state={safeguards['random_state']}`, train={safeguards['train_rows']}, locked_test={safeguards['locked_test_rows']})",
        f"- **Exact leakage check:** `has_exact_leakage={safeguards['leakage_check']['has_exact_leakage']}`",
        "",
        "## 2. Measured Overall & Per-Department Performance (ML Raw Predictions)",
        "",
        f"- **Test rows:** {ms['test_rows']} | **Correct:** {ms['ml_raw_correct']} | **Misclassified:** {ms['ml_raw_misclassified']} | **Accuracy:** {ms['ml_raw_accuracy']:.3f}",
        f"- **Hybrid effective escalations (`review_required=True`):** {ms['hybrid_effective_escalated_to_review']} / {ms['test_rows']}",
        "",
        "| Department | Precision | Recall | F1 | Support | Present in Test |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in report_json["per_department_metrics"]["ml_raw"]:
        lines.append(
            f"| `{row['department']}` | {row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['f1']:.3f} | {row['support']} | {row['present_in_test']} |"
        )

    lines.extend([
        "",
        "## 3. Department Classification Confusion Matrix (ML Raw)",
        "",
    ])
    depts = report_json["department_labels"]
    if depts:
        cm_lookup = {
            (r["actual_department"], r["predicted_department"]): r["count"]
            for r in report_json["confusion_matrices"]["department_only_ml_raw"]
        }
        lines.append("| Actual \\ Predicted | " + " | ".join(f"`{d}`" for d in depts) + " |")
        lines.append("|---|" + "|".join("---:" for _ in depts) + "|")
        for actual_d in depts:
            counts = " | ".join(str(cm_lookup.get((actual_d, pred_d), 0)) for pred_d in depts)
            lines.append(f"| `{actual_d}` | {counts} |")
    lines.append("")

    lines.extend([
        "## 4. Analytical Error Categories (Observable Only)",
        "",
    ])
    if ms["error_category_counts_ml_raw"]:
        lines.append("| Error Category | Count |")
        lines.append("|---|---:|")
        for cat, cnt in ms["error_category_counts_ml_raw"].items():
            lines.append(f"| `{cat}` | {cnt} |")
    else:
        lines.append("No misclassifications observed in this split.")
    lines.append("")

    lines.extend([
        "## 5. Hindi vs. English Comparison",
        "",
        f"- **Available:** `{lang_cmp['available']}` — {lang_cmp['reason']}",
    ])
    if lang_cmp["available"]:
        if lang_cmp.get("small_sample_warning"):
            lines.append("- **Sample-size warning:** Fewer than 10 rows in at least one language group; differences are descriptive only.")
        lines.append("")
        lines.append("| Language | Rows | Dept Rows | Accuracy | Dept Accuracy | Misclassified | Rule Match Rate |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for lang_name, stats in lang_cmp["languages"].items():
            dept_acc = f"{stats['department_accuracy']:.3f}" if stats["department_accuracy"] is not None else "N/A"
            lines.append(
                f"| {lang_name} | {stats['rows']} | {stats['department_rows']} | "
                f"{stats['accuracy']:.3f} | {dept_acc} | {stats['misclassified_count']} | {stats['rule_matched_rate']:.3f} |"
            )
    lines.append("")

    lines.extend([
        "## 6. Misclassified Complaints (ML Raw)",
        "",
    ])
    if report_json["misclassified_complaints"]:
        lines.append("| Complaint ID | Actual | Predicted | Score (Uncalibrated) | Language | Error Category |")
        lines.append("|---|---|---|---:|---|---|")
        for item in report_json["misclassified_complaints"]:
            lines.append(
                f"| `{item['complaint_id']}` | `{item['actual_department']}` | "
                f"`{item['predicted_department']}` | {item['prediction_score']:.3f} | "
                f"{item['language'] or 'N/A'} | `{item['error_category']}` |"
            )
    else:
        lines.append("No misclassified complaints.")
    lines.append("")

    lines.extend([
        "## 7. Hypothesized Explanations (Not Established by This Split Alone)",
        "",
    ])
    for hyp in report_json["hypothesized_explanations_not_established"]:
        lines.append(
            f"- **{hyp['hypothesis']}** (`{hyp['evidence_status']}`) — {hyp['supporting_observation']}"
        )
    lines.append("")
    return "\n".join(lines)


def _allocate_run_dir(runs_dir: Path, timestamp_utc: str) -> Path:
    compact = timestamp_utc.replace("-", "").replace(":", "").split(".")[0].split("+")[0].rstrip("Z") + "Z"
    base = f"{compact}_{APP_VERSION}"
    candidate = runs_dir / base
    suffix = 2
    while candidate.exists():
        candidate = runs_dir / f"{base}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def save_error_analysis_outputs(
    results: dict[str, Any],
    out_dir: Path = OUT_DIR,
) -> Path:
    """Save immutable timestamped error-analysis artifacts without overwriting prior runs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report_json = results["report_json"]
    run_dir = _allocate_run_dir(out_dir / "error_analysis_runs", report_json["evaluation_date_utc"])
    report_md = render_error_analysis_markdown(report_json)

    for target_dir in (run_dir, out_dir):
        results["per_dept_ml_df"].to_csv(target_dir / "error_analysis_per_department.csv", index=False)
        results["dept_cm_ml_df"].to_csv(target_dir / "error_analysis_department_confusion_matrix.csv", index=False)
        results["full_cm_ml_df"].to_csv(target_dir / "error_analysis_full_confusion_matrix.csv", index=False)
        results["misclassified_ml_df"].to_csv(target_dir / "misclassified_complaints.csv", index=False)
        (target_dir / "error_analysis_report.json").write_text(
            json.dumps(report_json, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (target_dir / "error_analysis_report.md").write_text(report_md, encoding="utf-8")

    return run_dir


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    results = run_error_analysis(df, dataset_name=DATA_PATH.name, dataset_path=DATA_PATH)
    run_dir = save_error_analysis_outputs(results, out_dir=OUT_DIR)

    ms = results["report_json"]["measured_summary"]
    print(
        f"Test rows: {ms['test_rows']} | ML raw misclassified: {ms['ml_raw_misclassified']} | "
        f"Accuracy: {ms['ml_raw_accuracy']:.3f}"
    )
    print("\nPer-department metrics (ML raw, synthetic data only):")
    print(results["per_dept_ml_df"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nMisclassified complaints:")
    cols = ["complaint_id", "actual_department", "predicted_department", "prediction_score", "language", "error_category"]
    print(results["misclassified_ml_df"][cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nSaved immutable error-analysis run to: {run_dir}")


if __name__ == "__main__":
    main()
