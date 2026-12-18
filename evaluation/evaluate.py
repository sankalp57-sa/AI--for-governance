"""Compare rules-only, ML-only, and hybrid routing on held-out and CV splits.

This is an exploratory evaluation for a small synthetic dataset, not a real-world
performance estimate. Held-out test splits are never used to fit or tune models.
"""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
from typing import Any

import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from evaluation.audit_dataset import audit_dataframe  # noqa: E402
from routing import APP_VERSION  # noqa: E402
from routing.engine import (  # noqa: E402
    build_routing_pipeline,
    prepare_training_dataframe,
    route_complaint,
    rule_candidates,
)

DATA_PATH = ROOT / "data" / "synthetic_grievance_dataset_v0_7.csv"
OUT_DIR = ROOT / "evaluation" / "results"
RANDOM_STATE = 42
TEST_SIZE = 0.25
HYBRID_THRESHOLD = 0.55
HYBRID_MARGIN_THRESHOLD = 0.10
HUMAN_REVIEW_LABEL = "needs_review"

APPROACHES = [
    (
        "rules_only",
        "rules_prediction",
        "rules_review_required",
        "Predicts a department only when exactly one rule group matches; otherwise routes to needs_review.",
    ),
    (
        "ml_only",
        "ml_prediction",
        "ml_review_required",
        "Unthresholded ML argmax baseline; review_rate is 0 by definition.",
    ),
    (
        "hybrid_raw",
        "hybrid_prediction",
        "hybrid_review_required",
        "Evaluates raw ML suggested_label alongside hybrid review_required flags.",
    ),
    (
        "hybrid_effective",
        "hybrid_effective_prediction",
        "hybrid_review_required",
        "Policy-effective hybrid output: escalates review_required=True items to needs_review.",
    ),
]


def rules_prediction(text: str) -> tuple[str, bool, str]:
    """Predict only when rules identify exactly one category; otherwise review."""
    hits = rule_candidates(text)
    if len(hits) == 1:
        return next(iter(hits)), False, "one_rule_category_matched"
    if len(hits) > 1:
        return HUMAN_REVIEW_LABEL, True, "multiple_rule_categories_matched"
    return HUMAN_REVIEW_LABEL, True, "no_rule_match"


def _normalize_for_leakage(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )


def detect_train_test_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    near_dup_threshold: float = 0.85,
) -> dict[str, Any]:
    """Detect index, ID, exact normalized text, and near-duplicate cross-split overlap."""
    index_overlap = len(set(train_df.index) & set(test_df.index))

    id_overlap = 0
    if "complaint_id" in train_df.columns and "complaint_id" in test_df.columns:
        train_ids = {str(v).strip() for v in train_df["complaint_id"].dropna() if str(v).strip()}
        test_ids = {str(v).strip() for v in test_df["complaint_id"].dropna() if str(v).strip()}
        id_overlap = len(train_ids & test_ids)

    train_norm = _normalize_for_leakage(train_df["complaint_text"])
    test_norm = _normalize_for_leakage(test_df["complaint_text"])
    exact_text_overlap = sorted(
        (set(train_norm) & set(test_norm)) - {""}
    )

    near_pairs: list[dict[str, Any]] = []
    train_nonempty = train_norm[train_norm != ""].reset_index(drop=True)
    test_nonempty = test_norm[test_norm != ""].reset_index(drop=True)
    if len(train_nonempty) > 0 and len(test_nonempty) > 0:
        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=1)
        matrix = vectorizer.fit_transform(train_nonempty.tolist() + test_nonempty.tolist())
        sims = cosine_similarity(matrix[: len(train_nonempty)], matrix[len(train_nonempty) :])
        for i in range(len(train_nonempty)):
            for j in range(len(test_nonempty)):
                if train_nonempty.iloc[i] == test_nonempty.iloc[j]:
                    continue
                sim = float(sims[i, j])
                if sim >= near_dup_threshold:
                    near_pairs.append({
                        "train_text": train_nonempty.iloc[i],
                        "test_text": test_nonempty.iloc[j],
                        "similarity": sim,
                    })

    has_exact_leakage = bool(index_overlap > 0 or id_overlap > 0 or exact_text_overlap)
    return {
        "has_exact_leakage": has_exact_leakage,
        "index_overlap_count": int(index_overlap),
        "complaint_id_overlap_count": int(id_overlap),
        "exact_normalized_text_overlap_count": int(len(exact_text_overlap)),
        "exact_normalized_text_overlaps": exact_text_overlap,
        "near_duplicate_threshold": near_dup_threshold,
        "near_duplicate_cross_split_pairs": int(len(near_pairs)),
        "near_duplicate_examples": near_pairs[:10],
    }


def assert_disjoint_split(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Ensure train and test DataFrames never share row indices or complaint IDs."""
    index_overlap = set(train_df.index) & set(test_df.index)
    if index_overlap:
        raise ValueError(
            f"Train and test splits share {len(index_overlap)} row index(es); refusing to fit on overlapping data."
        )
    if "complaint_id" in train_df.columns and "complaint_id" in test_df.columns:
        train_ids = {str(v).strip() for v in train_df["complaint_id"].dropna() if str(v).strip()}
        test_ids = {str(v).strip() for v in test_df["complaint_id"].dropna() if str(v).strip()}
        id_overlap = train_ids & test_ids
        if id_overlap:
            raise ValueError(
                f"Train and test splits share {len(id_overlap)} complaint_id value(s); refusing to fit on overlapping data."
            )


def evaluate_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
    threshold: float = HYBRID_THRESHOLD,
    margin_threshold: float = HYBRID_MARGIN_THRESHOLD,
) -> pd.DataFrame:
    """Fit preprocessing and classifier on train_df only and evaluate all policies on test_df."""
    assert_disjoint_split(train_df, test_df)
    model = build_routing_pipeline(random_state=random_state)
    model.fit(train_df["complaint_text"], train_df["label"])

    records = []
    for _, row in test_df.iterrows():
        text = row["complaint_text"]
        actual = row["label"]
        ml_pred = str(model.predict([text])[0])
        rule_pred, rule_review, rule_reason = rules_prediction(text)
        hybrid = route_complaint(
            model, text, threshold=threshold, margin_threshold=margin_threshold
        )
        hybrid_raw_pred = str(hybrid.get("suggested_label") or HUMAN_REVIEW_LABEL)
        hybrid_review = bool(hybrid.get("review_required", True))
        hybrid_effective_pred = HUMAN_REVIEW_LABEL if hybrid_review else hybrid_raw_pred
        records.append({
            "complaint_id": row.get("complaint_id", ""),
            "complaint_text": text,
            "language_group": row.get("language_group", ""),
            "actual_label": actual,
            "rules_prediction": rule_pred,
            "rules_review_required": rule_review,
            "rules_reason": rule_reason,
            "ml_prediction": ml_pred,
            "ml_review_required": False,
            "hybrid_prediction": hybrid_raw_pred,
            "hybrid_effective_prediction": hybrid_effective_pred,
            "hybrid_review_required": hybrid_review,
            "hybrid_reason_codes": ";".join(hybrid.get("reason_codes", [])),
            "hybrid_top_score_not_calibrated": hybrid.get("score"),
        })
    return pd.DataFrame(records)


def compute_approach_metrics(
    pred_df: pd.DataFrame,
    approach: str,
    pred_col: str,
    review_col: str,
    all_labels: list[str],
    department_labels: list[str],
    note: str,
) -> dict[str, Any]:
    """Compute separated overall, department-only, selective, and human-review metrics."""
    y_true = pred_df["actual_label"]
    y_pred = pred_df[pred_col]
    review_mask = pred_df[review_col].astype(bool)
    auto_mask = ~review_mask

    auto_routed_count = int(auto_mask.sum())
    selective_acc = (
        float(accuracy_score(y_true[auto_mask], y_pred[auto_mask]))
        if auto_routed_count > 0
        else None
    )

    is_needs_review = y_true == HUMAN_REVIEW_LABEL
    is_department = ~is_needs_review
    dept_auto_mask = is_department & auto_mask

    department_accuracy_including_escalations = (
        float(accuracy_score(y_true[is_department], y_pred[is_department]))
        if int(is_department.sum()) > 0
        else None
    )
    department_accuracy_when_auto_routed = (
        float(accuracy_score(y_true[dept_auto_mask], y_pred[dept_auto_mask]))
        if int(dept_auto_mask.sum()) > 0
        else None
    )
    needs_review_recall = (
        float(review_mask[is_needs_review].mean())
        if int(is_needs_review.sum()) > 0
        else None
    )
    review_precision = (
        float(is_needs_review[review_mask].mean())
        if int(review_mask.sum()) > 0
        else None
    )
    dept_escalation_rate = (
        float(review_mask[is_department].mean())
        if int(is_department.sum()) > 0
        else None
    )

    dept_kwargs = {
        "labels": department_labels,
        "average": "macro",
        "zero_division": 0,
    }
    return {
        "approach": approach,
        "test_rows": int(len(pred_df)),
        "overall_accuracy": float(accuracy_score(y_true, y_pred)),
        "department_accuracy_including_escalations": department_accuracy_including_escalations,
        "department_accuracy_when_auto_routed": department_accuracy_when_auto_routed,
        "department_macro_f1": float(f1_score(y_true, y_pred, **dept_kwargs)) if department_labels else 0.0,
        "department_macro_precision": float(precision_score(y_true, y_pred, **dept_kwargs)) if department_labels else 0.0,
        "department_macro_recall": float(recall_score(y_true, y_pred, **dept_kwargs)) if department_labels else 0.0,
        "auto_routed_count": auto_routed_count,
        "auto_routed_rate": float(auto_mask.mean()),
        "selective_accuracy_on_auto_routed": selective_acc,
        "review_count": int(review_mask.sum()),
        "review_rate": float(review_mask.mean()),
        "needs_review_recall": needs_review_recall,
        "review_precision": review_precision,
        "department_escalation_rate": dept_escalation_rate,
        "note": note,
    }


def compute_language_group_metrics(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Break down accuracy and review rate by language_group when present."""
    cols = ["approach", "language_group", "rows", "overall_accuracy", "auto_routed_count", "review_rate"]
    if "language_group" not in pred_df.columns:
        return pd.DataFrame(columns=cols)
    valid_groups = pred_df["language_group"].fillna("").astype(str).str.strip()
    if valid_groups.eq("").all():
        return pd.DataFrame(columns=cols)
    working = pred_df.assign(language_group=valid_groups)
    rows = []
    for approach, pred_col, review_col, _ in APPROACHES:
        for group_name, group_df in working[working["language_group"] != ""].groupby("language_group", sort=True):
            review_mask = group_df[review_col].astype(bool)
            rows.append({
                "approach": approach,
                "language_group": group_name,
                "rows": int(len(group_df)),
                "overall_accuracy": float(accuracy_score(group_df["actual_label"], group_df[pred_col])),
                "auto_routed_count": int((~review_mask).sum()),
                "review_rate": float(review_mask.mean()),
            })
    return pd.DataFrame(rows)


def run_cross_validation(
    clean_df: pd.DataFrame,
    all_labels: list[str],
    department_labels: list[str],
    random_state: int = RANDOM_STATE,
    threshold: float = HYBRID_THRESHOLD,
    margin_threshold: float = HYBRID_MARGIN_THRESHOLD,
    max_splits: int = 4,
) -> tuple[pd.DataFrame, int]:
    """Run stratified k-fold out-of-fold evaluation for split-variance diagnostics."""
    norm_groups = _normalize_for_leakage(clean_df["complaint_text"])
    has_duplicate_texts = bool(norm_groups.duplicated().any())
    min_class_count = int(clean_df["label"].value_counts().min())
    if has_duplicate_texts:
        n_splits = min(max_splits, min_class_count, int(norm_groups.nunique()))
        if n_splits < 2:
            return pd.DataFrame(), 0
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = splitter.split(clean_df["complaint_text"], clean_df["label"], groups=norm_groups)
    else:
        n_splits = min(max_splits, min_class_count)
        if n_splits < 2:
            return pd.DataFrame(), 0
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = splitter.split(clean_df["complaint_text"], clean_df["label"])

    oof_frames = []
    for train_idx, test_idx in splits:
        oof_frames.append(
            evaluate_split(
                clean_df.iloc[train_idx],
                clean_df.iloc[test_idx],
                random_state=random_state,
                threshold=threshold,
                margin_threshold=margin_threshold,
            )
        )
    oof_df = pd.concat(oof_frames, ignore_index=True)
    cv_rows = [
        compute_approach_metrics(
            oof_df,
            approach=approach,
            pred_col=pred_col,
            review_col=review_col,
            all_labels=all_labels,
            department_labels=department_labels,
            note=f"{n_splits}-fold stratified out-of-fold diagnostic only; not tuned on test folds.",
        )
        for approach, pred_col, review_col, _ in APPROACHES
    ]
    return pd.DataFrame(cv_rows), n_splits


def _model_config_summary(
    random_state: int,
    threshold: float,
    margin_threshold: float,
) -> dict[str, Any]:
    pipeline = build_routing_pipeline(random_state=random_state)
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    return {
        "pipeline": "TfidfVectorizer + LogisticRegression",
        "tfidf_ngram_range": list(tfidf.ngram_range),
        "tfidf_sublinear_tf": bool(tfidf.sublinear_tf),
        "logreg_max_iter": int(clf.max_iter),
        "logreg_class_weight": clf.class_weight,
        "logreg_random_state": int(clf.random_state),
        "hybrid_threshold": float(threshold),
        "hybrid_margin_threshold": float(margin_threshold),
    }


def _file_sha256(path: Path | None) -> str:
    if path is None or not path.exists():
        return "in_memory"
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_dataset(
    df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
    test_size: float = TEST_SIZE,
    threshold: float = HYBRID_THRESHOLD,
    margin_threshold: float = HYBRID_MARGIN_THRESHOLD,
    dataset_name: str = DATA_PATH.name,
    dataset_path: Path | None = None,
    evaluated_at_utc: str | None = None,
) -> dict[str, Any]:
    """Run dataset validation, leakage checks, held-out comparison, and CV diagnostics."""
    audit_summary, _, _, _ = audit_dataframe(df, dataset_file=dataset_name)
    clean = prepare_training_dataframe(df)
    excluded_invalid_records = int(len(df) - len(clean))

    all_labels = sorted(clean["label"].unique().tolist())
    department_labels = [label for label in all_labels if label != HUMAN_REVIEW_LABEL]

    indices = list(clean.index)
    norm_groups = _normalize_for_leakage(clean["complaint_text"])
    has_duplicate_texts = bool(norm_groups.duplicated().any())
    min_count = int(clean["label"].value_counts().min())
    expected_test_count = (
        int(round(len(clean) * test_size))
        if isinstance(test_size, float)
        else int(test_size)
    )
    if has_duplicate_texts and norm_groups.nunique() >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_pos, test_pos = next(splitter.split(indices, clean["label"], groups=norm_groups))
        train_idx = [indices[i] for i in train_pos]
        test_idx = [indices[i] for i in test_pos]
        split_strategy = "group_shuffle_duplicate_safe"
    else:
        can_stratify = min_count >= 2 and expected_test_count >= len(all_labels)
        split_strategy = "stratified" if can_stratify else "unstratified_fallback"
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=random_state,
            stratify=clean["label"] if can_stratify else None,
        )
    train_df, test_df = clean.loc[train_idx], clean.loc[test_idx]
    leakage_check = detect_train_test_leakage(train_df, test_df)

    pred_df = evaluate_split(
        train_df,
        test_df,
        random_state=random_state,
        threshold=threshold,
        margin_threshold=margin_threshold,
    )

    metrics_rows = []
    reports = {}
    department_reports = {}
    cm_rows = []
    department_cm_rows = []
    for approach, pred_col, review_col, note in APPROACHES:
        metrics_rows.append(
            compute_approach_metrics(
                pred_df,
                approach=approach,
                pred_col=pred_col,
                review_col=review_col,
                all_labels=all_labels,
                department_labels=department_labels,
                note=note,
            )
        )
        reports[approach] = classification_report(
            pred_df["actual_label"].tolist(),
            pred_df[pred_col].tolist(),
            labels=all_labels,
            output_dict=True,
            zero_division=0,
        )
        department_reports[approach] = classification_report(
            pred_df["actual_label"].tolist(),
            pred_df[pred_col].tolist(),
            labels=department_labels,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(pred_df["actual_label"], pred_df[pred_col], labels=all_labels)
        for i, actual_label in enumerate(all_labels):
            for j, predicted_label in enumerate(all_labels):
                cm_rows.append({
                    "approach": approach,
                    "actual_label": actual_label,
                    "predicted_label": predicted_label,
                    "count": int(cm[i, j]),
                })
        if department_labels:
            dept_cm = confusion_matrix(pred_df["actual_label"], pred_df[pred_col], labels=department_labels)
            for i, actual_label in enumerate(department_labels):
                for j, predicted_label in enumerate(department_labels):
                    department_cm_rows.append({
                        "approach": approach,
                        "actual_label": actual_label,
                        "predicted_label": predicted_label,
                        "count": int(dept_cm[i, j]),
                    })

    lang_df = compute_language_group_metrics(pred_df)
    cv_df, cv_folds = run_cross_validation(
        clean,
        all_labels=all_labels,
        department_labels=department_labels,
        random_state=random_state,
        threshold=threshold,
        margin_threshold=margin_threshold,
    )

    lang_split = {}
    if "language_group" in clean.columns:
        lang_split = {
            "train": {str(k): int(v) for k, v in train_df["language_group"].value_counts(dropna=False).items()},
            "test": {str(k): int(v) for k, v in test_df["language_group"].value_counts(dropna=False).items()},
        }

    eval_timestamp = evaluated_at_utc or datetime.now(timezone.utc).isoformat()
    scoring_policy = {
        "human_review_label": HUMAN_REVIEW_LABEL,
        "department_labels": department_labels,
        "rules_only_abstention": (
            "Maps 0 or >1 matched rule categories to needs_review (review_required=True); "
            "exactly 1 matched category yields an auto-routed department."
        ),
        "ml_only_baseline": "Always emits argmax predicted label with review_required=False (no abstention).",
        "hybrid_raw_vs_effective": (
            "hybrid_raw scores the underlying suggested_label even when review_required=True; "
            "hybrid_effective maps review_required=True predictions to needs_review so abstentions "
            "are distinguished from auto-routed department assignments."
        ),
        "department_macro_metrics": (
            "department_macro_f1/precision/recall average strictly over department_labels (excluding needs_review). "
            "Abstaining on a department complaint lowers department recall; correctly escalating a needs_review "
            "complaint is measured by needs_review_recall, review_precision, and department_escalation_rate."
        ),
    }

    metrics_df = pd.DataFrame(metrics_rows)
    cm_df = pd.DataFrame(cm_rows)
    dept_cm_df = pd.DataFrame(department_cm_rows)
    model_config = _model_config_summary(random_state, threshold, margin_threshold)
    dataset_identity = {
        "dataset_file": dataset_name,
        "dataset_sha256": _file_sha256(dataset_path),
        "total_records": int(len(df)),
        "valid_records_evaluated": int(len(clean)),
        "excluded_invalid_records": excluded_invalid_records,
    }
    split_config = {
        "strategy": split_strategy,
        "random_state": int(random_state),
        "test_size": test_size,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "language_group_split_counts": lang_split,
    }

    report_json = {
        "data_classification": "synthetic_only",
        "warning": (
            "Synthetic-data exploratory evaluation only. Results do not represent real-world "
            "municipal accuracy, calibration, fairness, or production readiness."
        ),
        "evaluation_date_utc": eval_timestamp,
        "app_version": APP_VERSION,
        "dataset_identity": dataset_identity,
        "dataset_validation": audit_summary,
        "split_config": split_config,
        "leakage_check": leakage_check,
        "model_config": model_config,
        "scoring_policy": scoring_policy,
        "heldout_comparison": metrics_df.to_dict(orient="records"),
        "per_class_reports": {
            "department_only": department_reports,
            "all_outcomes_including_needs_review": reports,
        },
        "confusion_matrices": {
            "department_only": department_cm_rows,
            "all_outcomes_including_needs_review": cm_rows,
        },
        "language_group_breakdown": lang_df.to_dict(orient="records"),
        "cross_validation": {
            "cv_folds": int(cv_folds),
            "metrics": cv_df.to_dict(orient="records") if not cv_df.empty else [],
        },
        "environment": {
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
    }

    return {
        "clean_df": clean,
        "train_df": train_df,
        "test_df": test_df,
        "pred_df": pred_df,
        "metrics_df": metrics_df,
        "reports": reports,
        "department_reports": department_reports,
        "cm_df": cm_df,
        "department_cm_df": dept_cm_df,
        "lang_df": lang_df,
        "cv_df": cv_df,
        "cv_folds": cv_folds,
        "language_group_split_counts": lang_split,
        "audit_summary": audit_summary,
        "leakage_check": leakage_check,
        "report_json": report_json,
    }


def _fmt_metric(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "N/A"
    if isinstance(val, float):
        return f"{val:.3f}"
    return str(val)


def render_markdown_report(report_json: dict[str, Any]) -> str:
    """Render a readable Markdown evaluation report labeled as synthetic-data results."""
    ds = report_json["dataset_identity"]
    val = report_json["dataset_validation"]
    split = report_json["split_config"]
    leak = report_json["leakage_check"]
    cfg = report_json["model_config"]
    pol = report_json["scoring_policy"]

    lines = [
        "# CivicAI Evaluation Report (Synthetic-Data Results Only)",
        "",
        f"> **SYNTHETIC DATA NOTICE:** {report_json['warning']}",
        "",
        "## Run & Dataset Identity",
        "",
        f"- **Data classification:** `{report_json['data_classification']}`",
        f"- **Application version:** `{report_json['app_version']}`",
        f"- **Evaluation date (UTC):** `{report_json['evaluation_date_utc']}`",
        f"- **Dataset file:** `{ds['dataset_file']}`",
        f"- **Dataset SHA-256:** `{ds['dataset_sha256']}`",
        f"- **Records:** {ds['total_records']} total ({ds['valid_records_evaluated']} valid evaluated, {ds['excluded_invalid_records']} excluded invalid)",
        "",
        "## Dataset Validation & Leakage Check",
        "",
        f"- **Empty complaint text rows:** {val['empty_complaint_text_rows']}",
        f"- **Empty label rows:** {val['empty_label_rows']}",
        f"- **Exact normalized duplicate text groups:** {val['duplicate_normalized_text_groups']}",
        f"- **Conflicting label text groups:** {val['conflicting_label_text_groups']}",
        f"- **Near-duplicate pairs (>= {val['near_duplicate_threshold']}):** {val['near_duplicate_candidate_pairs']}",
        f"- **Class distribution:** {', '.join(f'`{k}`={v}' for k, v in val['label_counts'].items())}",
        f"- **Split strategy:** `{split['strategy']}` (`random_state={split['random_state']}`, `test_size={split['test_size']}`, train={split['train_rows']}, test={split['test_rows']})",
        f"- **Train/test index overlap:** {leak['index_overlap_count']} | **ID overlap:** {leak['complaint_id_overlap_count']} | **Exact text overlap:** {leak['exact_normalized_text_overlap_count']} | **Cross-split near-duplicates (>= {leak['near_duplicate_threshold']}):** {leak['near_duplicate_cross_split_pairs']}",
        "",
        "## Model Configuration & Human-Review Scoring Policy",
        "",
        f"- **Pipeline:** `{cfg['pipeline']}` (`ngram_range={tuple(cfg['tfidf_ngram_range'])}`, `sublinear_tf={cfg['tfidf_sublinear_tf']}`, `max_iter={cfg['logreg_max_iter']}`, `class_weight={cfg['logreg_class_weight']}`, `random_state={cfg['logreg_random_state']}`)",
        f"- **Hybrid review thresholds:** `threshold={cfg['hybrid_threshold']}`, `margin_threshold={cfg['hybrid_margin_threshold']}`",
        f"- **Department labels (5):** {', '.join(f'`{lbl}`' for lbl in pol['department_labels'])}",
        f"- **Human-review / abstention label:** `{pol['human_review_label']}` — {pol['department_macro_metrics']}",
        f"- **Hybrid raw vs. effective:** {pol['hybrid_raw_vs_effective']}",
        "",
        "## Held-Out Comparison (Synthetic Data Only)",
        "",
        "| Approach | Test Rows | Overall Acc | Dept Macro-F1 | Dept Prec | Dept Recall | Auto-Routed | Selective Acc | Review Rate | `needs_review` Recall | Dept Escalation Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report_json["heldout_comparison"]:
        lines.append(
            f"| `{row['approach']}` | {row['test_rows']} | {_fmt_metric(row['overall_accuracy'])} | "
            f"{_fmt_metric(row['department_macro_f1'])} | {_fmt_metric(row['department_macro_precision'])} | "
            f"{_fmt_metric(row['department_macro_recall'])} | {row['auto_routed_count']} | "
            f"{_fmt_metric(row['selective_accuracy_on_auto_routed'])} | {_fmt_metric(row['review_rate'])} | "
            f"{_fmt_metric(row['needs_review_recall'])} | {_fmt_metric(row['department_escalation_rate'])} |"
        )

    lines.extend([
        "",
        "## Per-Class Held-Out Metrics (Synthetic Data Only)",
        "",
    ])
    for approach_row in report_json["heldout_comparison"]:
        app = approach_row["approach"]
        report = report_json["per_class_reports"]["all_outcomes_including_needs_review"][app]
        lines.extend([
            f"### `{app}`",
            "",
            "| Label | Role | Precision | Recall | F1 | Support |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for lbl in pol["department_labels"] + [pol["human_review_label"]]:
            if lbl in report:
                role = "human_review" if lbl == pol["human_review_label"] else "department"
                m = report[lbl]
                lines.append(
                    f"| `{lbl}` | {role} | {_fmt_metric(m['precision'])} | "
                    f"{_fmt_metric(m['recall'])} | {_fmt_metric(m['f1-score'])} | {int(m['support'])} |"
                )
        lines.append("")

    if report_json["language_group_breakdown"]:
        lines.extend([
            "## Held-Out Language-Group Breakdown (Synthetic Data Only)",
            "",
            "| Approach | Language Group | Rows | Overall Acc | Auto-Routed | Review Rate |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for row in report_json["language_group_breakdown"]:
            lines.append(
                f"| `{row['approach']}` | {row['language_group']} | {row['rows']} | "
                f"{_fmt_metric(row['overall_accuracy'])} | {row['auto_routed_count']} | {_fmt_metric(row['review_rate'])} |"
            )
        lines.append("")

    cv_info = report_json["cross_validation"]
    if cv_info["metrics"]:
        lines.extend([
            f"## {cv_info['cv_folds']}-Fold Stratified Cross-Validation Diagnostics (Synthetic Data Only)",
            "",
            "| Approach | OOF Rows | Overall Acc | Dept Macro-F1 | Auto-Routed | Selective Acc | Review Rate | `needs_review` Recall |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in cv_info["metrics"]:
            lines.append(
                f"| `{row['approach']}` | {row['test_rows']} | {_fmt_metric(row['overall_accuracy'])} | "
                f"{_fmt_metric(row['department_macro_f1'])} | {row['auto_routed_count']} | "
                f"{_fmt_metric(row['selective_accuracy_on_auto_routed'])} | {_fmt_metric(row['review_rate'])} | "
                f"{_fmt_metric(row['needs_review_recall'])} |"
            )
        lines.append("")

    return "\n".join(lines)


def _archive_untracked_legacy_outputs(out_dir: Path, runs_dir: Path) -> None:
    """Preserve any existing top-level evaluation artifacts before writing a fresh latest view."""
    legacy_files = [
        f for f in out_dir.iterdir()
        if f.is_file() and f.name not in {"dataset_audit.json", "duplicate_text_rows_for_review.csv",
                                          "conflicting_label_rows_for_review.csv", "near_duplicate_candidates_for_review.csv"}
    ]
    if not legacy_files or (runs_dir.exists() and any(runs_dir.iterdir())):
        return
    archive_dir = runs_dir / "archived_prior_results"
    archive_dir.mkdir(parents=True, exist_ok=True)
    for f in legacy_files:
        shutil.copy2(f, archive_dir / f.name)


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


def save_evaluation_outputs(
    results: dict[str, Any],
    out_dir: Path = OUT_DIR,
) -> Path:
    """Save immutable timestamped run outputs without overwriting historical runs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = out_dir / "runs"
    _archive_untracked_legacy_outputs(out_dir, runs_dir)

    report_json = results["report_json"]
    run_dir = _allocate_run_dir(runs_dir, report_json["evaluation_date_utc"])
    report_md = render_markdown_report(report_json)

    metadata = {
        "app_version": report_json["app_version"],
        "evaluation_date_utc": report_json["evaluation_date_utc"],
        "dataset_file": report_json["dataset_identity"]["dataset_file"],
        "dataset_sha256": report_json["dataset_identity"]["dataset_sha256"],
        "dataset_rows": report_json["dataset_identity"]["valid_records_evaluated"],
        "train_rows": report_json["split_config"]["train_rows"],
        "test_rows": report_json["split_config"]["test_rows"],
        "random_state": report_json["split_config"]["random_state"],
        "test_size": report_json["split_config"]["test_size"],
        "hybrid_threshold": report_json["model_config"]["hybrid_threshold"],
        "hybrid_margin_threshold": report_json["model_config"]["hybrid_margin_threshold"],
        "cv_folds": report_json["cross_validation"]["cv_folds"],
        "language_group_split_counts": report_json["split_config"]["language_group_split_counts"],
        "python_version": report_json["environment"]["python_version"],
        "pandas_version": report_json["environment"]["pandas_version"],
        "scikit_learn_version": report_json["environment"]["scikit_learn_version"],
        "run_dir": str(run_dir),
        "warning": report_json["warning"],
    }

    for target_dir in (run_dir, out_dir):
        results["metrics_df"].to_csv(target_dir / "comparison_metrics.csv", index=False)
        results["pred_df"].to_csv(target_dir / "heldout_predictions.csv", index=False)
        (target_dir / "per_class_reports.json").write_text(json.dumps(results["reports"], indent=2), encoding="utf-8")
        results["cm_df"].to_csv(target_dir / "confusion_matrices.csv", index=False)
        results["department_cm_df"].to_csv(target_dir / "department_confusion_matrices.csv", index=False)
        results["lang_df"].to_csv(target_dir / "language_group_metrics.csv", index=False)
        results["cv_df"].to_csv(target_dir / "cv_metrics.csv", index=False)
        (target_dir / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        (target_dir / "evaluation_report.json").write_text(json.dumps(report_json, indent=2), encoding="utf-8")
        (target_dir / "evaluation_report.md").write_text(report_md, encoding="utf-8")

    return run_dir


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    results = evaluate_dataset(df, dataset_name=DATA_PATH.name, dataset_path=DATA_PATH)
    run_dir = save_evaluation_outputs(results, out_dir=OUT_DIR)

    clean_df = results["clean_df"]
    train_df = results["train_df"]
    test_df = results["test_df"]
    metrics_df = results["metrics_df"]
    lang_df = results["lang_df"]
    cv_df = results["cv_df"]

    print(f"Dataset rows: {len(clean_df)} | Train rows: {len(train_df)} | Held-out rows: {len(test_df)}")
    print("Label counts (full synthetic dataset):")
    print(clean_df["label"].value_counts().sort_index().to_string())
    print("\nHeld-out comparison metrics (synthetic data only):")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if not lang_df.empty:
        print("\nHeld-out language-group metrics:")
        print(lang_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if not cv_df.empty:
        print(f"\n{results['cv_folds']}-fold cross-validation metrics:")
        print(cv_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nSaved immutable run to: {run_dir}")
    print(f"Updated latest view in: {OUT_DIR}")
    print("Interpretation warning: these tiny synthetic holdout results are exploratory, not real-world evidence.")


if __name__ == "__main__":
    main()
