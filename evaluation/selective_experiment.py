"""Leakage-safe selective classification evaluation experiment for CivicAI.

Evaluates top Logistic Regression scores, top-two score margins, and rule
safeguards across multiple abstention thresholds using validation folds inside
the training partition only—never selecting thresholds on the locked test set.

Important: LogisticRegression.predict_proba scores are uncalibrated softmax
values on a small synthetic dataset, not calibrated real-world probabilities.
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
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold, train_test_split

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
    _normalize_for_leakage,
    assert_disjoint_split,
    detect_train_test_leakage,
    rules_prediction,
)
from routing import APP_VERSION  # noqa: E402
from routing.engine import (  # noqa: E402
    build_routing_pipeline,
    prepare_training_dataframe,
    route_complaint,
)

DEFAULT_CONFIDENCE_GRID = (0.15, 0.20, 0.25, 0.35, 0.45, 0.55)
DEFAULT_MARGIN_GRID = (0.00, 0.02, 0.05, 0.10)


def _split_train_val_and_test(
    clean_df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Create a reproducible, group-aware split keeping test_df strictly locked."""
    indices = list(clean_df.index)
    all_labels = sorted(clean_df["label"].unique().tolist())
    norm_groups = _normalize_for_leakage(clean_df["complaint_text"])
    has_duplicate_texts = bool(norm_groups.duplicated().any())
    min_count = int(clean_df["label"].value_counts().min())
    expected_test_count = (
        int(round(len(clean_df) * test_size))
        if isinstance(test_size, float)
        else int(test_size)
    )

    if has_duplicate_texts and norm_groups.nunique() >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_pos, test_pos = next(splitter.split(indices, clean_df["label"], groups=norm_groups))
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
            stratify=clean_df["label"] if can_stratify else None,
        )
    train_val_df = clean_df.loc[train_idx]
    test_df = clean_df.loc[test_idx]
    assert_disjoint_split(train_val_df, test_df)
    return train_val_df, test_df, split_strategy


def _score_and_margin_for_text(model: Any, text: str) -> dict[str, Any]:
    """Compute uncalibrated top score, second score, margin, and hybrid decision."""
    hybrid = route_complaint(model, text, threshold=0.0, margin_threshold=0.0)
    top_score = float(hybrid["score"]) if hybrid["score"] is not None else 0.0
    second_score = float(hybrid["second_score"]) if hybrid["second_score"] is not None else 0.0
    margin = top_score - second_score
    return {
        "suggested_label": hybrid["suggested_label"],
        "top_score": top_score,
        "second_label": hybrid["second_label"],
        "second_score": second_score,
        "score_margin": margin,
        "rule_candidates": hybrid["rule_candidates"],
    }


def _evaluate_policy_on_pairs(
    fold_models_and_rows: list[tuple[Any, pd.DataFrame]],
    policy: str,
    confidence_threshold: float,
    margin_threshold: float,
) -> pd.DataFrame:
    """Evaluate one selective policy across pre-fitted fold models and their validation rows."""
    records = []
    for model, eval_df in fold_models_and_rows:
        for _, row in eval_df.iterrows():
            text = row["complaint_text"]
            actual = row["label"]
            if policy == "hybrid_with_rules":
                out = route_complaint(
                    model,
                    text,
                    threshold=confidence_threshold,
                    margin_threshold=margin_threshold,
                )
                pred_label = str(out.get("suggested_label") or HUMAN_REVIEW_LABEL)
                review_required = bool(out.get("review_required", True))
                reason_codes = ";".join(out.get("reason_codes", []))
                top_score = float(out["score"]) if out["score"] is not None else 0.0
                second_score = float(out["second_score"]) if out["second_score"] is not None else 0.0
                score_margin = top_score - second_score
            elif policy == "ml_score_margin_only":
                scored = _score_and_margin_for_text(model, text)
                pred_label = str(scored["suggested_label"] or HUMAN_REVIEW_LABEL)
                top_score = scored["top_score"]
                score_margin = scored["score_margin"]
                reasons = []
                if scored["suggested_label"] is None:
                    reasons.append("empty_input")
                if top_score < confidence_threshold:
                    reasons.append("below_review_threshold")
                if score_margin < margin_threshold:
                    reasons.append("top_two_model_scores_close")
                if pred_label == HUMAN_REVIEW_LABEL:
                    reasons.append("model_predicted_needs_review")
                review_required = bool(reasons)
                reason_codes = ";".join(reasons) if reasons else "accepted_by_score_and_margin"
            elif policy == "rules_only":
                pred_label, review_required, reason_codes = rules_prediction(text)
                top_score = None
                score_margin = None
            else:
                raise ValueError(f"Unsupported selective policy: {policy}")

            records.append({
                "complaint_id": row.get("complaint_id", ""),
                "actual_label": actual,
                "predicted_label": pred_label,
                "review_required": review_required,
                "effective_prediction": HUMAN_REVIEW_LABEL if review_required else pred_label,
                "reason_codes": reason_codes,
                "top_score_not_calibrated": top_score,
                "score_margin_not_calibrated": score_margin,
            })
    return pd.DataFrame(records)


def compute_selective_metrics(
    pred_df: pd.DataFrame,
    department_labels: list[str],
    policy: str,
    confidence_threshold: float | None,
    margin_threshold: float | None,
) -> dict[str, Any]:
    """Compute coverage, human-review rate, accepted macro-F1, and wrong auto-route rate."""
    total_rows = int(len(pred_df))
    review_mask = pred_df["review_required"].astype(bool)
    accepted_mask = ~review_mask

    accepted_count = int(accepted_mask.sum())
    review_count = int(review_mask.sum())
    coverage = float(accepted_count / total_rows) if total_rows > 0 else 0.0
    review_rate = float(review_count / total_rows) if total_rows > 0 else 0.0

    if accepted_count > 0:
        acc_true = pred_df.loc[accepted_mask, "actual_label"]
        acc_pred = pred_df.loc[accepted_mask, "predicted_label"]
        present_labels = sorted(set(acc_true.tolist()) | set(acc_pred.tolist()))
        accepted_macro_f1 = float(
            f1_score(acc_true, acc_pred, labels=present_labels, average="macro", zero_division=0)
        )
        accepted_all_dept_macro_f1 = float(
            f1_score(acc_true, acc_pred, labels=department_labels, average="macro", zero_division=0)
        ) if department_labels else 0.0
        accepted_accuracy = float(accuracy_score(acc_true, acc_pred))
        incorrect_auto_count = int((acc_true != acc_pred).sum())
        incorrect_auto_rate = float(incorrect_auto_count / accepted_count)
        overall_incorrect_auto_rate = float(incorrect_auto_count / total_rows)
    else:
        accepted_macro_f1 = None
        accepted_all_dept_macro_f1 = None
        accepted_accuracy = None
        incorrect_auto_count = 0
        incorrect_auto_rate = None
        overall_incorrect_auto_rate = 0.0

    is_needs_review = pred_df["actual_label"] == HUMAN_REVIEW_LABEL
    needs_review_recall = (
        float(review_mask[is_needs_review].mean())
        if int(is_needs_review.sum()) > 0
        else None
    )

    return {
        "policy": policy,
        "confidence_threshold": confidence_threshold,
        "margin_threshold": margin_threshold,
        "total_rows": total_rows,
        "accepted_count": accepted_count,
        "automatic_routing_coverage": coverage,
        "review_count": review_count,
        "human_review_rate": review_rate,
        "accepted_accuracy": accepted_accuracy,
        "accepted_macro_f1": accepted_macro_f1,
        "accepted_all_departments_macro_f1": accepted_all_dept_macro_f1,
        "incorrect_auto_routed_count": incorrect_auto_count,
        "incorrect_automatic_routing_rate": incorrect_auto_rate,
        "overall_incorrect_auto_routing_rate": overall_incorrect_auto_rate,
        "needs_review_recall": needs_review_recall,
    }


def summarize_score_and_margin_distribution(oof_scores_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize uncalibrated top score and top-two margin on validation OOF predictions."""
    def _stats(series: pd.Series) -> dict[str, float] | None:
        if series.empty:
            return None
        return {
            "count": int(len(series)),
            "min": float(series.min()),
            "p25": float(series.quantile(0.25)),
            "median": float(series.median()),
            "mean": float(series.mean()),
            "p75": float(series.quantile(0.75)),
            "max": float(series.max()),
        }

    correct_mask = oof_scores_df["predicted_label"] == oof_scores_df["actual_label"]
    dept_mask = oof_scores_df["actual_label"] != HUMAN_REVIEW_LABEL
    return {
        "note": "Scores are uncalibrated Logistic Regression softmax probabilities from validation folds only.",
        "all_validation_rows": {
            "top_score": _stats(oof_scores_df["top_score_not_calibrated"]),
            "score_margin": _stats(oof_scores_df["score_margin_not_calibrated"]),
        },
        "correct_ml_predictions": {
            "top_score": _stats(oof_scores_df.loc[correct_mask, "top_score_not_calibrated"]),
            "score_margin": _stats(oof_scores_df.loc[correct_mask, "score_margin_not_calibrated"]),
        },
        "incorrect_ml_predictions": {
            "top_score": _stats(oof_scores_df.loc[~correct_mask, "top_score_not_calibrated"]),
            "score_margin": _stats(oof_scores_df.loc[~correct_mask, "score_margin_not_calibrated"]),
        },
        "true_department_rows": {
            "top_score": _stats(oof_scores_df.loc[dept_mask, "top_score_not_calibrated"]),
            "score_margin": _stats(oof_scores_df.loc[dept_mask, "score_margin_not_calibrated"]),
        },
        "true_needs_review_rows": {
            "top_score": _stats(oof_scores_df.loc[~dept_mask, "top_score_not_calibrated"]),
            "score_margin": _stats(oof_scores_df.loc[~dept_mask, "score_margin_not_calibrated"]),
        },
    }


def select_validation_threshold(grid_df: pd.DataFrame) -> dict[str, Any]:
    """Select candidate (confidence_threshold, margin_threshold) from validation results only.

    Rule: among `hybrid_with_rules` validation candidates with non-zero automatic
    routing coverage, minimize `incorrect_automatic_routing_rate`, then maximize
    `accepted_macro_f1`, then maximize `automatic_routing_coverage`, breaking ties
    toward stricter (higher) thresholds. Never touches the locked test set.
    """
    hybrid_rows = grid_df[
        (grid_df["policy"] == "hybrid_with_rules") & (grid_df["accepted_count"] > 0)
    ].copy()
    if hybrid_rows.empty:
        return {
            "selected": False,
            "reason": "no_validation_threshold_achieved_nonzero_coverage",
            "confidence_threshold": None,
            "margin_threshold": None,
            "validation_metrics": None,
        }

    ranked = hybrid_rows.sort_values(
        by=[
            "incorrect_automatic_routing_rate",
            "accepted_macro_f1",
            "automatic_routing_coverage",
            "confidence_threshold",
            "margin_threshold",
        ],
        ascending=[True, False, False, False, False],
    )
    best = ranked.iloc[0].to_dict()
    return {
        "selected": True,
        "reason": (
            "Lowest incorrect_automatic_routing_rate on validation folds among "
            "hybrid_with_rules candidates with accepted_count > 0."
        ),
        "confidence_threshold": float(best["confidence_threshold"]),
        "margin_threshold": float(best["margin_threshold"]),
        "validation_metrics": best,
    }


def run_selective_experiment(
    df: pd.DataFrame,
    confidence_grid: tuple[float, ...] = DEFAULT_CONFIDENCE_GRID,
    margin_grid: tuple[float, ...] = DEFAULT_MARGIN_GRID,
    random_state: int = RANDOM_STATE,
    test_size: float = TEST_SIZE,
    max_val_folds: int = 4,
    dataset_name: str = DATA_PATH.name,
    dataset_path: Path | None = None,
    evaluated_at_utc: str | None = None,
) -> dict[str, Any]:
    """Run leakage-safe validation threshold sweep and evaluate frozen settings on locked test_df."""
    audit_summary, _, _, _ = audit_dataframe(df, dataset_file=dataset_name)
    clean = prepare_training_dataframe(df)
    all_labels = sorted(clean["label"].unique().tolist())
    department_labels = [lbl for lbl in all_labels if lbl != HUMAN_REVIEW_LABEL]

    train_val_df, test_df, split_strategy = _split_train_val_and_test(
        clean, test_size=test_size, random_state=random_state
    )
    train_test_leakage = detect_train_test_leakage(train_val_df, test_df)

    # Inner cross-validation strictly inside train_val_df (locked test_df is never passed here).
    val_norm = _normalize_for_leakage(train_val_df["complaint_text"])
    has_val_dups = bool(val_norm.duplicated().any())
    min_val_class = int(train_val_df["label"].value_counts().min())
    if has_val_dups:
        val_folds = min(max_val_folds, min_val_class, int(val_norm.nunique()))
        if val_folds < 2:
            raise ValueError("Not enough distinct validation text groups for group-aware validation CV.")
        inner_splitter = StratifiedGroupKFold(n_splits=val_folds, shuffle=True, random_state=random_state)
        inner_splits = inner_splitter.split(train_val_df["complaint_text"], train_val_df["label"], groups=val_norm)
        val_cv_strategy = "stratified_group_kfold"
    else:
        val_folds = min(max_val_folds, min_val_class)
        if val_folds < 2:
            raise ValueError("Not enough examples per class inside train_val_df for stratified validation CV.")
        inner_splitter = StratifiedKFold(n_splits=val_folds, shuffle=True, random_state=random_state)
        inner_splits = inner_splitter.split(train_val_df["complaint_text"], train_val_df["label"])
        val_cv_strategy = "stratified_kfold"

    fold_models_and_rows: list[tuple[Any, pd.DataFrame]] = []
    inner_fold_leakage: list[dict[str, Any]] = []
    for fold_num, (inner_tr_pos, inner_va_pos) in enumerate(inner_splits, start=1):
        inner_tr_df = train_val_df.iloc[inner_tr_pos]
        inner_va_df = train_val_df.iloc[inner_va_pos]
        assert_disjoint_split(inner_tr_df, inner_va_df)
        fold_leak = detect_train_test_leakage(inner_tr_df, inner_va_df)
        fold_leak["fold"] = fold_num
        inner_fold_leakage.append(fold_leak)

        fold_model = build_routing_pipeline(random_state=random_state)
        fold_model.fit(inner_tr_df["complaint_text"], inner_tr_df["label"])
        fold_models_and_rows.append((fold_model, inner_va_df))

    # Distribution summary from unthresholded validation OOF ML scores/margins.
    oof_ml_df = _evaluate_policy_on_pairs(
        fold_models_and_rows,
        policy="ml_score_margin_only",
        confidence_threshold=0.0,
        margin_threshold=0.0,
    )
    score_margin_dist = summarize_score_and_margin_distribution(oof_ml_df)

    # Sweep thresholds strictly on validation OOF predictions.
    grid_rows: list[dict[str, Any]] = []
    rules_val_df = _evaluate_policy_on_pairs(
        fold_models_and_rows, policy="rules_only", confidence_threshold=0.0, margin_threshold=0.0
    )
    grid_rows.append(
        compute_selective_metrics(
            rules_val_df, department_labels, policy="rules_only", confidence_threshold=None, margin_threshold=None
        )
    )

    for conf_t in confidence_grid:
        for marg_t in margin_grid:
            for policy in ("hybrid_with_rules", "ml_score_margin_only"):
                val_pred_df = _evaluate_policy_on_pairs(
                    fold_models_and_rows,
                    policy=policy,
                    confidence_threshold=float(conf_t),
                    margin_threshold=float(marg_t),
                )
                grid_rows.append(
                    compute_selective_metrics(
                        val_pred_df,
                        department_labels,
                        policy=policy,
                        confidence_threshold=float(conf_t),
                        margin_threshold=float(marg_t),
                    )
                )

    grid_df = pd.DataFrame(grid_rows)
    selection = select_validation_threshold(grid_df)

    # Fit once on full train_val_df and evaluate ONLY frozen configs on locked test_df.
    final_model = build_routing_pipeline(random_state=random_state)
    final_model.fit(train_val_df["complaint_text"], train_val_df["label"])

    locked_test_rows: list[dict[str, Any]] = []
    for label_name, pol, c_t, m_t in [
        ("rules_only", "rules_only", None, None),
        ("ml_unthresholded_baseline", "ml_score_margin_only", 0.0, 0.0),
        ("hybrid_production_baseline", "hybrid_with_rules", HYBRID_THRESHOLD, HYBRID_MARGIN_THRESHOLD),
    ]:
        test_pred = _evaluate_policy_on_pairs(
            [(final_model, test_df)],
            policy=pol,
            confidence_threshold=float(c_t or 0.0),
            margin_threshold=float(m_t or 0.0),
        )
        m = compute_selective_metrics(
            test_pred, department_labels, policy=label_name, confidence_threshold=c_t, margin_threshold=m_t
        )
        locked_test_rows.append(m)

    if selection["selected"]:
        sel_c = selection["confidence_threshold"]
        sel_m = selection["margin_threshold"]
        sel_test_pred = _evaluate_policy_on_pairs(
            [(final_model, test_df)],
            policy="hybrid_with_rules",
            confidence_threshold=sel_c,
            margin_threshold=sel_m,
        )
        locked_test_rows.append(
            compute_selective_metrics(
                sel_test_pred,
                department_labels,
                policy="hybrid_validation_selected",
                confidence_threshold=sel_c,
                margin_threshold=sel_m,
            )
        )

    locked_test_df = pd.DataFrame(locked_test_rows)
    eval_timestamp = evaluated_at_utc or datetime.now(timezone.utc).isoformat()

    report_json = {
        "experiment": "selective_classification_threshold_study",
        "data_classification": "synthetic_only",
        "warning": (
            "Exploratory synthetic-data experiment only. LogisticRegression.predict_proba scores "
            "are not calibrated probabilities, and thresholds selected here must NOT be treated as "
            "validated production settings without larger real-world evaluation."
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
            "outer_split_strategy": split_strategy,
            "random_state": int(random_state),
            "test_size": test_size,
            "train_val_rows": int(len(train_val_df)),
            "locked_test_rows": int(len(test_df)),
            "outer_leakage_check": train_test_leakage,
            "validation_cv_strategy": val_cv_strategy,
            "validation_cv_folds": int(val_folds),
            "inner_fold_leakage_checks": inner_fold_leakage,
        },
        "score_and_margin_distribution": score_margin_dist,
        "threshold_grid": {
            "confidence_thresholds": list(confidence_grid),
            "margin_thresholds": list(margin_grid),
            "validation_results": grid_df.to_dict(orient="records"),
        },
        "validation_threshold_selection": selection,
        "locked_test_evaluation": locked_test_df.to_dict(orient="records"),
        "environment": {
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
    }

    return {
        "train_val_df": train_val_df,
        "test_df": test_df,
        "grid_df": grid_df,
        "locked_test_df": locked_test_df,
        "selection": selection,
        "report_json": report_json,
    }


def _fmt(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "N/A"
    if isinstance(val, float):
        return f"{val:.3f}"
    return str(val)


def render_selective_markdown_report(report_json: dict[str, Any]) -> str:
    """Render a reproducible Markdown report for the selective classification experiment."""
    ds = report_json["dataset_identity"]
    safeguards = report_json["split_and_leakage_safeguards"]
    dist = report_json["score_and_margin_distribution"]
    sel = report_json["validation_threshold_selection"]

    lines = [
        "# CivicAI Selective Classification Experiment (Synthetic-Data Results Only)",
        "",
        f"> **IMPORTANT NOTICE:** {report_json['warning']}",
        "",
        "## Experiment & Leakage Safeguards",
        "",
        f"- **Application version:** `{report_json['app_version']}`",
        f"- **Evaluation date (UTC):** `{report_json['evaluation_date_utc']}`",
        f"- **Dataset:** `{ds['dataset_file']}` (`sha256={ds['dataset_sha256']}`, {ds['valid_records_evaluated']} valid / {ds['total_records']} total rows)",
        f"- **Outer split:** `{safeguards['outer_split_strategy']}` (`random_state={safeguards['random_state']}`, `train_val={safeguards['train_val_rows']}`, `locked_test={safeguards['locked_test_rows']}`)",
        f"- **Outer train_val/test exact leakage:** `{safeguards['outer_leakage_check']['has_exact_leakage']}` (index={safeguards['outer_leakage_check']['index_overlap_count']}, id={safeguards['outer_leakage_check']['complaint_id_overlap_count']}, text={safeguards['outer_leakage_check']['exact_normalized_text_overlap_count']})",
        f"- **Validation CV (inside `train_val` only):** `{safeguards['validation_cv_strategy']}` (`folds={safeguards['validation_cv_folds']}`)",
        "",
        "## Validation Score & Margin Distribution (Uncalibrated)",
        "",
        "| Subset | Rows | Top Score (min / median / max) | Margin (min / median / max) |",
        "|---|---:|---|---|",
    ]
    for label, key in [
        ("All validation rows", "all_validation_rows"),
        ("Correct ML predictions", "correct_ml_predictions"),
        ("Incorrect ML predictions", "incorrect_ml_predictions"),
        ("True department rows", "true_department_rows"),
        ("True `needs_review` rows", "true_needs_review_rows"),
    ]:
        top = dist[key]["top_score"]
        mar = dist[key]["score_margin"]
        if top and mar:
            lines.append(
                f"| {label} | {top['count']} | "
                f"{top['min']:.3f} / {top['median']:.3f} / {top['max']:.3f} | "
                f"{mar['min']:.3f} / {mar['median']:.3f} / {mar['max']:.3f} |"
            )

    lines.extend([
        "",
        "## Validation Threshold Grid (`hybrid_with_rules`, Synthetic Data Only)",
        "",
        "| Conf Threshold | Margin Threshold | Accepted | Coverage | Review Rate | Accepted Macro-F1 | Incorrect Auto Rate (on Accepted) | `needs_review` Recall |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in report_json["threshold_grid"]["validation_results"]:
        if row["policy"] != "hybrid_with_rules":
            continue
        lines.append(
            f"| {_fmt(row['confidence_threshold'])} | {_fmt(row['margin_threshold'])} | "
            f"{row['accepted_count']} | {_fmt(row['automatic_routing_coverage'])} | "
            f"{_fmt(row['human_review_rate'])} | {_fmt(row['accepted_macro_f1'])} | "
            f"{_fmt(row['incorrect_automatic_routing_rate'])} | {_fmt(row['needs_review_recall'])} |"
        )

    lines.extend([
        "",
        "## Validation-Only Threshold Selection",
        "",
        f"- **Selected:** `{sel['selected']}`",
        f"- **Reason:** {sel['reason']}",
        f"- **Selected thresholds:** `confidence_threshold={sel['confidence_threshold']}`, `margin_threshold={sel['margin_threshold']}`",
        "",
        "## Locked Test-Set Evaluation (Evaluated Once, No Tuning)",
        "",
        "| Policy | Conf | Margin | Accepted | Coverage | Review Rate | Accepted Macro-F1 | Incorrect Auto Rate (on Accepted) | `needs_review` Recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in report_json["locked_test_evaluation"]:
        lines.append(
            f"| `{row['policy']}` | {_fmt(row['confidence_threshold'])} | {_fmt(row['margin_threshold'])} | "
            f"{row['accepted_count']} | {_fmt(row['automatic_routing_coverage'])} | "
            f"{_fmt(row['human_review_rate'])} | {_fmt(row['accepted_macro_f1'])} | "
            f"{_fmt(row['incorrect_automatic_routing_rate'])} | {_fmt(row['needs_review_recall'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def _allocate_selective_run_dir(runs_dir: Path, timestamp_utc: str) -> Path:
    compact = timestamp_utc.replace("-", "").replace(":", "").split(".")[0].split("+")[0].rstrip("Z") + "Z"
    base = f"{compact}_{APP_VERSION}"
    candidate = runs_dir / base
    suffix = 2
    while candidate.exists():
        candidate = runs_dir / f"{base}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def save_selective_experiment_outputs(
    results: dict[str, Any],
    out_dir: Path = OUT_DIR,
) -> Path:
    """Save immutable selective experiment artifacts without overwriting prior runs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = _allocate_selective_run_dir(out_dir / "selective_runs", results["report_json"]["evaluation_date_utc"])
    report_json = results["report_json"]
    report_md = render_selective_markdown_report(report_json)

    for target_dir in (run_dir, out_dir):
        results["grid_df"].to_csv(target_dir / "selective_threshold_grid.csv", index=False)
        results["locked_test_df"].to_csv(target_dir / "selective_locked_test_comparison.csv", index=False)
        (target_dir / "selective_experiment_report.json").write_text(
            json.dumps(report_json, indent=2), encoding="utf-8"
        )
        (target_dir / "selective_experiment_report.md").write_text(report_md, encoding="utf-8")

    return run_dir


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    results = run_selective_experiment(df, dataset_name=DATA_PATH.name, dataset_path=DATA_PATH)
    run_dir = save_selective_experiment_outputs(results, out_dir=OUT_DIR)

    print(
        f"Train/Val rows: {len(results['train_val_df'])} | "
        f"Locked test rows: {len(results['test_df'])}"
    )
    print("\nValidation selection:", results["selection"]["confidence_threshold"], results["selection"]["margin_threshold"])
    print("\nLocked test evaluation (synthetic data only):")
    print(results["locked_test_df"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nSaved immutable selective experiment run to: {run_dir}")


if __name__ == "__main__":
    main()
