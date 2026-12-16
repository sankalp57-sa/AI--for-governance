"""Audit dataset quality before training. Does not change or relabel data."""
from __future__ import annotations
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from routing import APP_VERSION  # noqa: E402

DATA = ROOT / "data" / "synthetic_grievance_dataset_v0_7.csv"
OUT = ROOT / "evaluation" / "results"
NEAR_DUP_THRESHOLD = 0.70


def find_near_duplicates(working: pd.DataFrame, threshold: float = NEAR_DUP_THRESHOLD) -> pd.DataFrame:
    """Flag non-identical text pairs with high character n-gram similarity for review."""
    non_empty = working[working["normalized_text"] != ""].reset_index(drop=True)
    columns = [
        "complaint_id_a",
        "complaint_id_b",
        "text_a",
        "text_b",
        "label_a",
        "label_b",
        "similarity",
    ]
    if len(non_empty) < 2:
        return pd.DataFrame(columns=columns)

    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=1)
    matrix = vectorizer.fit_transform(non_empty["normalized_text"].tolist())
    sim_matrix = cosine_similarity(matrix)

    pairs = []
    for i in range(len(non_empty)):
        for j in range(i + 1, len(non_empty)):
            if non_empty.loc[i, "normalized_text"] == non_empty.loc[j, "normalized_text"]:
                continue
            sim = float(sim_matrix[i, j])
            if sim >= threshold:
                pairs.append({
                    "complaint_id_a": non_empty.loc[i, "complaint_id"] if "complaint_id" in non_empty.columns else i,
                    "complaint_id_b": non_empty.loc[j, "complaint_id"] if "complaint_id" in non_empty.columns else j,
                    "text_a": non_empty.loc[i, "complaint_text"],
                    "text_b": non_empty.loc[j, "complaint_text"],
                    "label_a": non_empty.loc[i, "label"],
                    "label_b": non_empty.loc[j, "label"],
                    "similarity": sim,
                })
    if not pairs:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(pairs).sort_values("similarity", ascending=False).reset_index(drop=True)


def audit_dataframe(
    df: pd.DataFrame,
    dataset_file: str = DATA.name,
    near_dup_threshold: float = NEAR_DUP_THRESHOLD,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Audit a grievance DataFrame without modifying or relabeling any rows."""
    required = {"complaint_text", "label"}
    missing_columns = sorted(required - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    working = df.copy()
    working["complaint_text"] = working["complaint_text"].fillna("").astype(str).str.strip()
    working["label"] = working["label"].fillna("").astype(str).str.strip()
    working["normalized_text"] = (
        working["complaint_text"].str.lower().str.replace(r"\s+", " ", regex=True)
    )

    exact_dupes = working[working["normalized_text"].duplicated(keep=False)].sort_values("normalized_text")
    conflicting = working.groupby("normalized_text")["label"].nunique().reset_index(name="label_count")
    conflicting_texts = set(conflicting.loc[conflicting["label_count"] > 1, "normalized_text"])
    conflict_rows = working[working["normalized_text"].isin(conflicting_texts)].sort_values("normalized_text")
    near_dupes = find_near_duplicates(working, threshold=near_dup_threshold)

    has_lang = "language_group" in working.columns
    lang_counts = (
        {str(k): int(v) for k, v in working["language_group"].value_counts(dropna=False).items()}
        if has_lang
        else {}
    )
    label_by_lang: dict[str, dict[str, int]] = {}
    if has_lang:
        ct = pd.crosstab(working["label"], working["language_group"].fillna("missing"))
        label_by_lang = {
            str(label): {str(lang): int(ct.loc[label, lang]) for lang in ct.columns}
            for label in ct.index
        }

    summary: dict[str, Any] = {
        "app_version": APP_VERSION,
        "dataset_file": dataset_file,
        "rows": int(len(working)),
        "empty_complaint_text_rows": int(working["complaint_text"].eq("").sum()),
        "empty_label_rows": int(working["label"].eq("").sum()),
        "duplicate_normalized_text_groups": int(exact_dupes["normalized_text"].nunique()),
        "rows_in_duplicate_normalized_text_groups": int(len(exact_dupes)),
        "conflicting_label_text_groups": int(len(conflicting_texts)),
        "near_duplicate_threshold": near_dup_threshold,
        "near_duplicate_candidate_pairs": int(len(near_dupes)),
        "label_counts": {str(k): int(v) for k, v in working["label"].value_counts(dropna=False).items()},
        "language_group_counts": lang_counts,
        "label_by_language_group": label_by_lang,
        "warning": (
            "This script detects basic data-quality issues only. It cannot establish that "
            "labels are correct or examples represent real complaints. No rows are automatically removed or relabeled."
        ),
    }
    return (
        summary,
        exact_dupes.drop(columns=["normalized_text"]),
        conflict_rows.drop(columns=["normalized_text"]),
        near_dupes,
    )


def main() -> None:
    df = pd.read_csv(DATA, encoding="utf-8-sig")
    summary, exact_dupes, conflict_rows, near_dupes = audit_dataframe(df, dataset_file=DATA.name)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dataset_audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    exact_dupes.to_csv(OUT / "duplicate_text_rows_for_review.csv", index=False)
    conflict_rows.to_csv(OUT / "conflicting_label_rows_for_review.csv", index=False)
    near_dupes.to_csv(OUT / "near_duplicate_candidates_for_review.csv", index=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nAudit outputs saved to: {OUT}")


if __name__ == "__main__":
    main()
