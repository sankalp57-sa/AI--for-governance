"""Similarity-based possible-duplicate candidate lookup for human review."""
from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from routing.engine import normalize_text

RESULT_COLUMNS = [
    "complaint_id",
    "candidate_text",
    "synthetic_label",
    "language_group",
    "similarity",
]


def find_similar_complaints(
    df: pd.DataFrame,
    query: str,
    threshold: float = 0.35,
    top_k: int = 5,
) -> pd.DataFrame:
    """Return top-k normalized character n-gram similarity matches above threshold."""
    if "complaint_text" not in df.columns:
        raise ValueError("Dataset missing required column: complaint_text")

    normalized_query = normalize_text(query)
    if not normalized_query or df.empty or top_k <= 0:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    working = df.copy()
    working["_norm_text"] = working["complaint_text"].fillna("").astype(str).map(normalize_text)
    working = working[working["_norm_text"] != ""].reset_index(drop=True)
    if working.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=1)
    matrix = vectorizer.fit_transform(working["_norm_text"].tolist() + [normalized_query])
    sims = cosine_similarity(matrix[-1], matrix[:-1]).ravel()

    results = pd.DataFrame({
        "complaint_id": working["complaint_id"] if "complaint_id" in working.columns else working.index.astype(str),
        "candidate_text": working["complaint_text"].astype(str),
        "synthetic_label": working["label"].astype(str) if "label" in working.columns else "",
        "language_group": working["language_group"].astype(str) if "language_group" in working.columns else "",
        "similarity": sims,
    }).sort_values("similarity", ascending=False)

    return results[results["similarity"] >= threshold].head(top_k).reset_index(drop=True)
