import pandas as pd
import pytest

from routing.duplicates import RESULT_COLUMNS, find_similar_complaints


def test_find_similar_complaints_handles_empty_query_and_empty_corpus():
    df = pd.DataFrame([{"complaint_id": "1", "complaint_text": "Garbage piling up", "label": "sanitation"}])
    empty_df = pd.DataFrame(columns=["complaint_id", "complaint_text", "label"])

    assert list(find_similar_complaints(df, "   ").columns) == RESULT_COLUMNS
    assert find_similar_complaints(df, "   ").empty
    assert find_similar_complaints(empty_df, "Garbage piling up").empty


def test_find_similar_complaints_requires_complaint_text_column():
    with pytest.raises(ValueError, match="complaint_text"):
        find_similar_complaints(pd.DataFrame({"label": ["roads"]}), "pothole")


def test_find_similar_complaints_matches_case_and_whitespace_variants_without_optional_columns():
    df = pd.DataFrame([
        {"complaint_text": "Garbage has not been collected from our street."},
        {"complaint_text": "Streetlight outside our building is not working."},
        {"complaint_text": "   "},
    ])
    matches = find_similar_complaints(df, "  GARBAGE has   not been collected from our street ", threshold=0.70, top_k=2)
    assert len(matches) == 1
    assert matches.loc[0, "candidate_text"] == "Garbage has not been collected from our street."
    assert matches.loc[0, "similarity"] > 0.90
