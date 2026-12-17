import json
import pandas as pd

from routing.audit import (
    append_audit_row,
    build_audit_row,
    export_safe_audit_csv,
    load_audit_log,
    sanitize_csv_cell,
)


def test_sanitize_csv_cell_neutralizes_formula_prefixes():
    assert sanitize_csv_cell("=CMD('calc')") == "'=CMD('calc')"
    assert sanitize_csv_cell("+1+1") == "'+1+1"
    assert sanitize_csv_cell("-2+3") == "'-2+3"
    assert sanitize_csv_cell("@SUM(A1:A2)") == "'@SUM(A1:A2)"
    assert sanitize_csv_cell("\tcmd") == "'\tcmd"
    assert sanitize_csv_cell("\rcmd") == "'\rcmd"
    assert sanitize_csv_cell("Normal complaint text") == "Normal complaint text"
    assert sanitize_csv_cell(None) == ""


def test_build_audit_row_uses_json_rule_candidates_and_sanitizes_fields():
    result = {
        "original_complaint": "=malicious complaint",
        "suggested_label": "drainage",
        "score": 0.42,
        "review_required": True,
        "reason_codes": ["below_review_threshold"],
        "rule_candidates": {"drainage": ["nali"]},
    }
    row = build_audit_row(
        result=result,
        source_channel="Portal",
        human_decision="drainage",
        reviewer_demo_id="@reviewer",
        review_note="+note",
        model_version="v0.9-dev-hybrid-tfidf-logreg",
        timestamp_utc="2026-12-17T00:00:00+00:00",
    )
    assert row["complaint_text"] == "'=malicious complaint"
    assert row["reviewer_demo_id"] == "'@reviewer"
    assert row["review_note"] == "'+note"
    assert json.loads(row["rule_candidates"]) == {"drainage": ["nali"]}
    assert row["model_version"] == "v0.9-dev-hybrid-tfidf-logreg"


def test_append_and_load_audit_log_handles_empty_and_multiple_rows(tmp_path):
    audit_path = tmp_path / "review_audit_log.csv"
    assert load_audit_log(audit_path).empty

    audit_path.write_text("", encoding="utf-8")
    assert load_audit_log(audit_path).empty

    row = build_audit_row(
        result={"original_complaint": "No water supply", "suggested_label": "water_supply", "score": 0.8},
        source_channel="Phone",
        human_decision="water_supply",
        reviewer_demo_id="demo-1",
        review_note="ok",
        model_version="v0.9-dev-hybrid-tfidf-logreg",
    )
    append_audit_row(audit_path, row)
    append_audit_row(audit_path, row)

    loaded = load_audit_log(audit_path)
    assert len(loaded) == 2
    assert list(loaded["complaint_text"]) == ["No water supply", "No water supply"]


def test_export_safe_audit_csv_neutralizes_formulas_on_download():
    df = pd.DataFrame([
        {"complaint_text": "=HYPERLINK(\"http://example.com\")", "review_note": "safe"}
    ])
    csv_out = export_safe_audit_csv(df)
    assert "'=HYPERLINK" in csv_out
