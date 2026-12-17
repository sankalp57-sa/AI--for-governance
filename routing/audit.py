"""Safe demo audit-log helpers for CivicAI human-in-the-loop review."""
from __future__ import annotations
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value: Any) -> str:
    """Neutralize spreadsheet formula-injection prefixes in text CSV fields."""
    text = "" if value is None else str(value)
    if text and text[0] in _FORMULA_PREFIXES:
        return f"'{text}"
    return text


def build_audit_row(
    *,
    result: dict[str, Any],
    source_channel: str,
    human_decision: str,
    reviewer_demo_id: str,
    review_note: str,
    model_version: str,
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Build a sanitized audit-log record using JSON-encoded rule evidence."""
    return {
        "timestamp_utc": timestamp_utc or datetime.now(timezone.utc).isoformat(),
        "complaint_text": sanitize_csv_cell(result.get("original_complaint", "")),
        "source_channel": sanitize_csv_cell(source_channel or "Other"),
        "model_suggestion": sanitize_csv_cell(result.get("suggested_label", "")),
        "top_model_score_not_calibrated": result.get("score", ""),
        "review_required": bool(result.get("review_required", True)),
        "reason_codes": sanitize_csv_cell(";".join(result.get("reason_codes", []))),
        "rule_candidates": sanitize_csv_cell(
            json.dumps(result.get("rule_candidates", {}), ensure_ascii=False, sort_keys=True)
        ),
        "human_decision": sanitize_csv_cell(human_decision),
        "reviewer_demo_id": sanitize_csv_cell(reviewer_demo_id),
        "review_note": sanitize_csv_cell(review_note),
        "model_version": sanitize_csv_cell(model_version),
        "data_origin": "synthetic_demo",
    }


def append_audit_row(audit_path: Path, row: dict[str, Any]) -> None:
    """Append one audit row as UTF-8 CSV, writing the header only when empty/new."""
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not audit_path.exists() or audit_path.stat().st_size == 0
    with audit_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if needs_header:
            writer.writeheader()
        writer.writerow(row)


def load_audit_log(audit_path: Path) -> pd.DataFrame:
    """Load the local audit log safely, returning an empty DataFrame if missing or empty."""
    if not audit_path.exists() or audit_path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(audit_path, encoding="utf-8", dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def export_safe_audit_csv(df: pd.DataFrame) -> str:
    """Serialize an audit DataFrame to CSV with formula-injection neutralization."""
    if df.empty:
        return ""
    safe_df = df.copy()
    for col in safe_df.columns:
        if safe_df[col].dtype == object or pd.api.types.is_string_dtype(safe_df[col]):
            safe_df[col] = safe_df[col].map(sanitize_csv_cell)
    return safe_df.to_csv(index=False)
