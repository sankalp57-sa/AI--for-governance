"""Structured explanation layer for CivicAI complaint routing.

Builds JSON-serializable, API-ready explanations from rule evidence,
TF-IDF + Logistic Regression linear weights, and human-review triggers without
altering routing decisions, training, or thresholds.

Note: Model scores are uncalibrated softmax values, and linear feature weights
reflect training-data associations rather than causal explanations.
"""
from __future__ import annotations
from typing import Any

from routing import APP_VERSION
from routing.engine import (
    VAGUE_PHRASES,
    normalize_text,
    route_complaint,
    rule_candidates,
)

SCHEMA_VERSION = "1.0"
DEFAULT_THRESHOLD = 0.55
DEFAULT_MARGIN_THRESHOLD = 0.10


def extract_tfidf_logreg_contributions(
    model: Any,
    complaint: str,
    target_label: str | None,
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], str]:
    """Compute class-specific TF-IDF * LogisticRegression linear contributions.

    Returns (contributions, availability_note). Never fits or mutates the model.
    """
    if model is None or not target_label or top_k <= 0:
        return [], "Feature contributions unavailable without a fitted model and target department."

    named_steps = getattr(model, "named_steps", None)
    if not isinstance(named_steps, dict):
        return [], "Feature contributions unavailable: model does not expose pipeline steps."

    vectorizer = named_steps.get("tfidf")
    classifier = named_steps.get("clf")
    if vectorizer is None or classifier is None:
        return [], "Feature contributions unavailable: missing tfidf or clf pipeline step."

    if not hasattr(vectorizer, "transform") or not hasattr(vectorizer, "get_feature_names_out"):
        return [], "Feature contributions unavailable: vectorizer lacks transform/feature names."
    if not hasattr(classifier, "coef_") or not hasattr(classifier, "classes_"):
        return [], "Feature contributions unavailable: classifier lacks linear coefficients."

    classes = [str(c) for c in classifier.classes_]
    if target_label not in classes:
        return [], f"Feature contributions unavailable: label '{target_label}' not in classifier classes."

    class_idx = classes.index(target_label)
    coef_matrix = classifier.coef_
    if len(classes) == 2 and coef_matrix.shape[0] == 1:
        # In scikit-learn binary LogisticRegression, coef_[0] represents classes_[1] vs classes_[0].
        class_coefs = coef_matrix[0] if class_idx == 1 else -coef_matrix[0]
    else:
        class_coefs = coef_matrix[class_idx]

    vector = vectorizer.transform([str(complaint or "")])
    nonzero_indices = vector.nonzero()[1]
    if len(nonzero_indices) == 0:
        return [], "No complaint tokens matched the fitted TF-IDF vocabulary."

    feature_names = vectorizer.get_feature_names_out()
    contributions = []
    for feat_idx in nonzero_indices:
        tfidf_weight = float(vector[0, feat_idx])
        model_coef = float(class_coefs[feat_idx])
        contrib = tfidf_weight * model_coef
        contributions.append({
            "feature": str(feature_names[feat_idx]),
            "tfidf_weight": tfidf_weight,
            "model_coefficient": model_coef,
            "contribution": float(contrib),
            "direction": (
                "supports_predicted_department" if contrib >= 0 else "opposes_predicted_department"
            ),
        })

    contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    return (
        contributions[:top_k],
        "Linear TF-IDF x Logistic Regression log-odds contributions for tokens present in this complaint (not causal proof).",
    )


def _format_rule_evidence(hits: dict[str, list[str]], normalized: str) -> dict[str, Any]:
    matched_rules = [
        {"rule_name": str(label), "matched_phrases": list(phrases)}
        for label, phrases in hits.items()
    ]
    vague_matched = [phrase for phrase in VAGUE_PHRASES if phrase in normalized]
    return {
        "matched": bool(hits),
        "candidate_count": len(hits),
        "matched_rules": matched_rules,
        "vague_phrases_matched": vague_matched,
    }


def _build_review_reasons(
    reason_codes: list[str],
    *,
    hits: dict[str, list[str]],
    vague_matched: list[str],
    ml_label: str | None,
    score: float | None,
    second_score: float | None,
    threshold: float,
    margin_threshold: float,
) -> list[dict[str, str]]:
    rule_depts = ", ".join(hits.keys()) if hits else "none"
    margin = (
        float(score - second_score)
        if score is not None and second_score is not None
        else None
    )
    reasons = []
    for code in reason_codes:
        if code == "empty_input":
            reasons.append({
                "code": code,
                "condition": "normalized_complaint_empty",
                "detail": "Complaint text is empty after whitespace normalization.",
            })
        elif code == "below_review_threshold":
            score_txt = f"{score:.3f}" if score is not None else "N/A"
            reasons.append({
                "code": code,
                "condition": f"top_score < {threshold:.2f}",
                "detail": f"Top uncalibrated ML score ({score_txt}) is below review threshold ({threshold:.2f}).",
            })
        elif code == "top_two_model_scores_close":
            margin_txt = f"{margin:.3f}" if margin is not None else "N/A"
            reasons.append({
                "code": code,
                "condition": f"score_margin < {margin_threshold:.2f}",
                "detail": f"Top-two class score margin ({margin_txt}) is below margin threshold ({margin_threshold:.2f}).",
            })
        elif code == "multiple_rule_categories_matched":
            reasons.append({
                "code": code,
                "condition": "rule_candidate_count > 1",
                "detail": f"Multiple rule categories matched ({rule_depts}).",
            })
        elif code == "rules_and_model_disagree":
            reasons.append({
                "code": code,
                "condition": "ml_department not in rule_candidates",
                "detail": f"Rule evidence matched ({rule_depts}), while ML predicted '{ml_label}'.",
            })
        elif code == "no_rule_evidence":
            reasons.append({
                "code": code,
                "condition": "rule_candidate_count == 0",
                "detail": "No configured rule phrase matched the complaint text.",
            })
        elif code == "vague_complaint_text":
            phrases_txt = ", ".join(vague_matched) if vague_matched else "configured vague phrase"
            reasons.append({
                "code": code,
                "condition": "vague_phrase_matched",
                "detail": f"Complaint contains vague phrasing ({phrases_txt}).",
            })
        elif code == "model_predicted_needs_review":
            reasons.append({
                "code": code,
                "condition": "ml_department == 'needs_review'",
                "detail": "The ML classifier's top predicted class is 'needs_review'.",
            })
        elif code == "ml_model_unavailable":
            reasons.append({
                "code": code,
                "condition": "model is None",
                "detail": "No ML model was supplied; evaluated using configured rule matching only.",
            })
        elif code == "no_extra_review_triggered_by_demo_policy":
            reasons.append({
                "code": code,
                "condition": "all_review_triggers_clear",
                "detail": "No automated extra-review trigger fired under the current thresholds and rules.",
            })
        else:
            reasons.append({
                "code": code,
                "condition": code,
                "detail": f"Review condition triggered: {code}.",
            })
    return reasons


def _rule_only_routing(complaint: str) -> dict[str, Any]:
    """Produce a rule-only decision payload when no ML model is available."""
    original = str(complaint or "")
    normalized = normalize_text(original)
    hits = rule_candidates(original)
    vague_matched = [phrase for phrase in VAGUE_PHRASES if phrase in normalized]

    if not normalized:
        return {
            "original_complaint": original,
            "suggested_label": None,
            "score": None,
            "second_label": None,
            "second_score": None,
            "review_required": True,
            "reason_codes": ["empty_input"],
            "rule_candidates": {},
            "alternatives": [],
            "explanation": "No complaint text was provided. Ask the complainant to enter or provide the complaint.",
            "policy_note": "No route was recommended. Human confirmation is required for every final route.",
        }

    reasons: list[str] = ["ml_model_unavailable"]
    if len(hits) > 1:
        reasons.append("multiple_rule_categories_matched")
    if not hits:
        reasons.append("no_rule_evidence")
    if vague_matched:
        reasons.append("vague_complaint_text")

    suggested = next(iter(hits)) if len(hits) == 1 else None
    if len(hits) == 1:
        explanation = (
            f"Rule-only evaluation matched {suggested.replace('_', ' ')} "
            f"(matched phrase(s): {', '.join(hits[suggested])}); no ML model was available."
        )
    elif len(hits) > 1:
        explanation = (
            "Multiple rule categories matched ("
            + ", ".join(lbl.replace("_", " ") for lbl in hits)
            + ") and no ML model was available."
        )
    else:
        explanation = "No configured rule phrase matched and no ML model was available."

    return {
        "original_complaint": original,
        "suggested_label": suggested,
        "score": None,
        "second_label": None,
        "second_score": None,
        "review_required": True,
        "reason_codes": reasons,
        "rule_candidates": hits,
        "alternatives": [],
        "explanation": explanation,
        "policy_note": "Recommendation only. A staff member must confirm the final department even when no extra review trigger fires.",
    }


def explain_complaint_routing(
    complaint: str,
    model: Any = None,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
    routing_result: dict[str, Any] | None = None,
    top_k_features: int = 5,
) -> dict[str, Any]:
    """Generate a structured, API-ready explanation without changing routing decisions."""
    original = str(complaint or "")
    normalized = normalize_text(original)

    if routing_result is not None:
        result = routing_result
    elif model is None or not normalized:
        result = _rule_only_routing(original)
    else:
        result = route_complaint(
            model,
            original,
            threshold=threshold,
            margin_threshold=margin_threshold,
        )

    hits = result.get("rule_candidates") or {}
    rule_evidence = _format_rule_evidence(hits, normalized)

    if not normalized or result.get("suggested_label") is None and model is None and not hits:
        reason_codes = list(result.get("reason_codes") or ["empty_input"])
        routing_method = "empty_input_abstained" if not normalized else "rule_only_no_match"
        return {
            "schema_version": SCHEMA_VERSION,
            "app_version": APP_VERSION,
            "predicted_department": None,
            "routing_method": routing_method,
            "rule_evidence": rule_evidence,
            "ml_evidence": {
                "available": False,
                "predicted_department": None,
                "score": None,
                "score_is_calibrated": False,
                "second_department": None,
                "second_score": None,
                "score_margin": None,
                "alternatives": [],
                "top_feature_contributions": [],
                "evidence_note": (
                    "No complaint text was provided."
                    if not normalized
                    else "ML model was not provided."
                ),
            },
            "rule_ml_agreement": {
                "status": "not_applicable" if not normalized else "ml_unavailable",
                "agree": None,
                "rule_departments": list(hits.keys()),
                "ml_department": None,
                "detail": (
                    "No complaint text was provided."
                    if not normalized
                    else "ML model unavailable; agreement cannot be evaluated."
                ),
            },
            "human_review": {
                "required": bool(result.get("review_required", True)),
                "reason_codes": reason_codes,
                "reasons": _build_review_reasons(
                    reason_codes,
                    hits=hits,
                    vague_matched=rule_evidence["vague_phrases_matched"],
                    ml_label=None,
                    score=None,
                    second_score=None,
                    threshold=threshold,
                    margin_threshold=margin_threshold,
                ),
            },
            "summary": result.get("explanation", ""),
            "policy_note": result.get(
                "policy_note",
                "Recommendation only. Human confirmation is required for every final route.",
            ),
            "evidence_nature": "model_and_rule_evidence_not_causal",
        }

    # Determine whether ML predictions are present (hybrid/ML path) vs rule-only path.
    ml_score = result.get("score")
    has_ml = model is not None and ml_score is not None
    ml_label = result.get("suggested_label") if has_ml else None
    second_label = result.get("second_label") if has_ml else None
    second_score = result.get("second_score") if has_ml else None
    score_margin = (
        float(ml_score - second_score)
        if has_ml and ml_score is not None and second_score is not None
        else None
    )

    if not has_ml:
        predicted_department = result.get("suggested_label")
        if len(hits) == 1:
            routing_method = "rule_only"
        elif len(hits) > 1:
            routing_method = "rule_only_ambiguous"
        else:
            routing_method = "rule_only_no_match"
        contributions: list[dict[str, Any]] = []
        contrib_note = "ML model was not provided."
        agreement = {
            "status": "ml_unavailable",
            "agree": None,
            "rule_departments": list(hits.keys()),
            "ml_department": None,
            "detail": "Rule-only evaluation; no ML prediction is available to compare.",
        }
    else:
        predicted_department = ml_label
        contributions, contrib_note = extract_tfidf_logreg_contributions(
            model, original, ml_label, top_k=top_k_features
        )
        rule_depts = list(hits.keys())
        if not hits:
            routing_method = "ml_only_no_rule_match"
            agreement = {
                "status": "no_rule_match",
                "agree": None,
                "rule_departments": [],
                "ml_department": ml_label,
                "detail": "No configured rule phrase matched; only ML evidence is available.",
            }
        elif len(hits) == 1 and rule_depts[0] == ml_label:
            routing_method = "hybrid_agreed"
            agreement = {
                "status": "agree",
                "agree": True,
                "rule_departments": rule_depts,
                "ml_department": ml_label,
                "detail": f"Rule evidence and ML prediction agree on '{ml_label}'.",
            }
        elif len(hits) > 1 and ml_label in hits:
            routing_method = "ml_with_rule_conflict"
            agreement = {
                "status": "partial_overlap_ambiguous_rules",
                "agree": False,
                "rule_departments": rule_depts,
                "ml_department": ml_label,
                "detail": f"Multiple rule departments matched ({', '.join(rule_depts)}); ML selected '{ml_label}'.",
            }
        else:
            routing_method = "ml_with_rule_conflict"
            agreement = {
                "status": "disagree",
                "agree": False,
                "rule_departments": rule_depts,
                "ml_department": ml_label,
                "detail": f"Rule evidence points to ({', '.join(rule_depts)}), whereas ML predicted '{ml_label}'.",
            }

    reason_codes = list(result.get("reason_codes") or [])
    review_reasons = _build_review_reasons(
        reason_codes,
        hits=hits,
        vague_matched=rule_evidence["vague_phrases_matched"],
        ml_label=ml_label,
        score=float(ml_score) if ml_score is not None else None,
        second_score=float(second_score) if second_score is not None else None,
        threshold=threshold,
        margin_threshold=margin_threshold,
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "app_version": APP_VERSION,
        "predicted_department": predicted_department,
        "routing_method": routing_method,
        "rule_evidence": rule_evidence,
        "ml_evidence": {
            "available": has_ml,
            "predicted_department": ml_label,
            "score": float(ml_score) if ml_score is not None else None,
            "score_is_calibrated": False,
            "second_department": second_label,
            "second_score": float(second_score) if second_score is not None else None,
            "score_margin": score_margin,
            "alternatives": list(result.get("alternatives") or []),
            "top_feature_contributions": contributions,
            "evidence_note": contrib_note,
        },
        "rule_ml_agreement": agreement,
        "human_review": {
            "required": bool(result.get("review_required", True)),
            "reason_codes": reason_codes,
            "reasons": review_reasons,
        },
        "summary": result.get("explanation", ""),
        "policy_note": result.get(
            "policy_note",
            "Recommendation only. A staff member must confirm the final department even when no extra review trigger fires.",
        ),
        "evidence_nature": "model_and_rule_evidence_not_causal",
    }
