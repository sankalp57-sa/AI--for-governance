"""Pydantic v2 request and response schemas for the CivicAI routing API."""
from __future__ import annotations

from typing import Any
from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_COMPLAINT_LENGTH = 5000


class ClassifyComplaintRequest(BaseModel):
    """Input payload for POST /complaints/classify."""

    model_config = ConfigDict(extra="forbid")

    complaint_text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_COMPLAINT_LENGTH,
        description="Citizen complaint text to classify (avoid sending real PII in demo mode).",
    )
    threshold: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        description="Uncalibrated ML top-score review threshold.",
    )
    margin_threshold: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description="Minimum margin between top two uncalibrated ML scores.",
    )
    source_channel: str | None = Field(
        default=None,
        max_length=64,
        description="Optional intake channel label (e.g., Portal, Phone, In-person).",
    )

    @field_validator("complaint_text")
    @classmethod
    def reject_blank_complaint(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("complaint_text must contain non-whitespace characters.")
        return value


class RuleMatchItem(BaseModel):
    rule_name: str
    matched_phrases: list[str]


class RuleEvidence(BaseModel):
    matched: bool
    candidate_count: int
    matched_rules: list[RuleMatchItem]
    vague_phrases_matched: list[str]


class AlternativePrediction(BaseModel):
    label: str
    score: float


class FeatureContribution(BaseModel):
    feature: str
    tfidf_weight: float
    model_coefficient: float
    contribution: float
    direction: str


class MlEvidence(BaseModel):
    available: bool
    predicted_department: str | None
    score: float | None
    score_is_calibrated: bool = False
    second_department: str | None
    second_score: float | None
    score_margin: float | None
    alternatives: list[AlternativePrediction]
    top_feature_contributions: list[FeatureContribution]
    evidence_note: str


class RuleMlAgreement(BaseModel):
    status: str
    agree: bool | None
    rule_departments: list[str]
    ml_department: str | None
    detail: str


class ReviewReason(BaseModel):
    code: str
    condition: str
    detail: str


class HumanReviewInfo(BaseModel):
    required: bool
    reason_codes: list[str]
    reasons: list[ReviewReason]


class ExplanationPayload(BaseModel):
    schema_version: str
    app_version: str
    predicted_department: str | None
    routing_method: str
    rule_evidence: RuleEvidence
    ml_evidence: MlEvidence
    rule_ml_agreement: RuleMlAgreement
    human_review: HumanReviewInfo
    summary: str
    policy_note: str
    evidence_nature: str


class ClassifyComplaintResponse(BaseModel):
    """Structured response for POST /complaints/classify."""

    app_version: str
    model_version: str
    data_classification: str = "synthetic_demo"
    source_channel: str | None = None
    suggested_label: str | None
    score: float | None
    score_is_calibrated: bool = False
    second_label: str | None
    second_score: float | None
    review_required: bool
    reason_codes: list[str]
    rule_candidates: dict[str, list[str]]
    alternatives: list[AlternativePrediction]
    policy_note: str
    explanation: ExplanationPayload


class HealthComponents(BaseModel):
    """Per-component readiness snapshot returned by GET /health."""

    api: str
    routing_model: str
    dataset: str


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    service: str
    app_version: str
    model_loaded: bool
    model_version: str
    dataset_file: str
    data_classification: str = "synthetic_demo"
    checked_at: str | None = None
    uptime_seconds: float | None = Field(default=None, ge=0.0)
    components: HealthComponents | None = None
    detail: str | None = None


class ErrorResponse(BaseModel):
    """Safe structured error response without stack traces or raw complaint text."""

    error_code: str
    message: str
    details: list[dict[str, Any]] | None = None
