"""Service wrapper reusing CivicAI's existing routing and explainability engine."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any
import pandas as pd

from api.schemas import (
    ClassifyComplaintRequest,
    ClassifyComplaintResponse,
    HealthComponents,
    HealthResponse,
)
from routing import APP_VERSION
from routing.engine import route_complaint, train_routing_model
from routing.explainability import explain_complaint_routing

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "data" / "synthetic_grievance_dataset_v0_7.csv"
SERVICE_NAME = "civicai-routing-api"
MODEL_VERSION = f"{APP_VERSION}-hybrid-tfidf-logreg"


class ModelNotReadyError(RuntimeError):
    """Raised when classification is requested before a routing model is loaded."""


class ComplaintRoutingService:
    """Thin orchestration wrapper around existing ML training, routing, and explainability."""

    def __init__(
        self,
        data_path: Path = DEFAULT_DATA_PATH,
        model: Any = None,
        random_state: int = 42,
    ) -> None:
        self.data_path = Path(data_path)
        self.random_state = random_state
        self._model = model
        self._load_error: str | None = None
        self._started_monotonic = time.monotonic()

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the synthetic dataset and fit the existing baseline pipeline once."""
        if self._model is not None:
            return
        if not self.data_path.exists():
            self._load_error = "Training dataset file is not available."
            return
        try:
            df = pd.read_csv(self.data_path, encoding="utf-8-sig")
            self._model, _ = train_routing_model(df, random_state=self.random_state)
            self._load_error = None
        except Exception:
            self._model = None
            self._load_error = "Failed to initialize routing model from configured dataset."

    def health(self) -> HealthResponse:
        dataset_available = self.data_path.exists()
        uptime_seconds = round(max(0.0, time.monotonic() - self._started_monotonic), 3)
        checked_at = datetime.now(timezone.utc).isoformat()
        components = HealthComponents(
            api="ok",
            routing_model="ready" if self.is_ready else "unavailable",
            dataset="available" if dataset_available else "missing",
        )
        return HealthResponse(
            status="ok" if self.is_ready else "degraded",
            service=SERVICE_NAME,
            app_version=APP_VERSION,
            model_loaded=self.is_ready,
            model_version=MODEL_VERSION,
            dataset_file=self.data_path.name,
            data_classification="synthetic_demo",
            checked_at=checked_at,
            uptime_seconds=uptime_seconds,
            components=components,
            detail=None if self.is_ready else (self._load_error or "Routing model not loaded."),
        )

    def classify(self, request: ClassifyComplaintRequest) -> ClassifyComplaintResponse:
        """Run route_complaint once and attach structured explainability metadata."""
        if not self.is_ready:
            raise ModelNotReadyError("Routing model is not currently loaded.")

        routing_result = route_complaint(
            self._model,
            request.complaint_text,
            threshold=request.threshold,
            margin_threshold=request.margin_threshold,
        )
        explanation = explain_complaint_routing(
            request.complaint_text,
            model=self._model,
            threshold=request.threshold,
            margin_threshold=request.margin_threshold,
            routing_result=routing_result,
        )
        return ClassifyComplaintResponse(
            app_version=APP_VERSION,
            model_version=MODEL_VERSION,
            data_classification="synthetic_demo",
            source_channel=request.source_channel,
            suggested_label=routing_result["suggested_label"],
            score=routing_result["score"],
            score_is_calibrated=False,
            second_label=routing_result["second_label"],
            second_score=routing_result["second_score"],
            review_required=bool(routing_result["review_required"]),
            reason_codes=list(routing_result["reason_codes"]),
            rule_candidates={
                str(k): list(v) for k, v in (routing_result.get("rule_candidates") or {}).items()
            },
            alternatives=list(routing_result.get("alternatives") or []),
            policy_note=routing_result["policy_note"],
            explanation=explanation,
        )
