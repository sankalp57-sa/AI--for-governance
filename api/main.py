"""FastAPI entrypoint for CivicAI grievance routing API.

Run locally after installing dependencies:
    uvicorn api.main:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.schemas import (
    ClassifyComplaintRequest,
    ClassifyComplaintResponse,
    ErrorResponse,
    HealthResponse,
)
from api.service import ComplaintRoutingService, ModelNotReadyError
from routing import APP_VERSION

ALLOWED_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)
ALLOWED_METHODS: tuple[str, ...] = ("GET", "POST", "OPTIONS")
ALLOWED_HEADERS: tuple[str, ...] = ("Accept", "Content-Type")


def create_app(service: ComplaintRoutingService | None = None) -> FastAPI:
    """Create the FastAPI application with safe error handling and lifecycle loading."""
    routing_service = service if service is not None else ComplaintRoutingService()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if not routing_service.is_ready:
            routing_service.load()
        yield

    api_app = FastAPI(
        title="CivicAI Grievance Routing API",
        version=APP_VERSION,
        description=(
            "Explainable hybrid complaint-routing API backed by the existing TF-IDF + "
            "Logistic Regression and rule engine. Synthetic demo data only; model scores "
            "are uncalibrated and human confirmation is required for every final route."
        ),
        lifespan=lifespan,
    )
    api_app.state.routing_service = routing_service
    api_app.add_middleware(
        CORSMiddleware,
        allow_origins=list(ALLOWED_ORIGINS),
        allow_credentials=False,
        allow_methods=list(ALLOWED_METHODS),
        allow_headers=list(ALLOWED_HEADERS),
    )

    @api_app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Omit raw input values so complaint text or PII is never echoed in error responses.
        safe_details = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Invalid value.")),
                "type": str(err.get("type", "validation_error")),
            }
            for err in exc.errors()
        ]
        payload = ErrorResponse(
            error_code="validation_error",
            message="Invalid request payload.",
            details=safe_details,
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=payload.model_dump(),
        )

    @api_app.exception_handler(ModelNotReadyError)
    async def model_not_ready_handler(
        _request: Request, _exc: ModelNotReadyError
    ) -> JSONResponse:
        payload = ErrorResponse(
            error_code="model_unavailable",
            message="Routing model is not currently available.",
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(),
        )

    @api_app.exception_handler(Exception)
    async def unexpected_exception_handler(
        _request: Request, _exc: Exception
    ) -> JSONResponse:
        payload = ErrorResponse(
            error_code="internal_error",
            message="An unexpected internal error occurred while processing the request.",
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )

    @api_app.get("/health", response_model=HealthResponse, tags=["System"])
    def get_health() -> HealthResponse:
        return routing_service.health()

    @api_app.post(
        "/complaints/classify",
        response_model=ClassifyComplaintResponse,
        responses={
            422: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["Complaints"],
    )
    def classify_complaint(request: ClassifyComplaintRequest) -> ClassifyComplaintResponse:
        return routing_service.classify(request)

    return api_app


app = create_app()
