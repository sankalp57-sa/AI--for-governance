from pathlib import Path
from pydantic import ValidationError
import pytest
from sklearn.pipeline import Pipeline

from api.schemas import ClassifyComplaintRequest, ClassifyComplaintResponse
from api.service import ComplaintRoutingService, ModelNotReadyError
from routing import APP_VERSION
from routing.engine import route_complaint

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_grievance_dataset_v0_7.csv"


def _loaded_service() -> ComplaintRoutingService:
    svc = ComplaintRoutingService(data_path=DATA_PATH)
    svc.load()
    assert svc.is_ready
    return svc


def test_request_schema_accepts_valid_payload():
    req = ClassifyComplaintRequest(
        complaint_text="Garbage has not been collected from our street.",
        threshold=0.55,
        margin_threshold=0.10,
        source_channel="Portal",
    )
    assert req.complaint_text.startswith("Garbage")
    assert req.threshold == 0.55


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"complaint_text": ""},
        {"complaint_text": "   \n\t  "},
        {"complaint_text": 12345},
        {"complaint_text": "x" * 5001},
        {"complaint_text": "No water supply", "threshold": -0.1},
        {"complaint_text": "No water supply", "threshold": 1.2},
        {"complaint_text": "No water supply", "margin_threshold": -0.01},
        {"complaint_text": "No water supply", "margin_threshold": 1.5},
        {"complaint_text": "No water supply", "unexpected_field": "nope"},
    ],
)
def test_request_schema_rejects_invalid_payloads(payload):
    with pytest.raises(ValidationError):
        ClassifyComplaintRequest.model_validate(payload)


def test_service_reuses_existing_engine_without_double_inference(monkeypatch):
    svc = _loaded_service()
    text = "Garbage has not been collected from our street."

    # Parity check against direct route_complaint call.
    expected = route_complaint(svc._model, text, threshold=0.55, margin_threshold=0.10)

    calls = 0
    orig_predict_proba = Pipeline.predict_proba

    def spy_predict_proba(self, X, **kwargs):
        nonlocal calls
        calls += 1
        return orig_predict_proba(self, X, **kwargs)

    monkeypatch.setattr(Pipeline, "predict_proba", spy_predict_proba)

    req = ClassifyComplaintRequest(complaint_text=text, source_channel="Portal")
    resp = svc.classify(req)
    validated = ClassifyComplaintResponse.model_validate(resp.model_dump())

    assert calls == 1
    assert validated.app_version == APP_VERSION
    assert validated.data_classification == "synthetic_demo"
    assert validated.score_is_calibrated is False
    assert validated.suggested_label == expected["suggested_label"]
    assert validated.score == pytest.approx(expected["score"])
    assert validated.review_required == expected["review_required"]
    assert validated.reason_codes == expected["reason_codes"]
    assert validated.explanation.ml_evidence.score_is_calibrated is False
    assert validated.explanation.evidence_nature == "model_and_rule_evidence_not_causal"


def test_service_handles_missing_dataset_and_unloaded_model(tmp_path):
    missing_path = tmp_path / "does_not_exist.csv"
    svc = ComplaintRoutingService(data_path=missing_path)
    svc.load()

    health = svc.health()
    assert svc.is_ready is False
    assert health.status == "degraded"
    assert health.model_loaded is False

    with pytest.raises(ModelNotReadyError):
        svc.classify(ClassifyComplaintRequest(complaint_text="No water supply"))


# FastAPI HTTP endpoint tests run automatically once `fastapi` is installed.
def _get_test_client(service=None):
    fastapi = pytest.importorskip("fastapi", reason="fastapi is not installed in this environment")
    assert fastapi is not None
    from fastapi.testclient import TestClient
    from api.main import create_app

    return TestClient(create_app(service=service), raise_server_exceptions=False)


def test_http_health_ready_and_degraded(tmp_path):
    from datetime import datetime

    svc_ok = _loaded_service()
    with _get_test_client(service=svc_ok) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["app_version"] == APP_VERSION
    assert body["data_classification"] == "synthetic_demo"
    assert isinstance(body["uptime_seconds"], (int, float))
    assert body["uptime_seconds"] >= 0.0
    parsed_ts = datetime.fromisoformat(body["checked_at"])
    assert parsed_ts.tzinfo is not None
    assert body["components"] == {
        "api": "ok",
        "routing_model": "ready",
        "dataset": "available",
    }

    svc_down = ComplaintRoutingService(data_path=tmp_path / "missing.csv")
    with _get_test_client(service=svc_down) as client:
        resp_down = client.get("/health")
    assert resp_down.status_code == 200
    body_down = resp_down.json()
    assert body_down["status"] == "degraded"
    assert body_down["model_loaded"] is False
    assert isinstance(body_down["uptime_seconds"], (int, float))
    assert datetime.fromisoformat(body_down["checked_at"]).tzinfo is not None
    assert body_down["components"] == {
        "api": "ok",
        "routing_model": "unavailable",
        "dataset": "missing",
    }


def test_http_classify_returns_structured_result():
    svc = _loaded_service()
    with _get_test_client(service=svc) as client:
        resp = client.post(
            "/complaints/classify",
            json={"complaint_text": "There is no water supply today", "source_channel": "Phone"},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["source_channel"] == "Phone"
    assert data["score_is_calibrated"] is False
    assert "water_supply" in data["rule_candidates"]
    assert "explanation" in data
    assert data["explanation"]["rule_evidence"]["matched"] is True
    assert data["explanation"]["human_review"]["required"] == data["review_required"]


def test_http_classify_rejects_invalid_input_without_echoing_sensitive_text():
    svc = _loaded_service()
    secret_marker = "SENSITIVE_PHONE_9876543210"
    with _get_test_client(service=svc) as client:
        r_blank = client.post("/complaints/classify", json={"complaint_text": "   "})
        r_bad_thresh = client.post(
            "/complaints/classify",
            json={"complaint_text": secret_marker, "threshold": 2.5},
        )
    assert r_blank.status_code == 422
    assert r_blank.json()["error_code"] == "validation_error"
    assert r_bad_thresh.status_code == 422
    assert secret_marker not in r_bad_thresh.text


def test_http_classify_handles_unloaded_model_and_internal_error(tmp_path):
    svc_down = ComplaintRoutingService(data_path=tmp_path / "missing.csv")
    with _get_test_client(service=svc_down) as client:
        resp_503 = client.post("/complaints/classify", json={"complaint_text": "No water supply"})
    assert resp_503.status_code == 503
    assert resp_503.json()["error_code"] == "model_unavailable"

    class BoomService(ComplaintRoutingService):
        def classify(self, request):
            raise RuntimeError("secret stack detail")

    boom = BoomService(data_path=DATA_PATH)
    boom.load()
    with _get_test_client(service=boom) as client:
        resp_500 = client.post("/complaints/classify", json={"complaint_text": "PII_MARKER_XYZ"})
    assert resp_500.status_code == 500
    assert resp_500.json()["error_code"] == "internal_error"
    assert "secret stack detail" not in resp_500.text
    assert "PII_MARKER_XYZ" not in resp_500.text


@pytest.mark.parametrize(
    "origin",
    [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
)
def test_cors_allows_configured_frontend_origins(origin):
    svc = _loaded_service()
    with _get_test_client(service=svc) as client:
        health_resp = client.get("/health", headers={"Origin": origin})
        classify_resp = client.post(
            "/complaints/classify",
            headers={"Origin": origin},
            json={"complaint_text": "There is no water supply today"},
        )
        validation_resp = client.post(
            "/complaints/classify",
            headers={"Origin": origin},
            json={"complaint_text": "   "},
        )

    for resp, expected_status in (
        (health_resp, 200),
        (classify_resp, 200),
        (validation_resp, 422),
    ):
        assert resp.status_code == expected_status
        assert resp.headers.get("access-control-allow-origin") == origin
        assert resp.headers.get("access-control-allow-credentials") != "true"


@pytest.mark.parametrize(
    "origin",
    [
        "https://evil.example",
        "http://localhost:3000",
        "http://localhost:5173.evil.example",
        "http://127.0.0.1:8000",
    ],
)
def test_cors_rejects_unconfigured_origins(origin):
    svc = _loaded_service()
    with _get_test_client(service=svc) as client:
        health_resp = client.get("/health", headers={"Origin": origin})
        classify_resp = client.post(
            "/complaints/classify",
            headers={"Origin": origin},
            json={"complaint_text": "There is no water supply today"},
        )
        preflight_resp = client.options(
            "/complaints/classify",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )

    assert health_resp.status_code == 200
    assert "access-control-allow-origin" not in health_resp.headers
    assert classify_resp.status_code == 200
    assert "access-control-allow-origin" not in classify_resp.headers
    assert preflight_resp.status_code == 400
    assert "access-control-allow-origin" not in preflight_resp.headers


@pytest.mark.parametrize(
    "origin",
    [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
)
def test_cors_preflight_allows_configured_methods_and_headers(origin):
    svc = _loaded_service()
    with _get_test_client(service=svc) as client:
        classify_preflight = client.options(
            "/complaints/classify",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Accept, Content-Type",
            },
        )
        health_preflight = client.options(
            "/health",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "GET",
            },
        )

    assert classify_preflight.status_code == 200
    assert classify_preflight.headers.get("access-control-allow-origin") == origin
    assert classify_preflight.headers.get("access-control-allow-credentials") != "true"
    allowed_methods = {
        m.strip().upper()
        for m in classify_preflight.headers.get("access-control-allow-methods", "").split(",")
        if m.strip()
    }
    assert {"GET", "POST", "OPTIONS"}.issubset(allowed_methods)
    allowed_headers = {
        h.strip().lower()
        for h in classify_preflight.headers.get("access-control-allow-headers", "").split(",")
        if h.strip()
    }
    assert {"accept", "content-type"}.issubset(allowed_headers)

    assert health_preflight.status_code == 200
    assert health_preflight.headers.get("access-control-allow-origin") == origin
    assert health_preflight.headers.get("access-control-allow-credentials") != "true"


def test_cors_preflight_rejects_disallowed_method_and_header():
    svc = _loaded_service()
    origin = "http://localhost:5173"
    with _get_test_client(service=svc) as client:
        bad_method = client.options(
            "/complaints/classify",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "DELETE",
            },
        )
        bad_header = client.options(
            "/complaints/classify",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "X-Disallowed-Header",
            },
        )

    assert bad_method.status_code == 400
    assert bad_header.status_code == 400
    assert bad_method.headers.get("access-control-allow-credentials") != "true"
    assert bad_header.headers.get("access-control-allow-credentials") != "true"
