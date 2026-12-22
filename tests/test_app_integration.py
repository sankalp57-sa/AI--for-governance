from pathlib import Path
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_streamlit_app_integrates_structured_explanation_without_double_inference(monkeypatch):
    predict_proba_calls = 0
    orig_predict_proba = Pipeline.predict_proba

    def spy_predict_proba(self, X, **kwargs):
        nonlocal predict_proba_calls
        predict_proba_calls += 1
        return orig_predict_proba(self, X, **kwargs)

    monkeypatch.setattr(Pipeline, "predict_proba", spy_predict_proba)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    # Enter a complaint and run analysis once.
    at.text_area[0].set_value("Garbage has not been collected from our street.").run()
    at.button[0].click().run()
    assert not at.exception
    assert predict_proba_calls == 1

    assert "last_result" in at.session_state
    assert "last_explanation" in at.session_state
    exp = at.session_state["last_explanation"]
    assert exp["routing_method"] == "hybrid_agreed"
    assert exp["ml_evidence"]["score_is_calibrated"] is False
    assert len(exp["ml_evidence"]["top_feature_contributions"]) > 0
    assert exp["human_review"]["required"] is True
    assert "below_review_threshold" in exp["human_review"]["reason_codes"]

    markdown_text = "\n".join(el.value for el in at.markdown)
    caption_text = "\n".join(el.value for el in at.caption)
    metric_labels = [el.label for el in at.metric]

    assert "Rule vs. ML agreement" in markdown_text
    assert "Human-review reasons" in markdown_text
    assert "Rule-based evidence" in markdown_text
    assert "ML evidence (uncalibrated scores" in markdown_text
    assert "Top TF-IDF + Logistic Regression token weights" in markdown_text
    assert any("uncalibrated" in lbl.lower() for lbl in metric_labels)
    assert "Score calibrated: False" in caption_text

    # Changing threshold slider re-evaluates once and keeps last_explanation in sync.
    at.sidebar.slider[0].set_value(0.20).run()
    assert not at.exception
    assert predict_proba_calls == 2
    assert at.session_state["last_threshold"] == 0.20
    updated_exp = at.session_state["last_explanation"]
    assert updated_exp["human_review"]["required"] is False
    assert updated_exp["human_review"]["reason_codes"] == ["no_extra_review_triggered_by_demo_policy"]

    # Existing duplicate-search tab continues to work without triggering routing inference.
    at.text_area[1].set_value("Garbage has not been collected").run()
    at.button[1].click().run()
    assert not at.exception
    assert predict_proba_calls == 2
