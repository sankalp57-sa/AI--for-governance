from pathlib import Path
import pandas as pd
import streamlit as st
from routing import APP_VERSION
from routing.audit import append_audit_row, build_audit_row, export_safe_audit_csv, load_audit_log
from routing.duplicates import find_similar_complaints
from routing.engine import train_routing_model, route_complaint
from routing.explainability import explain_complaint_routing

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "synthetic_grievance_dataset_v0_7.csv"
AUDIT_PATH = ROOT / "review_audit_log.csv"

st.set_page_config(page_title="Explainable Grievance Routing Assistant", page_icon="🏛️", layout="wide")
st.title("🏛️ Explainable Grievance Routing Assistant")
st.caption(f"Hackathon prototype {APP_VERSION} · Synthetic data only · Not for real municipal use")
st.warning("All examples are synthetic. Metrics are internal demonstrations, not evidence of real-world accuracy. Human confirmation is required before final routing.")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, encoding="utf-8-sig")

@st.cache_resource
def get_model():
    return train_routing_model(load_data())


def analyze_complaint_with_explanation(model, complaint_text: str, threshold: float) -> tuple[dict, dict]:
    """Run route_complaint once and build a structured explanation from that result."""
    routing_result = route_complaint(model, complaint_text, threshold)
    explanation = explain_complaint_routing(
        complaint_text,
        model=model,
        threshold=threshold,
        routing_result=routing_result,
    )
    return routing_result, explanation

df = load_data()
model, metrics = get_model()
with st.sidebar:
    st.header("Routing policy")
    threshold = st.slider("Demo review threshold", 0.20, 0.95, 0.55, 0.05)
    st.caption("Illustrative setting only. The score is not calibrated confidence.")

tab1, tab2, tab3, tab4 = st.tabs(["Try a complaint", "Evaluation snapshot", "Audit log", "Possible duplicates"])

with tab1:
    complaint = st.text_area("Complaint text", placeholder="Example: Nali ka paani sadak par bhar raha hai.")
    channel = st.selectbox("Source channel (demo)", ["Portal", "Phone", "Social media", "In-person", "Other"])
    if st.button("Analyse complaint", type="primary"):
        if not complaint.strip():
            st.error("Enter a complaint first.")
        else:
            routing_result, explanation = analyze_complaint_with_explanation(model, complaint, threshold)
            st.session_state["last_complaint"] = complaint
            st.session_state["last_threshold"] = threshold
            st.session_state["last_result"] = routing_result
            st.session_state["last_explanation"] = explanation
            st.session_state["last_channel"] = channel
            st.session_state.pop("last_saved_signature", None)
    if "last_complaint" in st.session_state and st.session_state.get("last_threshold") != threshold:
        routing_result, explanation = analyze_complaint_with_explanation(
            model, st.session_state["last_complaint"], threshold
        )
        st.session_state["last_threshold"] = threshold
        st.session_state["last_result"] = routing_result
        st.session_state["last_explanation"] = explanation
    result = st.session_state.get("last_result")
    if result:
        explanation_data = st.session_state.get("last_explanation")
        if explanation_data is None:
            explanation_data = explain_complaint_routing(
                result.get("original_complaint", ""),
                model=model,
                threshold=threshold,
                routing_result=result,
            )
            st.session_state["last_explanation"] = explanation_data
        st.subheader("Routing recommendation")
        if result["suggested_label"] is None:
            st.error("No usable complaint text. Enter a complaint to continue.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Suggested department", result["suggested_label"].replace("_", " ").title())
            c2.metric("Top model score (uncalibrated, not confidence)", f"{result['score']:.3f}")
            c3.metric("Routing method", explanation_data["routing_method"].replace("_", " ").title())
            if result["review_required"]:
                st.error("Human review required before routing.")
            else:
                st.success("No review trigger fired under the demo policy. Staff confirmation is still required.")
            st.write("**Why was this suggested?**")
            st.write(explanation_data.get("summary") or result.get("explanation", "No explanation available."))
            agreement = explanation_data["rule_ml_agreement"]
            st.write("**Rule vs. ML agreement**")
            st.write(f"`{agreement['status']}` — {agreement['detail']}")
            st.write("**Human-review reasons**")
            for reason in explanation_data["human_review"]["reasons"]:
                st.write(f"- `{reason['code']}` ({reason['condition']}): {reason['detail']}")
            st.write("**Rule-based evidence**")
            rule_ev = explanation_data["rule_evidence"]
            if rule_ev["matched_rules"]:
                for rule_item in rule_ev["matched_rules"]:
                    st.write(
                        f"- {rule_item['rule_name'].replace('_', ' ').title()}: "
                        f"matched phrase(s) {', '.join(rule_item['matched_phrases'])}"
                    )
            else:
                st.write("No configured rule phrase matched. This does not mean the complaint is invalid.")
            if rule_ev["vague_phrases_matched"]:
                st.write(f"- Vague phrase(s) matched: {', '.join(rule_ev['vague_phrases_matched'])}")
            ml_ev = explanation_data["ml_evidence"]
            st.write("**ML evidence (uncalibrated scores — not calibrated confidence)**")
            if ml_ev["second_department"] is not None and ml_ev["score_margin"] is not None:
                st.caption(
                    f"Runner-up: `{ml_ev['second_department']}` ({ml_ev['second_score']:.3f}) · "
                    f"Top-two score margin: {ml_ev['score_margin']:.3f} · Score calibrated: {ml_ev['score_is_calibrated']}"
                )
            st.write("**Alternative model suggestions (uncalibrated scores)**")
            st.dataframe(pd.DataFrame(ml_ev["alternatives"]), use_container_width=True, hide_index=True)
            st.write("**Top TF-IDF + Logistic Regression token weights (not causal)**")
            if ml_ev["top_feature_contributions"]:
                st.dataframe(pd.DataFrame(ml_ev["top_feature_contributions"]), use_container_width=True, hide_index=True)
            st.caption(ml_ev["evidence_note"])
            st.caption(explanation_data["policy_note"])
            labels = sorted(model.named_steps["clf"].classes_)
            default_label = result["suggested_label"] if result["suggested_label"] in labels else labels[0]
            chosen = st.selectbox("Staff-confirmed label", labels, index=labels.index(default_label))
            reviewer = st.text_input("Reviewer demo ID (do not enter real personal identifiers)", value="demo-reviewer-1")
            note = st.text_input("Review note / reason for correction (optional)")
            if st.button("Save human decision"):
                submission_signature = (
                    result.get("original_complaint", ""),
                    st.session_state.get("last_channel", "Other"),
                    chosen,
                    reviewer,
                    note,
                )
                if st.session_state.get("last_saved_signature") == submission_signature:
                    st.info("This exact decision was already saved for the current analysis.")
                else:
                    row = build_audit_row(
                        result=result,
                        source_channel=st.session_state.get("last_channel", "Other"),
                        human_decision=chosen,
                        reviewer_demo_id=reviewer,
                        review_note=note,
                        model_version=f"{APP_VERSION}-hybrid-tfidf-logreg",
                    )
                    append_audit_row(AUDIT_PATH, row)
                    st.session_state["last_saved_signature"] = submission_signature
                    st.success("Human decision saved to the local demo audit log.")
                    st.caption("This does not submit a complaint to any municipality.")

with tab2:
    c1, c2, c3 = st.columns(3)
    c1.metric("Held-out test rows", metrics["test_rows"])
    c2.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    c3.metric("Macro-F1", f"{metrics['macro_f1']:.3f}")
    st.caption("Random stratified split of the small synthetic dataset. These results are not a real-world performance estimate.")
    report_df = pd.DataFrame(metrics["report"]).T
    st.dataframe(report_df, use_container_width=True)
    st.write("Dataset label counts")
    st.bar_chart(df["label"].value_counts())

with tab3:
    audit = load_audit_log(AUDIT_PATH)
    if not audit.empty:
        st.dataframe(audit, use_container_width=True)
        st.download_button("Download audit CSV", export_safe_audit_csv(audit), "review_audit_log.csv", "text/csv")
    else:
        st.info("No review decisions saved yet. Analyse a complaint and save a staff decision in the first tab.")

with tab4:
    st.subheader("Possible duplicate complaint candidates")
    st.caption("Similarity compares against synthetic examples only. It is a review aid, not proof of duplication.")
    query = st.text_area("Complaint to compare", key="duplicate_query", placeholder="Enter complaint text")
    sim_threshold = st.slider("Similarity threshold", 0.10, 0.90, 0.35, 0.05, key="sim_threshold")
    if st.button("Find similar examples"):
        if not query.strip():
            st.error("Enter a complaint to compare.")
        else:
            candidates = find_similar_complaints(df, query, threshold=sim_threshold, top_k=5)
            if candidates.empty:
                st.info("No candidates exceeded this threshold. This does not prove no duplicate exists.")
            else:
                st.dataframe(candidates, use_container_width=True, hide_index=True)
                st.warning("Human review required. Do not automatically merge or close complaints.")

st.divider()
st.caption("Limitations: small hand-authored synthetic dataset; illustrative categories; no authentication or production privacy controls; keyword rules are incomplete; scores may be poorly calibrated; staff review is mandatory.")
