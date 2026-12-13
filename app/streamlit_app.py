"""Streamlit front-desk app for the Inquiry Triage Agent (Boston Career Consultants).

Run locally:   streamlit run app/streamlit_app.py
Streamlit Cloud: main file path = app/streamlit_app.py (or the root streamlit_app.py shim)
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CONFIDENCE_THRESHOLD, EVAL_SUMMARY_PATH, ROUTING_MAP  # noqa: E402
from src.pipeline import InquiryTriageAgent, flatten_record  # noqa: E402

st.set_page_config(page_title="Inquiry Triage Agent | Boston Career Consultants", page_icon="🎓", layout="wide")

SAMPLES = {
    "🎓 Study": "mujhe UK mein masters karna hai, IELTS 6.5, CGPA 3.2 aur budget 20 lakh hai. konsi university best hai?",
    "🛂 Visa": "Sir mera Canada ka study visa refuse ho gaya hai, dobara apply kar sakte hain?",
    "📝 IELTS": "IELTS ki weekend classes kab se start ho rahi hain? mera 6 band hai aur 7 chahiye",
    "📄 Documents": "SOP aur recommendation letters ka format bhej dein, HEC attestation bhi karwani hai",
    "💳 Fees/Payment": "Maine 25,000 bank transfer kar diye hain, receipt bhej dein please",
    "🏢 Branch/Other": "Lahore branch Saturday ko kitne baje tak khuli hoti hai?",
    "❓ Ambiguous (low confidence)": "mera case ka kya bana?",
    "⚠️ Invalid input": "🙏🙏🙏 ???",
}
AGENT_COLORS = {"Study Admissions Agent": "#2563eb", "Visa Counsellor Agent": "#7c3aed", "IELTS Prep Agent": "#059669",
                "Documentation Agent": "#d97706", "Finance / Fee Desk": "#dc2626", "Front Desk / General Support": "#475569"}

st.markdown("""
<style>
.badge {display:inline-block;padding:6px 14px;border-radius:999px;color:#fff;font-weight:600;font-size:0.95rem;}
.card {border:1px solid rgba(128,128,128,.25);border-radius:12px;padding:14px 16px;margin-bottom:8px;}
.card h4 {margin:0 0 4px 0;font-size:0.8rem;color:#6b7280;text-transform:uppercase;letter-spacing:.04em;}
.card p {margin:0;font-size:1.25rem;font-weight:600;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model...")
def get_agent() -> InquiryTriageAgent:
    """Load the saved model once per server process (no retraining)."""
    return InquiryTriageAgent()


@st.cache_data
def get_benchmarks() -> dict:
    try:
        return json.loads(EVAL_SUMMARY_PATH.read_text())
    except (OSError, ValueError):
        return {}


def card(label: str, value) -> str:
    return f"<div class='card'><h4>{label}</h4><p>{value if value not in (None, '') else '—'}</p></div>"


def render_result(rec: dict) -> None:
    """Show one triage record: intent, confidence, route, review flag, profile and JSON."""
    if rec["status"] == "invalid_input":
        st.error(f"**Invalid input:** {rec['error']} The message was sent to the front desk for a human to read.")
    elif rec["needs_human_review"]:
        st.warning(f"⚠️ **Needs Human Review** — {rec['review_reason']} Please confirm the intent before forwarding.")
    else:
        st.success(f"✅ Auto-routed with confidence {rec['confidence']:.0%}.")
    for w in rec.get("warnings", []):
        st.info(w)

    c1, c2, c3 = st.columns([1.1, 1.3, 1])
    with c1:
        st.markdown(card("Predicted intent", rec["intent"]), unsafe_allow_html=True)
    with c2:
        color = AGENT_COLORS.get(rec["routed_agent"], "#475569")
        st.markdown(f"<div class='card'><h4>Routed to</h4><span class='badge' style='background:{color}'>{rec['routed_agent']}</span></div>",
                    unsafe_allow_html=True)
    with c3:
        st.markdown(card("Latency", f"{rec['latency_ms']:.1f} ms"), unsafe_allow_html=True)

    st.markdown(f"**Confidence:** {rec['confidence']:.1%} (review threshold {CONFIDENCE_THRESHOLD:.0%})")
    st.progress(min(max(float(rec["confidence"]), 0.0), 1.0))
    if rec.get("probabilities"):
        with st.expander("Probability for every intent"):
            probs = pd.DataFrame({"Intent": list(rec["probabilities"]), "Probability": list(rec["probabilities"].values())})
            st.bar_chart(probs, x="Intent", y="Probability", horizontal=True)

    st.subheader("Extracted student profile")
    p = rec["profile"]
    p1, p2, p3, p4 = st.columns(4)
    p1.markdown(card("IELTS band", p["ielts_band"]), unsafe_allow_html=True)
    p2.markdown(card("GPA / %", p["gpa"]), unsafe_allow_html=True)
    p3.markdown(card("Destination country", p["destination_country"]), unsafe_allow_html=True)
    p4.markdown(card("Budget", p["budget_display"]), unsafe_allow_html=True)

    st.subheader("Structured JSON record")
    st.json(rec, expanded=False)
    st.download_button("⬇️ Download JSON", data=json.dumps(rec, indent=2, ensure_ascii=False),
                       file_name=f"{rec['message_id']}.json", mime="application/json")


def sidebar(bench: dict, agent: InquiryTriageAgent) -> None:
    with st.sidebar:
        st.header("🎓 Inquiry Triage Agent")
        st.caption("Boston Career Consultants · front-desk assistant")
        md = agent.metadata
        st.markdown(f"**Model:** {md.get('model_name', 'n/a')} v{md.get('model_version', '')}  \n"
                    f"**Features:** {md.get('hyperparameters', {}).get('features', '')}  \n"
                    f"**Review threshold:** confidence < {CONFIDENCE_THRESHOLD:.2f}")
        if bench:
            prod = bench.get("production", {})
            lat = bench.get("latency", {})
            st.subheader("Benchmark (offline evaluation)")
            m1, m2 = st.columns(2)
            m1.metric("Test macro-F1", f"{prod.get('test', {}).get('macro_f1', 0):.2f}")
            m2.metric("Unseen macro-F1", f"{prod.get('unseen', {}).get('macro_f1', 0):.2f}")
            m3, m4 = st.columns(2)
            m3.metric("Extraction (unseen)", f"{bench.get('extraction', {}).get('unseen', {}).get('overall_exact_match_all_rows', 0):.0%}")
            m4.metric("p95 latency", f"{lat.get('p95_ms', 0):.0f} ms")
        st.subheader("Routing legend")
        for intent, agent_name in ROUTING_MAP.items():
            color = AGENT_COLORS.get(agent_name, "#475569")
            st.markdown(f"<span class='badge' style='background:{color};font-size:.75rem'>{intent}</span> → {agent_name}",
                        unsafe_allow_html=True)
        st.divider()
        st.caption("⚠️ Predictions can be wrong. Low-confidence messages are flagged for a human. "
                   "Do not use this tool for visa, legal or financial decisions. All demo data is synthetic.")


def single_tab(agent: InquiryTriageAgent) -> None:
    st.markdown("Paste a WhatsApp/Instagram inquiry (English, Roman Urdu or mixed) or click a sample.")
    cols = st.columns(4)
    for i, (label, text) in enumerate(SAMPLES.items()):
        if cols[i % 4].button(label, width="stretch", key=f"sample_{i}"):
            st.session_state["message"] = text
    message = st.text_area("Incoming message", key="message", height=110,
                           placeholder="e.g. mujhe Canada mein MS karna hai, IELTS 7, budget 30 lakh")
    if st.button("🔎 Triage message", type="primary"):
        st.session_state["last_record"] = agent.triage(message)
    if "last_record" in st.session_state:
        render_result(st.session_state["last_record"])


def batch_tab(agent: InquiryTriageAgent) -> None:
    st.markdown("Upload a CSV with a **message** column (optional **id** column). Every row is triaged.")
    template = pd.DataFrame({"id": ["m1", "m2"], "message": [SAMPLES["🎓 Study"], SAMPLES["💳 Fees/Payment"]]})
    st.download_button("Download CSV template", template.to_csv(index=False), "triage_template.csv", "text/csv")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is None:
        return
    try:
        df = pd.read_csv(up, dtype=str, keep_default_na=False)
    except Exception as exc:  # malformed upload
        st.error(f"Could not read the CSV: {exc}")
        return
    if "message" not in df.columns:
        st.error("The CSV must contain a column named 'message'.")
        return
    if len(df) > 2000:
        st.warning("Only the first 2000 rows are processed.")
        df = df.head(2000)
    ids = df["id"].tolist() if "id" in df.columns else None
    records = agent.triage_batch(df["message"].tolist(), ids)
    out = pd.DataFrame([flatten_record(r) for r in records])
    n_review = int(out["needs_human_review"].sum())
    a, b, c = st.columns(3)
    a.metric("Messages", len(out))
    b.metric("Needs human review", n_review)
    c.metric("Mean latency", f"{out['latency_ms'].mean():.1f} ms")
    st.dataframe(out, width="stretch", hide_index=True)
    st.bar_chart(out["routed_agent"].value_counts())
    buf = io.StringIO()
    out.to_csv(buf, index=False)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download results CSV", buf.getvalue(), "triage_results.csv", "text/csv")
    d2.download_button("⬇️ Download results JSON", json.dumps(records, indent=2, ensure_ascii=False),
                       "triage_results.json", "application/json")


def about_tab(bench: dict) -> None:
    st.markdown("""
**What it does.** The agent reads a student inquiry, predicts one of 6 intents, routes it to the right desk,
extracts IELTS band, GPA, destination country and budget, and flags uncertain cases (confidence < 0.60) for a human.

**How it works.** Roman-Urdu spelling normalisation → TF-IDF word + character n-grams → calibrated Linear SVM
for intent; regular-expression rules for the profile fields.

**Limits.** Trained on 630 synthetic messages; accuracy is lower on unusual phrasing (unseen-template macro-F1 shown
in the sidebar). Urdu script, voice notes and images are not supported. Always check flagged messages.
""")
    if bench:
        rows = [{"Model": k, "Val F1": v["val"]["macro_f1"], "Test F1": v["test"]["macro_f1"], "Unseen F1": v["unseen"]["macro_f1"]}
                for k, v in bench.get("models", {}).items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def main() -> None:
    agent = get_agent()
    bench = get_benchmarks()
    sidebar(bench, agent)
    st.title("Inquiry Triage Agent")
    st.caption("Roman-Urdu / English inquiry classification and profile extraction for a study-abroad consultancy")
    t1, t2, t3 = st.tabs(["✉️ Single message", "📂 Batch CSV", "ℹ️ About & limits"])
    with t1:
        single_tab(agent)
    with t2:
        batch_tab(agent)
    with t3:
        about_tab(bench)


main()
