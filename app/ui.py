"""
ui.py
MediAgent — Streamlit frontend.
Run with: streamlit run app/ui.py
"""

import streamlit as st
import requests
import time

API_URL = "http://localhost:8000"

# ─── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MediAgent — AI Symptom Analyser",
    page_icon="🏥",
    layout="centered",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { padding-top: 2rem; }
    .stButton > button {
        background-color: #1D9E75;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-size: 1rem;
        font-weight: 600;
        width: 100%;
    }
    .stButton > button:hover { background-color: #0F6E56; }
    .urgency-critical { background:#fee2e2; border-left:4px solid #dc2626; padding:1rem; border-radius:8px; color:#7f1d1d !important; font-weight:600; }
    .urgency-high     { background:#ffedd5; border-left:4px solid #ea580c; padding:1rem; border-radius:8px; color:#7c2d12 !important; font-weight:600; }
    .urgency-moderate { background:#fef9c3; border-left:4px solid #ca8a04; padding:1rem; border-radius:8px; color:#713f12 !important; font-weight:600; }
    .urgency-low      { background:#dcfce7; border-left:4px solid #16a34a; padding:1rem; border-radius:8px; color:#14532d !important; font-weight:600; }
    .result-box { background:#f8fafc; border:1px solid #e2e8f0; border-radius:12px; padding:1.5rem; color:#1a1a1a !important; font-size:15px; line-height:1.7; }
    .disclaimer { background:#eff6ff; border:1px solid #bfdbfe; border-radius:8px; padding:1rem; font-size:0.85rem; color:#1e40af; }
    .step-box { background:#f1f5f9; border-radius:8px; padding:0.8rem 1rem; margin:0.4rem 0; font-size:0.85rem; font-family:monospace; }
</style>
""", unsafe_allow_html=True)


# ─── Header ─────────────────────────────────────────────────────────────────
st.markdown("# 🏥 MediAgent")
st.markdown("**Autonomous AI Symptom Analyser** — Powered by LangChain + Gemini")
st.markdown("---")

# ─── Disclaimer banner ──────────────────────────────────────────────────────
st.markdown("""
<div class="disclaimer">
    ⚠️ <strong>Medical Disclaimer:</strong> MediAgent provides informational guidance only.
    It is NOT a substitute for professional medical advice. Always consult a qualified doctor.
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── Input form ─────────────────────────────────────────────────────────────
with st.form("symptom_form"):
    st.subheader("Describe your symptoms")

    symptoms = st.text_area(
        "What symptoms are you experiencing?",
        placeholder="e.g. I have a high fever, severe headache, pain behind my eyes, and I feel very tired...",
        height=120,
    )

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age (optional)", min_value=1, max_value=120, value=None, step=1)
    with col2:
        gender = st.selectbox("Gender (optional)", ["Prefer not to say", "Male", "Female", "Other"])

    show_steps = st.checkbox("Show AI reasoning steps", value=True)
    submitted = st.form_submit_button("🔍 Analyse Symptoms")


# ─── On submit ──────────────────────────────────────────────────────────────
if submitted:
    if not symptoms.strip():
        st.error("Please describe your symptoms before submitting.")
    else:
        # Check API is running
        try:
            requests.get(f"{API_URL}/health", timeout=3)
        except Exception:
            st.error(
                "⚠️ API server is not running. "
                "Start it with: `uvicorn app.api:app --reload` in a terminal."
            )
            st.stop()

        with st.spinner("🤖 Agent is analysing your symptoms..."):
            progress = st.progress(0)
            for i in range(30):
                time.sleep(0.05)
                progress.progress(i * 3)

            payload = {
                "symptoms": symptoms,
                "age": int(age) if age else None,
                "gender": gender if gender != "Prefer not to say" else None,
            }

            try:
                resp = requests.post(f"{API_URL}/analyze", json=payload, timeout=60)
                progress.progress(100)
                data = resp.json()
            except requests.exceptions.Timeout:
                st.error("Request timed out. The agent is taking too long. Try simpler symptoms.")
                st.stop()
            except Exception as e:
                st.error(f"Request failed: {e}")
                st.stop()

        progress.empty()

        if not data.get("success"):
            st.error(f"Analysis failed: {data.get('analysis', 'Unknown error')}")
        else:
            st.success(f"Analysis complete in {data.get('processing_time_seconds', '?')}s")
            st.markdown("---")

            # ── Urgency badge ────────────────────────────────────────────
            analysis_text = data["analysis"].lower()
            if "critical" in analysis_text:
                urgency_class = "urgency-critical"
                urgency_label = "🚨 CRITICAL — Go to ER immediately"
            elif "high" in analysis_text:
                urgency_class = "urgency-high"
                urgency_label = "🔴 HIGH — See a doctor today"
            elif "moderate" in analysis_text:
                urgency_class = "urgency-moderate"
                urgency_label = "🟡 MODERATE — See a doctor within 48 hours"
            else:
                urgency_class = "urgency-low"
                urgency_label = "🟢 LOW — Manageable at home, monitor closely"

            st.markdown(f'<div class="{urgency_class}"><strong>{urgency_label}</strong></div>',
                        unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

            # ── Main analysis result ─────────────────────────────────────
            st.subheader("📋 Analysis Result")
            st.markdown(
                f'<div class="result-box" style="color:#1a1a1a;">{data["analysis"]}</div>',
                unsafe_allow_html=True,
            )

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Agent reasoning steps ────────────────────────────────────
            if show_steps and data.get("steps"):
                with st.expander("🧠 View AI Reasoning Steps"):
                    for i, step in enumerate(data["steps"], 1):
                        action = step[0] if isinstance(step, (list, tuple)) else step
                        observation = step[1] if isinstance(step, (list, tuple)) and len(step) > 1 else ""
                        st.markdown(
                            f'<div class="step-box">'
                            f'<strong>Step {i}:</strong> '
                            f'{getattr(action, "tool", str(action))}'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        if observation:
                            with st.expander(f"Observation {i}"):
                                st.text(str(observation)[:500])

            # ── Disclaimer footer ────────────────────────────────────────
            st.markdown(
                f'<div class="disclaimer">⚠️ {data["disclaimer"]}</div>',
                unsafe_allow_html=True,
            )

# ─── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## About MediAgent")
    st.markdown("""
MediAgent is an autonomous AI agent that:
1. Receives your symptoms
2. Searches a medical knowledge base
3. Reasons step-by-step using Gemini AI
4. Recommends the right specialist

**Built for:** Brewing Codes 4.0 Hackathon  
**Track:** AI in Healthcare & Digital Well-Being  
**Team:** 3 members  
    """)

    st.markdown("---")
    st.markdown("### Quick test cases")

    test_cases = {
        "🤧 Mild cold": "runny nose, sneezing, mild sore throat, slight fever",
        "🫀 Chest pain": "severe chest pain radiating to left arm, sweating, shortness of breath",
        "🦟 Dengue-like": "high fever, severe headache, pain behind eyes, joint pain, rash",
        "😟 Mental health": "persistent sadness, no interest in activities, fatigue, sleep problems",
    }

    for label, case in test_cases.items():
        if st.button(label):
            st.session_state["prefill"] = case

    st.markdown("---")
    st.markdown("### API")
    st.code("http://localhost:8000/docs", language="text")
