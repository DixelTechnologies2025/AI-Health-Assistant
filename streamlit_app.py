import os
import uuid
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

for key in ("GROQ_API_KEY", "GROQ_CHAT_MODEL", "EMBED_PROVIDER", "CHROMA_STORE_PATH"):
    if key in st.secrets and not os.getenv(key):
        os.environ[key] = str(st.secrets[key])

os.environ.setdefault("EMBED_PROVIDER", "fastembed")
os.environ.setdefault("CHROMA_STORE_PATH", "data/chroma_db")

from backend.chat.conversation_state import reset_state
from backend.chat.pipeline import run_pipeline

st.set_page_config(
    page_title="CarePulse AI - Clinical Health Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom CSS replicating the CarePulse Angular design system
st.markdown(
    """
    <style>
    /* Soft clinical mint-sky background & clean typography */
    .stApp {
        background: linear-gradient(135deg, #F2FBF9 0%, #F4F9FB 50%, #F8FAFC 100%);
        color: #0F172A;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
    }
    .block-container {
        max-width: 1180px !important;
        padding-top: 1.1rem !important;
        padding-bottom: 3rem !important;
    }

    /* Top Navigation Bar */
    .cp-topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: rgba(255, 255, 255, 0.92);
        backdrop-filter: blur(10px);
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 0.7rem 1.25rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    .cp-brand {
        display: flex;
        align-items: center;
        gap: 0.7rem;
    }
    .cp-logo-box {
        width: 36px;
        height: 36px;
        border-radius: 10px;
        background: linear-gradient(135deg, #0D9488, #0F766E);
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 1.15rem;
    }
    .cp-brand-title {
        font-weight: 700;
        font-size: 0.98rem;
        color: #0F172A;
        line-height: 1.15;
    }
    .cp-brand-sub {
        font-size: 0.74rem;
        color: #64748B;
    }
    .cp-live-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        background: #ECFDF5;
        color: #047857;
        border: 1px solid #A7F3D0;
        border-radius: 999px;
        padding: 0.2rem 0.65rem;
        font-size: 0.75rem;
        font-weight: 600;
        margin-left: 0.5rem;
    }
    .cp-live-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #10B981;
    }
    .cp-user-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 999px;
        padding: 0.25rem 0.75rem 0.25rem 0.3rem;
        font-size: 0.82rem;
        font-weight: 600;
        color: #1E293B;
    }
    .cp-avatar {
        width: 26px;
        height: 26px;
        border-radius: 50%;
        background: #0F172A;
        color: #FFFFFF;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.7rem;
        font-weight: 700;
    }

    /* Left Hero Column */
    .cp-lang-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: #E6F7F4;
        color: #0F766E;
        border: 1px solid #CCFBF1;
        border-radius: 999px;
        padding: 0.28rem 0.8rem;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.9rem;
    }
    .cp-hero-title {
        font-size: 2.35rem;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.02em;
        margin: 0 0 0.65rem 0;
        line-height: 1.15;
    }
    .cp-hero-title span {
        color: #0D9488;
    }
    .cp-hero-desc {
        font-size: 0.96rem;
        color: #475569;
        line-height: 1.6;
        margin-bottom: 1.35rem;
        max-width: 470px;
    }

    /* Active Patient Context Card */
    .cp-context-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0D9488;
        border-radius: 14px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.95rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
        max-width: 470px;
    }
    .cp-context-label {
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: #64748B;
        text-transform: uppercase;
        margin-bottom: 0.55rem;
    }
    .cp-context-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .cp-ctx-pill-teal {
        background: #CCFBF1;
        color: #0F766E;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 0.25rem 0.7rem;
        border-radius: 8px;
    }
    .cp-ctx-pill-gray {
        background: #F1F5F9;
        color: #334155;
        font-size: 0.8rem;
        font-weight: 500;
        padding: 0.25rem 0.7rem;
        border-radius: 8px;
    }

    /* Emergency Warning Box */
    .cp-emergency-box {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-radius: 12px;
        padding: 0.75rem 1rem;
        font-size: 0.82rem;
        color: #92400E;
        max-width: 470px;
        display: flex;
        align-items: center;
        gap: 0.55rem;
    }

    /* Right Column Action Cards & Condition Pills */
    .cp-section-label {
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: #64748B;
        text-transform: uppercase;
        margin: 1rem 0 0.6rem 0;
    }
    div.stButton > button {
        background: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 14px !important;
        padding: 0.75rem 1rem !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03) !important;
        transition: all 0.15s ease !important;
    }
    div.stButton > button:hover {
        border-color: #0D9488 !important;
        background: #F0FDFA !important;
        color: #0F766E !important;
        transform: translateY(-1px);
    }

    /* Footer Disclaimer */
    .cp-footer-note {
        text-align: center;
        font-size: 0.76rem;
        color: #64748B;
        margin-top: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CONDITIONS = [
    "Fever",
    "Diabetes",
    "Headache",
    "Skin Allergies",
    "Gastric Problems",
    "Eye Problems",
    "Cough & Cold",
]

# Initialize session state
if "conv_id" not in st.session_state:
    st.session_state.conv_id = f"st-{uuid.uuid4().hex[:8]}"
    reset_state(st.session_state.conv_id)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "history_sessions" not in st.session_state:
    st.session_state.history_sessions = []

if "active_view" not in st.session_state:
    st.session_state.active_view = "Consultation"

if "active_drawer" not in st.session_state:
    st.session_state.active_drawer = None

if "patient_name" not in st.session_state:
    st.session_state.patient_name = "Guest"

if "patient_age" not in st.session_state:
    st.session_state.patient_age = "Not set"

if "patient_sex" not in st.session_state:
    st.session_state.patient_sex = "Not set"

if "patient_allergies" not in st.session_state:
    st.session_state.patient_allergies = "None reported"

if "language" not in st.session_state:
    st.session_state.language = "Simple English"


def start_new_consultation():
    if st.session_state.messages:
        first_q = st.session_state.messages[0]["content"][:48]
        st.session_state.history_sessions.insert(
            0, {"title": first_q, "count": len(st.session_state.messages)}
        )
    st.session_state.conv_id = f"st-{uuid.uuid4().hex[:8]}"
    reset_state(st.session_state.conv_id)
    st.session_state.messages = []
    st.session_state.active_drawer = None
    st.session_state.active_view = "Consultation"


# Top Navigation Bar
st.markdown(
    f"""
    <div class="cp-topbar">
        <div class="cp-brand">
            <div class="cp-logo-box">+</div>
            <div>
                <div class="cp-brand-title">CarePulse AI <span class="cp-live-pill"><span class="cp-live-dot"></span>Live</span></div>
                <div class="cp-brand-sub">Clinical Health Assistant</div>
            </div>
        </div>
        <div style="display:flex; align-items:center; gap:0.75rem;">
            <span style="font-size:0.8rem; color:#475569; font-weight:500;">{st.session_state.language}</span>
            <div class="cp-user-chip">
                <span class="cp-avatar">{st.session_state.patient_name[:2].upper()}</span>
                <span>{st.session_state.patient_name}</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Navigation Pills Row
nav_c1, nav_c2, nav_c3, nav_c4, nav_c5 = st.columns([1.2, 1.3, 1.3, 1.2, 2.0])
with nav_c1:
    if st.button("⬅️ Back / Home", key="nav_back", use_container_width=True):
        start_new_consultation()
        st.rerun()
with nav_c2:
    if st.button("🩺 Consultation", key="nav_consult", use_container_width=True):
        st.session_state.active_view = "Consultation"
        st.rerun()
with nav_c3:
    hist_count = len(st.session_state.history_sessions)
    if st.button(f"🕒 History ({hist_count})", key="nav_hist", use_container_width=True):
        st.session_state.active_view = "History"
        st.rerun()
with nav_c4:
    if st.button("👤 Profile", key="nav_prof", use_container_width=True):
        st.session_state.active_view = "Profile"
        st.rerun()
with nav_c5:
    lang_choice = st.selectbox(
        "Language",
        ["Simple English", "Telugu (??????)", "Hindi (?????)"],
        index=["Simple English", "Telugu (??????)", "Hindi (?????)"].index(st.session_state.language),
        label_visibility="collapsed",
    )
    if lang_choice != st.session_state.language:
        st.session_state.language = lang_choice
        st.rerun()

# VIEW 1: PROFILE EDITOR
if st.session_state.active_view == "Profile":
    st.subheader("👤 Active Patient Context")
    with st.form("profile_form"):
        name_in = st.text_input("Name", value="" if st.session_state.patient_name == "Guest" else st.session_state.patient_name)
        age_in = st.text_input("Age", value="" if st.session_state.patient_age == "Not set" else st.session_state.patient_age)
        sex_opts = ["Not set", "Male", "Female", "Other"]
        sex_in = st.selectbox("Sex", sex_opts, index=sex_opts.index(st.session_state.patient_sex) if st.session_state.patient_sex in sex_opts else 0)
        allergy_in = st.text_input("Known Allergies", value=st.session_state.patient_allergies)
        if st.form_submit_button("Save Context"):
            st.session_state.patient_name = name_in.strip() or "Guest"
            st.session_state.patient_age = age_in.strip() or "Not set"
            st.session_state.patient_sex = sex_in
            st.session_state.patient_allergies = allergy_in
            st.session_state.active_view = "Consultation"
            st.rerun()

# VIEW 2: CONSULTATION HISTORY
elif st.session_state.active_view == "History":
    st.subheader("🕒 Recent Consultations")
    if not st.session_state.history_sessions:
        st.info("No completed consultations in this browser session yet.")
    else:
        for idx, item in enumerate(st.session_state.history_sessions, 1):
            st.markdown(f"**{idx}. {item['title']}** ? {item['count']} messages")

# VIEW 3: MAIN CONSULTATION (HOME OR ACTIVE CHAT)
else:
    if not st.session_state.messages:
        left_col, right_col = st.columns([1.08, 1.0], gap="large")

        with left_col:
            st.markdown(
                f'<div class="cp-lang-badge">● Personalized for {st.session_state.language}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<h1 class="cp-hero-title">Hello, <span>{st.session_state.patient_name}</span></h1>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<p class="cp-hero-desc">Start a calm, step-by-step symptom check-in, ask for condition-safe Indian meals, or upload a report or skin photo for clear explanations.</p>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="cp-context-card">
                    <div class="cp-context-label">ACTIVE PATIENT CONTEXT</div>
                    <div class="cp-context-pills">
                        <span class="cp-ctx-pill-teal">{st.session_state.patient_age} • {st.session_state.patient_sex}</span>
                        <span class="cp-ctx-pill-gray">Allergies: {st.session_state.patient_allergies}</span>
                    </div>
                </div>
                <div class="cp-emergency-box">
                    <span>⚠️</span>
                    <span>For chest pain, trouble breathing, or severe symptoms, call <strong>112 / 108</strong> immediately.</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with right_col:
            if st.button(
                "🌡️  Symptom Check-In - Choose your symptom to start step-by-step triage",
                key="tile_symptom",
                use_container_width=True,
            ):
                st.session_state.active_drawer = (
                    None if st.session_state.active_drawer == "symptom" else "symptom"
                )
                st.rerun()

            if st.session_state.active_drawer == "symptom":
                s_cols = st.columns(2)
                for i, cond in enumerate(CONDITIONS):
                    with s_cols[i % 2]:
                        if st.button(f"🩺 {cond}", key=f"drawer_sym_{cond}", use_container_width=True):
                            st.session_state.queued_prompt = f"I have {cond.lower()} symptoms and need a check-in"
                            st.rerun()

            if st.button(
                "🥗  Condition-Safe Meal Plan - Tailored Indian meals & fluids right now",
                key="tile_meal",
                use_container_width=True,
            ):
                st.session_state.active_drawer = (
                    None if st.session_state.active_drawer == "meal" else "meal"
                )
                st.rerun()

            if st.session_state.active_drawer == "meal":
                m_cols = st.columns(2)
                for i, cond in enumerate(CONDITIONS):
                    with m_cols[i % 2]:
                        if st.button(f"🍲 {cond} Diet", key=f"drawer_meal_{cond}", use_container_width=True):
                            st.session_state.queued_prompt = (
                                f"What Indian food and fluids should I eat right now for {cond}?"
                            )
                            st.rerun()

            if st.button(
                "📄  Skin Photo & Lab Review - Upload a lab report, rash photo, or prescription",
                key="tile_upload",
                use_container_width=True,
            ):
                st.session_state.active_drawer = (
                    None if st.session_state.active_drawer == "upload" else "upload"
                )
                st.rerun()

            if st.session_state.active_drawer == "upload":
                uploaded = st.file_uploader(
                    "Upload Report / Prescription / Skin Photo",
                    type=["png", "jpg", "jpeg", "pdf", "txt"],
                    key="cp_uploader",
                )
                if uploaded is not None:
                    st.info(f"Attached `{uploaded.name}`. Describe what you want CarePulse AI to explain below.")

            st.markdown('<div class="cp-section-label">QUICK START BY CONDITION</div>', unsafe_allow_html=True)
            q_cols = st.columns(3)
            for idx, cond in enumerate(CONDITIONS):
                with q_cols[idx % 3]:
                    if st.button(cond, key=f"qs_{cond}", use_container_width=True):
                        st.session_state.queued_prompt = f"I have {cond.lower()} symptoms and need a check-in"
                        st.rerun()

    # Render Active Conversation Messages
    for msg in st.session_state.messages:
        avatar = "🧑" if msg["role"] == "user" else "🩺"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg.get("sources"):
                src_labels = [f"{s.get('source', 'Report')} (p.{s.get('page', 1)})" for s in msg["sources"]]
                st.caption("📄 Sources: " + " | ".join(dict.fromkeys(src_labels)))

    # Bottom Chat Input
    prompt = st.chat_input("Describe symptoms, temperature, or question...")
    if "queued_prompt" in st.session_state:
        prompt = st.session_state.pop("queued_prompt")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt)

        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]]

        with st.chat_message("assistant", avatar="🩺"):
            placeholder = st.empty()
            full_reply = ""
            sources = []
            with st.spinner("Checking clinical reports..."):
                for ev in run_pipeline(prompt, history, conversation_id=st.session_state.conv_id):
                    ev_type = ev.get("type")
                    if ev_type == "token":
                        full_reply += ev.get("text", "")
                        placeholder.markdown(full_reply + "?")
                    elif ev_type == "sources":
                        sources = ev.get("sources", [])
            if not full_reply.strip():
                full_reply = "I didn't catch that clearly?could you share a few more details about your symptoms?"
            placeholder.markdown(full_reply)
            if sources:
                src_labels = [f"{s.get('source', 'Report')} (p.{s.get('page', 1)})" for s in sources]
                st.caption("📄 Sources: " + " | ".join(dict.fromkeys(src_labels)))

        st.session_state.messages.append({"role": "assistant", "content": full_reply, "sources": sources})
        st.rerun()

st.markdown(
    '<div class="cp-footer-note">Informational health guidance only ? not a medical diagnosis. Emergency: <strong>112 / 108</strong></div>',
    unsafe_allow_html=True,
)
