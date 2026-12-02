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

st.set_page_config(page_title="CarePulse AI Assistant", page_icon="🩺", layout="centered")

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #ECFEFF 0%, #F0F9FF 50%, #F8FAFC 100%);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F766E 0%, #115E59 100%);
    }
    [data-testid="stSidebar"] * {
        color: #F8FAFC !important;
    }
    [data-testid="stSidebar"] button {
        background-color: rgba(255, 255, 255, 0.14) !important;
        border: 1px solid rgba(255, 255, 255, 0.28) !important;
        border-radius: 10px !important;
        text-align: left !important;
    }
    [data-testid="stSidebar"] button:hover {
        background-color: rgba(255, 255, 255, 0.26) !important;
    }
    .carepulse-hero {
        background: linear-gradient(120deg, #0D9488, #0284C7);
        color: white;
        padding: 1.25rem 1.5rem;
        border-radius: 16px;
        margin-bottom: 1rem;
        box-shadow: 0 8px 24px rgba(13, 148, 136, 0.18);
    }
    .carepulse-hero h1 {
        margin: 0;
        font-size: 1.65rem;
        color: white !important;
    }
    .carepulse-hero p {
        margin: 0.35rem 0 0 0;
        opacity: 0.92;
        font-size: 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CONDITIONS = [
    ("Fever", "🌡️"),
    ("Diabetes", "🩸"),
    ("Headache", "🧠"),
    ("Skin Allergies", "🩹"),
    ("Gastric Problems", "🫓"),
    ("Eye Problems", "👁️"),
    ("Cough & Cold", "🤧"),
]

if "conv_id" not in st.session_state:
    st.session_state.conv_id = f"st-{uuid.uuid4().hex[:8]}"
    reset_state(st.session_state.conv_id)

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.title("🩺 CarePulse AI")
    st.caption("Grounded in uploaded clinical reports")
    if st.button("⬅️ Back / New Consultation", use_container_width=True):
        st.session_state.conv_id = f"st-{uuid.uuid4().hex[:8]}"
        reset_state(st.session_state.conv_id)
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("📋 Symptom Check-In")
    for cond, icon in CONDITIONS:
        if st.button(f"{icon} Check {cond}", key=f"sym_{cond}", use_container_width=True):
            st.session_state.queued_prompt = f"I have {cond.lower()} symptoms and need a check-in"
            st.rerun()

    st.divider()
    st.subheader("🥗 Condition-Safe Meal Plan")
    for cond, icon in CONDITIONS:
        if st.button(f"{icon} Meal Plan: {cond}", key=f"meal_{cond}", use_container_width=True):
            st.session_state.queued_prompt = f"What Indian food and fluids should I eat right now for {cond}?"
            st.rerun()

st.markdown(
    """
    <div class="carepulse-hero">
        <h1>🩺 CarePulse Health Assistant</h1>
        <p>Clinical symptom triage, medication safety, and condition-safe Indian meal plans.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

for msg in st.session_state.messages:
    avatar = "🧑" if msg["role"] == "user" else "🩺"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg.get("sources"):
            src_labels = [f"{s.get('source', 'Report')} (p.{s.get('page', 1)})" for s in msg["sources"]]
            st.caption("📄 Sources: " + " | ".join(dict.fromkeys(src_labels)))

prompt = st.chat_input("Describe your symptoms or ask for a meal plan...")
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
            full_reply = "I didn't catch that clearly?could you tell me how high your temperature is or any other symptoms?"
        placeholder.markdown(full_reply)
        if sources:
            src_labels = [f"{s.get('source', 'Report')} (p.{s.get('page', 1)})" for s in sources]
            st.caption("📄 Sources: " + " | ".join(dict.fromkeys(src_labels)))

    st.session_state.messages.append({"role": "assistant", "content": full_reply, "sources": sources})
