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

st.set_page_config(page_title="CarePulse AI Assistant", page_icon=":stethoscope:", layout="centered")

CONDITIONS = [
    "Fever",
    "Diabetes",
    "Headache",
    "Skin Allergies",
    "Gastric Problems",
    "Eye Problems",
    "Cough & Cold",
]

if "conv_id" not in st.session_state:
    st.session_state.conv_id = f"st-{uuid.uuid4().hex[:8]}"
    reset_state(st.session_state.conv_id)

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.title("CarePulse AI")
    st.caption("Grounded in uploaded clinical reports")
    if st.button("Back / New Consultation", use_container_width=True):
        st.session_state.conv_id = f"st-{uuid.uuid4().hex[:8]}"
        reset_state(st.session_state.conv_id)
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("Symptom Check-In")
    for cond in CONDITIONS:
        if st.button(f"Check {cond}", key=f"sym_{cond}", use_container_width=True):
            st.session_state.queued_prompt = f"I have {cond.lower()} symptoms and need a check-in"
            st.rerun()

    st.divider()
    st.subheader("Condition-Safe Meal Plan")
    for cond in CONDITIONS:
        if st.button(f"Meal Plan: {cond}", key=f"meal_{cond}", use_container_width=True):
            st.session_state.queued_prompt = f"What Indian food and fluids should I eat right now for {cond}?"
            st.rerun()

st.title("CarePulse Health Assistant")
st.caption("Ask about your symptoms, medications, or condition-safe Indian meals.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            src_labels = [f"{s.get('source', 'Report')} (p.{s.get('page', 1)})" for s in msg["sources"]]
            st.caption("Sources: " + " | ".join(dict.fromkeys(src_labels)))

prompt = st.chat_input("Describe your symptoms or ask for a meal plan...")
if "queued_prompt" in st.session_state:
    prompt = st.session_state.pop("queued_prompt")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]]

    with st.chat_message("assistant"):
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
            st.caption("Sources: " + " | ".join(dict.fromkeys(src_labels)))

    st.session_state.messages.append({"role": "assistant", "content": full_reply, "sources": sources})
