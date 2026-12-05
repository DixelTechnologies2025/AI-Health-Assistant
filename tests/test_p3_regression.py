import uuid
from dotenv import load_dotenv
load_dotenv()

from backend.chat.conversation_state import (
    get_or_create_state,
    reset_state,
    update_state_from_turn,
)
from backend.chat.generator import _safe_api_fallback
from backend.chat.pipeline import _check_direct_safety_question, run_pipeline
import chromadb


def test_p3_telugu_roman_fallback_responses():
    assert "emergency" in _safe_api_fallback("URGENT_ADVICE", "active_topic: fever", "Reply in Telugu").lower()
    assert "khichdi" in _safe_api_fallback("NUTRITION_PLAN", "active_topic: fever", "Reply in Telugu").lower()
    assert "home remedies" in _safe_api_fallback("COMPLETE_GUIDANCE", "active_topic: fever", "Reply in Telugu").lower()


def test_p3_api_failure_fallback_english():
    assert "tension-type headache" in _safe_api_fallback("COMPLETE_GUIDANCE", "active_topic: headache").lower()
    assert "food suggestions" in _safe_api_fallback("FOLLOW_UP", "active_topic: fever; home remedies").lower()


def test_p3_rag_category_filtering():
    col = chromadb.PersistentClient(path="data/chroma_db_test_768").get_collection("health_reports_test_768")
    res = col.get(where={"category": "fever"}, limit=5, include=["metadatas"])
    assert len(res["metadatas"]) > 0
    assert all(m.get("category") == "fever" for m in res["metadatas"])


def test_p3_multi_turn_and_user_isolation():
    u1, u2 = f"u1_{uuid.uuid4()}", f"u2_{uuid.uuid4()}"
    reset_state(u1)
    reset_state(u2)
    s1 = get_or_create_state(u1)
    update_state_from_turn(s1, "My 45 year old mother has a fever since yesterday", [])
    update_state_from_turn(s1, "actually for 3 days", [])
    s2 = get_or_create_state(u2)
    update_state_from_turn(s2, "I have a mild headache", [])
    assert s1.subject_relation == "mother" and "3 days" in (s1.complaints["fever"].data.get("duration") or "")
    assert s2.subject_relation == "self" and "fever" not in s2.complaints
