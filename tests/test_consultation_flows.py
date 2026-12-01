# test_consultation_flows.py - End-to-end verification across all 7 medical documents & human conversation rules.

import backend.chat.semantic_search as retriever
from backend.chat.conversation_state import (
    determine_consultation_directive,
    get_or_create_state,
    is_accepting_food_offer,
    reset_state,
    update_state_from_turn,
)
from backend.chat.disease_registry import get_active_categories


ALL_SEVEN_TOPICS = {
    "fever",
    "diabetes",
    "headache",
    "skin",
    "gastric",
    "eye_problems",
    "cough_cold",
}


def test_all_seven_categories_registered():
    keys = {c.key for c in get_active_categories()}
    assert ALL_SEVEN_TOPICS.issubset(keys)


def test_headache_caring_example_flow():
    cid = "test-headache-example"
    reset_state(cid)
    st = get_or_create_state(cid)

    # Turn 1: "Hi, I have a headache." -> asks when it started
    update_state_from_turn(st, "Hi, I have a headache.", [])
    stage, _ = determine_consultation_directive(st, is_nutrition=False)
    assert st.active_topic == "headache"
    assert stage == "INTAKE_DURATION"

    # Turn 2: "Yestraday" (typo) -> asks where it hurts
    update_state_from_turn(st, "Yestraday", [])
    stage, _ = determine_consultation_directive(st, is_nutrition=False)
    assert st.duration == "yesterday"
    assert stage == "INTAKE_LOCATION"

    # Turn 3: "Back side" (Telugu-influenced English) -> asks severity
    update_state_from_turn(st, "Back side", [])
    stage, _ = determine_consultation_directive(st, is_nutrition=False)
    assert st.symptom_location == "back of head"
    assert stage == "INTAKE_SEVERITY"

    # Turn 4: "Moderate" -> asks associated symptoms (fever/vomiting/neck)
    update_state_from_turn(st, "Moderate", [])
    stage, _ = determine_consultation_directive(st, is_nutrition=False)
    assert st.severity == "moderate"
    assert stage == "INTAKE_ASSOCIATED"

    # Turn 5: "No" -> gives 2-3 line guidance & offers tips
    update_state_from_turn(st, "No", [])
    stage, _ = determine_consultation_directive(st, is_nutrition=False)
    assert stage == "COMPLETE_GUIDANCE"
    assert st.offered_food_followup is True


def test_emotional_cue_and_topic_lock_during_intake():
    cid = "test-cough-emotion"
    reset_state(cid)
    st = get_or_create_state(cid)

    update_state_from_turn(st, "I have full cold and I am very scared", [])
    stage, directive = determine_consultation_directive(st, is_nutrition=False)
    assert st.active_topic == "cough_cold"
    assert st.emotional_cue == "scared"
    assert "validate their feelings gently" in directive
    assert stage == "INTAKE_DURATION"

    update_state_from_turn(st, "since yesterday", [])
    stage, _ = determine_consultation_directive(st, is_nutrition=False)
    assert stage == "INTAKE_COUGH_COLD_DETAIL"

    # Answering "fever" to follow-up question must NOT hijack active_topic away from cough_cold
    update_state_from_turn(st, "fever", [])
    assert st.active_topic == "cough_cold"


def test_session_isolation_and_reset():
    reset_state("user-a")
    reset_state("user-b")
    st_a = get_or_create_state("user-a")
    st_b = get_or_create_state("user-b")

    update_state_from_turn(st_a, "I have gastric acidity", [])
    update_state_from_turn(st_b, "My eyes are red and itchy", [])

    assert st_a.active_topic == "gastric"
    assert st_b.active_topic == "eye_problems"

    reset_state("user-a")
    assert st_a.active_topic is None
    assert st_b.active_topic == "eye_problems"


def test_accepting_care_offer_short_replies():
    cid = "test-accept-offer"
    reset_state(cid)
    st = get_or_create_state(cid)
    st.offered_food_followup = True
    for word in ("yes", "give", "ok", "sure", "please"):
        assert is_accepting_food_offer(st, word) is True


def test_all_seven_medical_documents_retrieval():
    queries = {
        "fever": "high temperature body ache fever",
        "diabetes": "blood sugar insulin glucose diet",
        "headache": "migraine forehead tension headache",
        "skin": "itchy red rash skin allergy",
        "gastric": "acidity heartburn bloating stomach",
        "eye_problems": "red itchy watery eyes strain",
        "cough_cold": "dry cough sore throat runny nose",
    }
    for doc_type, query in queries.items():
        docs = retriever.search_by_category(query, doc_type=doc_type)
        assert len(docs) > 0, f"No chunks retrieved for {doc_type}"
        assert all(
            (d.metadata.get("docType") or d.metadata.get("doc_type")) in (doc_type, "report")
            for d in docs
        ), f"Cross-contamination detected in {doc_type}"
