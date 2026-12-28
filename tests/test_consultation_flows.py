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


ALL_SIX_TOPICS = {
    "fever",
    "headache",
    "skin",
    "gastric",
    "eye_problems",
    "cough_cold",
}


def test_all_six_categories_registered():
    keys = {c.key for c in get_active_categories()}
    assert keys == ALL_SIX_TOPICS
    assert "diabetes" not in keys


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

    # Turn 4: "Moderate" -> asks warning red flags
    update_state_from_turn(st, "Moderate", [])
    stage, _ = determine_consultation_directive(st, is_nutrition=False)
    assert st.severity == "moderate"
    assert stage == "INTAKE_WARNING"

    # Turn 5: "No" -> asks existing conditions/medicines/allergies
    update_state_from_turn(st, "No", [])
    stage, _ = determine_consultation_directive(st, is_nutrition=False)
    assert stage == "INTAKE_CONDITIONS"

    # Turn 6: "No" -> gives 2-4 line guidance & offers tips
    update_state_from_turn(st, "No", [])
    stage, _ = determine_consultation_directive(st, is_nutrition=False)
    assert stage == "COMPLETE_GUIDANCE"
    assert st.remedies_offered is True


def test_emotional_cue_and_topic_lock_during_intake():
    cid = "test-cough-emotion"
    reset_state(cid)
    st = get_or_create_state(cid)

    update_state_from_turn(st, "I have full cold and I am very scared", [])
    stage, directive = determine_consultation_directive(st, is_nutrition=False)
    assert st.active_topic == "cough_cold"
    assert st.emotional_cue == "fear"
    assert "acknowledge" in directive.lower()
    assert stage == "INTAKE_DURATION"

    update_state_from_turn(st, "since yesterday", [])
    stage, _ = determine_consultation_directive(st, is_nutrition=False)
    assert stage == "INTAKE_DETAIL"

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


from backend.chat.pipeline import is_nutrition_request
from backend.chat.conversation_state import build_deterministic_intake_reply


def test_all_six_medical_documents_retrieval():
    queries = {
        "fever": "high temperature body ache fever",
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


def test_diabetes_document_excluded_from_rag_retrieval():
    docs = retriever.search_by_category(
        "blood sugar insulin glucose diet",
        doc_type="diabetes",
    )
    assert len(docs) == 0, "Outdated diabetes chunks retrieved"


def test_family_subject_and_pronoun_continuity():
    cid = "test-mother-followup"
    reset_state(cid)
    st = get_or_create_state(cid)

    update_state_from_turn(st, "My mother has a fever.", [])
    assert st.subject_relation == "mother"
    assert st.subject_label == "your mother"
    assert st.subject_pronoun == "she"
    stage, _ = determine_consultation_directive(st, is_nutrition=False)
    reply = build_deterministic_intake_reply(st, stage)
    assert "your mother" in reply.lower()
    assert "your fever" not in reply.lower()
    assert reply.count("?") == 1

    # Turn 2: pronoun follow-up preserves mother & adds body pain
    update_state_from_turn(st, "She also has body pain.", [])
    assert st.subject_relation == "mother"
    assert "body pain" in st.complaints

    # Turn 3: "What should I do now?" triggers practical guidance instead of repeating intake
    update_state_from_turn(st, "What should I do now?", [])
    stage3, directive3 = determine_consultation_directive(st, is_nutrition=False)
    assert st.subject_relation == "mother"
    assert stage3 == "COMPLETE_GUIDANCE"
    assert "your mother" in directive3


def test_child_and_father_subject_handling():
    cid = "test-child"
    reset_state(cid)
    st = get_or_create_state(cid)
    update_state_from_turn(st, "My child has a fever. What should I do?", [])
    assert st.subject_relation == "child"
    assert st.subject_age_group == "child"
    assert st.asked_what_to_do is True
    stage, _ = determine_consultation_directive(st, is_nutrition=False)
    reply = build_deterministic_intake_reply(st, stage)
    assert "child" in reply.lower()
    assert reply.count("?") == 1

    cid2 = "test-father"
    reset_state(cid2)
    st2 = get_or_create_state(cid2)
    update_state_from_turn(st2, "I am worried because my father has a headache.", [])
    assert st2.subject_relation == "father"
    assert st2.emotional_cue == "fear"
    stage2, _ = determine_consultation_directive(st2, is_nutrition=False)
    reply2 = build_deterministic_intake_reply(st2, stage2)
    assert "father" in reply2.lower()
    assert "when you're unwell" not in reply2.lower()
    assert reply2.count("?") == 1


def test_nutrition_vs_meal_relation_symptom():
    assert is_nutrition_request("My mother has diabetes. What can I cook for her?") is True
    assert is_nutrition_request("What fruits can someone with diabetes eat?") is True
    assert is_nutrition_request("My mother has a fever. What should I give her for breakfast?") is True
    assert is_nutrition_request("My husband has acidity after dinner.") is False
