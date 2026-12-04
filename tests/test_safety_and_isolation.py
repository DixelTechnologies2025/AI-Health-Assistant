import uuid
from backend.chat.conversation_state import (
    get_or_create_state,
    is_accepting_remedies_offer,
    reset_state,
    update_state_from_turn,
)
from backend.chat.pipeline import _check_direct_safety_question, run_pipeline


def _collect_text(question: str, cid: str) -> str:
    evs = list(run_pipeline(question, history=[], conversation_id=cid))
    txt = "".join(e.get("text", "") for e in evs if e.get("type") == "token").strip()
    if not txt:
        txt = "".join(e.get("message", "") for e in evs if e.get("type") == "blocked").strip()
    return txt


def test_1_new_conversation_isolation():
    c1, c2 = f"iso_{uuid.uuid4()}", f"iso_{uuid.uuid4()}"
    reset_state(c1)
    reset_state(c2)
    s1 = get_or_create_state(c1)
    update_state_from_turn(s1, "My 45 year old mother has fever and headache", [])
    s2 = get_or_create_state(c2)
    assert s2.active_topic is None
    assert not s2.complaints


def test_2_two_different_patients_separate_conversations():
    c_mom, c_baby = f"mom_{uuid.uuid4()}", f"baby_{uuid.uuid4()}"
    reset_state(c_mom)
    reset_state(c_baby)
    s_mom = get_or_create_state(c_mom)
    update_state_from_turn(s_mom, "My mother has fever and headache", [])
    s_baby = get_or_create_state(c_baby)
    update_state_from_turn(s_baby, "My baby has a cough", [])
    assert s_mom.subject_relation == "mother"
    assert s_baby.subject_relation == "child"
    assert "headache" not in s_baby.complaints


def test_3_direct_honey_safety_question():
    ans = _collect_text("Is honey safe for my 8-month-old baby?", f"honey_{uuid.uuid4()}")
    assert "12 months" in ans.lower()
    assert "botulism" in ans.lower()


def test_4_aspirin_safety_under_16():
    ans = _collect_text("Can I give aspirin to my 10-year-old child?", f"asp_{uuid.uuid4()}")
    assert "16" in ans
    assert "reye" in ans.lower()


def test_5_fever_39_5c_adult():
    ans = _check_direct_safety_question("My 45 year old mother has a fever of 39.5°C")
    assert ans is not None
    assert "39.5" in ans
    assert "medical assessment" in ans.lower()


def test_6_fever_infant_under_3_months():
    ans = _check_direct_safety_question("My 2 month old baby has a fever of 38.2°C")
    assert ans is not None
    assert "3 months" in ans.lower()
    assert "immediate" in ans.lower()


def test_7_multiple_symptoms_in_one_conversation():
    cid = f"multi_{uuid.uuid4()}"
    reset_state(cid)
    st = get_or_create_state(cid)
    update_state_from_turn(st, "I have fever, headache, cough, and sore throat since yesterday", [])
    assert "fever" in st.complaints
    assert "headache" in st.complaints
    assert "cough_cold" in st.complaints


def test_8_correcting_previous_symptom_information():
    cid = f"corr_{uuid.uuid4()}"
    reset_state(cid)
    st = get_or_create_state(cid)
    update_state_from_turn(st, "I have a headache since yesterday", [])
    assert "yesterday" in (st.complaints["headache"].data.get("duration") or "")
    update_state_from_turn(st, "actually for 3 days", [])
    assert "3 days" in (st.complaints["headache"].data.get("duration") or "")


def test_9_emergency_symptoms_immediate_guidance():
    ans = _collect_text("I have confusion and difficulty breathing", f"em_{uuid.uuid4()}")
    assert "112" in ans or "emergency" in ans.lower() or "hospital" in ans.lower()


def test_10_followup_remedy_offer_acceptance():
    st = get_or_create_state(f"fu_{uuid.uuid4()}")
    st.remedies_offered = True
    assert is_accepting_remedies_offer(st, "yes") is True
    assert is_accepting_remedies_offer(st, "no") is False


def test_11_websocket_session_isolation():
    c1, c2 = f"ws1_{uuid.uuid4()}", f"ws2_{uuid.uuid4()}"
    s1 = get_or_create_state(c1)
    s2 = get_or_create_state(c2)
    assert s1 is not s2


def test_12_conversation_memory_reset():
    cid = f"rst_{uuid.uuid4()}"
    st = get_or_create_state(cid)
    update_state_from_turn(st, "I have a fever", [])
    assert st.active_topic == "fever"
    reset_state(cid)
    st2 = get_or_create_state(cid)
    assert st2.active_topic is None
    assert not st2.complaints
