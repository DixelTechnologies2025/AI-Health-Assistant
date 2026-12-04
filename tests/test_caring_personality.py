import uuid
from dotenv import load_dotenv
load_dotenv()
from backend.chat.conversation_state import (
    get_or_create_state,
    reset_state,
    update_state_from_turn,
)
from backend.chat.pipeline import _check_emotional_support_only, run_pipeline


def _collect(q: str, cid: str) -> str:
    evs = list(run_pipeline(q, history=[], conversation_id=cid))
    txt = "".join(e.get("text", "") for e in evs if e.get("type") == "token").strip()
    if not txt:
        txt = "".join(e.get("message", "") for e in evs if e.get("type") == "blocked").strip()
    return txt


def test_1_worried_about_mother():
    cid = f"cp1_{uuid.uuid4()}"
    reset_state(cid)
    st = get_or_create_state(cid)
    update_state_from_turn(st, "My mother is not feeling well and I am worried", [])
    assert st.subject_relation == "mother"
    assert st.emotional_cue is not None


def test_2_user_feeling_lonely():
    ans = _collect("I feel lonely", f"cp2_{uuid.uuid4()}")
    assert "lonely" in ans.lower()
    assert "listen" in ans.lower()
    assert ans.count("?") <= 1


def test_3_scared_about_headache():
    cid = f"cp3_{uuid.uuid4()}"
    reset_state(cid)
    st = get_or_create_state(cid)
    update_state_from_turn(st, "I'm scared about my headache", [])
    assert st.active_topic == "headache"
    assert st.emotional_cue is not None


def test_4_sick_child():
    cid = f"cp4_{uuid.uuid4()}"
    reset_state(cid)
    st = get_or_create_state(cid)
    update_state_from_turn(st, "My child has a fever since yesterday", [])
    assert st.subject_relation == "child"
    assert "fever" in st.complaints


def test_5_symptoms_improved():
    cid = f"cp5_{uuid.uuid4()}"
    reset_state(cid)
    st = get_or_create_state(cid)
    update_state_from_turn(st, "I have a fever since yesterday", [])
    update_state_from_turn(st, "I am feeling much better today", [])
    assert st.active_topic == "fever"


def test_6_worsening_symptoms():
    cid = f"cp6_{uuid.uuid4()}"
    reset_state(cid)
    st = get_or_create_state(cid)
    update_state_from_turn(st, "I have a headache since yesterday", [])
    update_state_from_turn(st, "It is getting worse", [])
    assert "headache" in st.complaints


def test_7_correcting_patient_age():
    cid = f"cp7_{uuid.uuid4()}"
    reset_state(cid)
    st = get_or_create_state(cid)
    update_state_from_turn(st, "My father is 50 and has a fever", [])
    update_state_from_turn(st, "Sorry, he is 52", [])
    assert st.subject_relation == "father"


def test_8_two_different_family_members():
    c_mom, c_dad = f"cp8m_{uuid.uuid4()}", f"cp8d_{uuid.uuid4()}"
    reset_state(c_mom)
    reset_state(c_dad)
    s_mom = get_or_create_state(c_mom)
    s_dad = get_or_create_state(c_dad)
    update_state_from_turn(s_mom, "My mother has a headache", [])
    update_state_from_turn(s_dad, "My father has a fever", [])
    assert s_mom.subject_relation == "mother" and "fever" not in s_mom.complaints
    assert s_dad.subject_relation == "father" and "headache" not in s_dad.complaints


def test_9_new_conversation_no_previous_context():
    cid = f"cp9_{uuid.uuid4()}"
    reset_state(cid)
    st = get_or_create_state(cid)
    assert st.active_topic is None
    assert not st.complaints


def test_10_emergency_during_emotional_conversation():
    ans = _collect("I'm really scared, I have confusion and difficulty breathing", f"cp10_{uuid.uuid4()}")
    assert "112" in ans or "emergency" in ans.lower() or "hospital" in ans.lower()
