import uuid
from dotenv import load_dotenv
load_dotenv()

from backend.chat.conversation_state import (
    get_or_create_state,
    reset_state,
    update_state_from_turn,
)
from backend.chat.pipeline import _check_direct_safety_question


def test_p0_age_modified_mother_and_baby():
    c1, c2 = f"p0m_{uuid.uuid4()}", f"p0b_{uuid.uuid4()}"
    reset_state(c1)
    reset_state(c2)
    s1 = get_or_create_state(c1)
    update_state_from_turn(s1, "My 45 year old mother has fever and headache", [])
    assert s1.subject_relation == "mother"
    assert s1.patient_age == "45 years"

    s2 = get_or_create_state(c2)
    update_state_from_turn(s2, "My 8 month old baby has a cough", [])
    assert s2.subject_relation == "child"
    assert s2.patient_age == "8 months"


def test_p0_patient_age_correction():
    cid = f"p0age_{uuid.uuid4()}"
    reset_state(cid)
    st = get_or_create_state(cid)
    update_state_from_turn(st, "My father is 50 and has a fever", [])
    assert st.subject_relation == "father"
    assert st.patient_age == "50 years"
    update_state_from_turn(st, "Sorry, he is 52", [])
    assert st.patient_age == "52 years"


def test_p0_severity_correction():
    cid = f"p0sev_{uuid.uuid4()}"
    reset_state(cid)
    st = get_or_create_state(cid)
    update_state_from_turn(st, "I have a mild headache", [])
    assert st.complaints["headache"].data.get("severity") == "mild"
    update_state_from_turn(st, "actually it is severe", [])
    assert st.complaints["headache"].data.get("severity") == "severe"


def test_p1_fahrenheit_adult_and_infant():
    ans_adult = _check_direct_safety_question("My temperature is 103.5°F")
    assert ans_adult is not None and "39.5" in ans_adult
    ans_baby = _check_direct_safety_question("My 2 month old baby has 100.4°F fever")
    assert ans_baby is not None and "3 months" in ans_baby.lower()


def test_p1_telugu_roman_safety():
    ans_honey = _check_direct_safety_question("8 months papa ki tene ivvocha?")
    assert ans_honey is not None and "12 months" in ans_honey.lower()
    ans_fev = _check_direct_safety_question("Naku ekkuva jwaram undi")
    assert ans_fev is not None and "prompt medical assessment" in ans_fev.lower()
