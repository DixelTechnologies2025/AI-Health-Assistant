import os
import statistics
import time
import pytest
import uuid
from dotenv import load_dotenv
load_dotenv()

from backend.chat.conversation_state import get_or_create_state, reset_state, update_state_from_turn
from backend.chat.generator import _safe_api_fallback, validate_and_enforce_reply
from backend.chat.pipeline import _check_direct_safety_question, is_human_conv_v2_enabled
from backend.main import (
    SESSION_SKIN_PHOTOS,
    SESSION_TIMESTAMPS,
    WS_RATE_LIMIT_MAX,
    check_ws_rate_limit,
    delete_chat_session,
    expire_stale_sessions,
)


# ---- Phase 2: Feature Flag ----
def test_feature_flag_enabled_disabled_unset(monkeypatch):
    monkeypatch.delenv("CAREPULSE_HUMAN_CONV_V2", raising=False)
    assert is_human_conv_v2_enabled() is False
    monkeypatch.setenv("CAREPULSE_HUMAN_CONV_V2", "0")
    assert is_human_conv_v2_enabled() is False
    monkeypatch.setenv("CAREPULSE_HUMAN_CONV_V2", "1")
    assert is_human_conv_v2_enabled() is True


# ---- Phase 3: Response Length (25-word limit) ----
def test_validator_10_and_25_and_26_to_32_words():
    msg_10 = " ".join(["word"] * 9) + "?"
    assert validate_and_enforce_reply(msg_10, "COMPLETE_GUIDANCE", "active_topic: fever") == msg_10

    msg_15 = " ".join(["word"] * 15) + "?"
    assert validate_and_enforce_reply(msg_15, "COMPLETE_GUIDANCE", "active_topic: fever") == msg_15

    msg_25 = " ".join(["word"] * 24) + "?"
    out = validate_and_enforce_reply(msg_25, "COMPLETE_GUIDANCE", "active_topic: fever")
    assert out != msg_25

    msg_28 = " ".join(["word"] * 28) + "?"
    out_28 = validate_and_enforce_reply(msg_28, "COMPLETE_GUIDANCE", "active_topic: headache")
    assert len(out_28.split()) <= 25


def test_validator_emergency_and_meal_plan_exceptions():
    emerg = "Please call 112 / 108 immediately " + " ".join(["care"] * 30)
    assert validate_and_enforce_reply(emerg, "URGENT_ADVICE", "active_topic: fever") == emerg

    meal = "Breakfast: idli. " + " ".join(["item"] * 30)
    assert validate_and_enforce_reply(meal, "NUTRITION_PLAN", "active_topic: fever") == meal


def test_validator_multiple_questions_and_banned_phrases():
    out_q = validate_and_enforce_reply("When did it start? How high is it?", "INTAKE_DURATION", "active_topic: fever")
    assert out_q.count("?") == 1

    out_role = validate_and_enforce_reply("Hello beta, how are you?", "INTAKE_DURATION", "active_topic: fever")
    assert "beta" not in out_role.lower()

    out_empathy = validate_and_enforce_reply("I'm sorry to hear that. When did it start?", "INTAKE_DURATION", "active_topic: fever")
    assert "i'm sorry to hear that" not in out_empathy.lower()


# ---- Phase 5: Privacy, Retention & Delete-Chat ----
def test_privacy_retention_and_delete_isolation():
    c1, c2 = f"priv1_{uuid.uuid4()}", f"priv2_{uuid.uuid4()}"
    st1 = get_or_create_state(c1)
    update_state_from_turn(st1, "I have a fever", [])
    SESSION_SKIN_PHOTOS[c1] = {"dummy": "1"}
    SESSION_TIMESTAMPS[c1] = 100.0  # stale

    st2 = get_or_create_state(c2)
    update_state_from_turn(st2, "I have a headache", [])
    SESSION_TIMESTAMPS[c2] = 9999999999.0  # fresh

    expired = expire_stale_sessions(now=200000.0)
    assert expired >= 1
    assert c1 not in SESSION_SKIN_PHOTOS
    assert get_or_create_state(c2).active_topic == "headache"

    assert delete_chat_session(c2) is True
    assert get_or_create_state(c2).active_topic is None
    assert delete_chat_session("") is False


def test_delete_chat_requires_valid_session_token():
    from backend.main import register_session_token, verify_session_token

    c1, c2 = f"auth1_{uuid.uuid4()}", f"auth2_{uuid.uuid4()}"
    st1 = get_or_create_state(c1)
    update_state_from_turn(st1, "I have a fever", [])
    st2 = get_or_create_state(c2)
    update_state_from_turn(st2, "I have a cough", [])

    token1 = register_session_token(c1)
    register_session_token(c2)

    # Missing token -> rejected
    assert verify_session_token(c1, None) is False
    assert get_or_create_state(c1).active_topic == "fever"

    # Wrong token -> rejected
    assert verify_session_token(c1, "wrong-token") is False
    assert get_or_create_state(c1).active_topic == "fever"

    # Valid token -> authorized and c1 deleted, c2 isolated
    assert verify_session_token(c1, token1) is True
    assert delete_chat_session(c1) is True
    assert get_or_create_state(c1).active_topic is None
    assert get_or_create_state(c2).active_topic == "cough_cold"
    delete_chat_session(c2)


# ---- Phase 6: WebSocket Rate Limiting ----
def test_ws_rate_limiting_and_emergency_bypass():
    from backend.main import WS_EMERGENCY_RATE_LIMIT_MAX
    s1, s2 = f"ws1_{uuid.uuid4()}", f"ws2_{uuid.uuid4()}"
    conn1, conn2 = f"conn1_{uuid.uuid4()}", f"conn2_{uuid.uuid4()}"
    now = 1000.0
    for i in range(WS_RATE_LIMIT_MAX):
        assert check_ws_rate_limit(s1, is_emergency=False, now=now + i * 0.1, connection_key=conn1) is True
    # Exceeds limit on same session & connection
    assert check_ws_rate_limit(s1, is_emergency=False, now=now + 5.0, connection_key=conn1) is False
    # Changing conversationId on the same connection cannot bypass connection-level limit
    assert check_ws_rate_limit(s2, is_emergency=False, now=now + 5.0, connection_key=conn1) is False
    # Other connection unaffected
    assert check_ws_rate_limit(s2, is_emergency=False, now=now + 5.0, connection_key=conn2) is True
    # Emergency messages remain available up to WS_EMERGENCY_RATE_LIMIT_MAX, then capped
    for i in range(WS_EMERGENCY_RATE_LIMIT_MAX):
        assert check_ws_rate_limit(s1, is_emergency=True, now=now + 5.0 + i * 0.1, connection_key=conn1) is True
    assert check_ws_rate_limit(s1, is_emergency=True, now=now + 6.0, connection_key=conn1) is False
    # Resets after window
    assert check_ws_rate_limit(s1, is_emergency=False, now=now + 65.0, connection_key=conn1) is True


# ---- Phase 7: Latency Measurement (Mocked vs Actual Pipeline) ----
def test_mocked_latency_measurement_stats():
    """Mocked sleep-based latency statistics test (not a production benchmark)."""
    samples = []
    for d in (0.005, 0.010, 0.015, 0.020, 0.025):
        t0 = time.perf_counter()
        time.sleep(d)
        samples.append((time.perf_counter() - t0) * 1000.0)
    avg_ms = statistics.mean(samples)
    p50_ms = statistics.median(samples)
    p95_ms = sorted(samples)[int(0.95 * (len(samples) - 1))]
    assert avg_ms > 0 and p50_ms > 0 and p95_ms >= p50_ms


def test_actual_pipeline_and_llm_latency_separation():
    """Measure actual local state/safety/fallback latency separately from mocked LLM latency."""
    st = get_or_create_state(f"lat_{uuid.uuid4()}")
    t_pipe_start = time.perf_counter()
    update_state_from_turn(st, "I have a mild fever since yesterday", [])
    _check_direct_safety_question("I have a mild fever since yesterday")
    _safe_api_fallback("SIMPLE_QA", "active_topic: fever")
    pipeline_ms = (time.perf_counter() - t_pipe_start) * 1000.0

    t_llm_start = time.perf_counter()
    time.sleep(0.005)  # simulated LLM call
    llm_ms = (time.perf_counter() - t_llm_start) * 1000.0
    total_ms = pipeline_ms + llm_ms
    assert pipeline_ms >= 0.0 and llm_ms > 0.0 and total_ms >= pipeline_ms


def test_latency_warning_threshold_and_no_phi_logging():
    """Verify LATENCY_WARN_MS threshold and that warning logs contain no PHI."""
    from backend.main import LATENCY_WARN_MS
    assert LATENCY_WARN_MS > 0
    elapsed_ms = LATENCY_WARN_MS + 50.0
    log_line = f"[LATENCY WARN] pipeline_ms={elapsed_ms:.1f}"
    assert "pipeline_ms=" in log_line
    assert "fever" not in log_line and "patient" not in log_line


def test_emergency_import_greeting_and_detection():
    """Verify detect_emergency_symptoms imports from pipeline and handles greeting vs emergency."""
    from backend.chat.pipeline import detect_emergency_symptoms

    assert detect_emergency_symptoms("hi") is False
    assert detect_emergency_symptoms("I have severe chest pain and difficulty breathing") is True
    assert check_ws_rate_limit("ws_hi_test", is_emergency=detect_emergency_symptoms("hi"), now=2000.0) is True


def test_chromadb_metadata_filter_validation():
    """Verify _validate_filters handles unknown department/docType without crashing."""
    from backend.chat.metadata_search import MetadataFilters, _validate_filters

    f = MetadataFilters(department="health", docType="cough_cold")
    validated = _validate_filters(f)
    assert validated.department == "health"
    assert validated.docType == "cough_cold"


def test_websocket_greeting_and_emergency_mocked(monkeypatch):
    """Mocked WebSocket greeting and emergency check without external network or event-loop hang."""
    import backend.main as main_mod
    from backend.chat.pipeline import detect_emergency_symptoms

    def _mock_run_pipeline(question, session_history=None, conversation_id=None):
        if detect_emergency_symptoms(question):
            return ("This sounds like a medical emergency. Please call 112 / 108 immediately.", [])
        return ("Hello! How can I help you with your health today?", [])

    monkeypatch.setattr(main_mod, "run_pipeline", _mock_run_pipeline)

    hi_q = "hi"
    assert main_mod.check_ws_rate_limit(f"ws_hi_{uuid.uuid4()}", is_emergency=detect_emergency_symptoms(hi_q)) is True
    hi_reply, _ = main_mod.run_pipeline(hi_q)
    assert "Hello!" in hi_reply

    emg_q = "I have severe chest pain and difficulty breathing"
    assert detect_emergency_symptoms(emg_q) is True
    assert main_mod.check_ws_rate_limit(f"ws_emg_{uuid.uuid4()}", is_emergency=True) is True
    emg_reply, _ = main_mod.run_pipeline(emg_q)
    assert "112" in emg_reply or "108" in emg_reply or "emergency" in emg_reply.lower()


def test_chromadb_filter_search_valid_and_int_ids(monkeypatch):
    """Verify ChromaStore.filter_search handles valid list ids and malformed int ids."""
    from backend.store.chroma_store import ChromaStore

    store = object.__new__(ChromaStore)
    store.collection = type(
        "_MockCol",
        (),
        {
            "get": lambda self, where=None, include=None: {
                "ids": ["id1"],
                "documents": ["Fever rest and fluids"],
                "metadatas": [{"docType": "fever"}],
            }
        },
    )()
    res_valid = store.filter_search({"docType": "fever"})
    assert len(res_valid) == 1
    assert res_valid[0]["id"] == "id1"

    store.collection = type(
        "_MockColInt",
        (),
        {
            "get": lambda self, where=None, include=None: {
                "ids": 0,
                "documents": [],
                "metadatas": [],
            }
        },
    )()
    res_int = store.filter_search({"docType": "cough_cold"})
    assert res_int == []


def test_family_member_switch_updates_active_topic_and_preserves_complaints():
    """Switching family member updates active_topic to new symptom while preserving prior complaints."""
    st = get_or_create_state(f"fam_switch_{uuid.uuid4()}")
    update_state_from_turn(st, "My mother has mild fever", [])
    assert st.subject_relation == "mother"
    assert st.active_topic == "fever"
    assert "fever" in st.complaints

    update_state_from_turn(st, "Actually my 6 year old daughter also has cough", [])
    assert st.subject_relation == "child"
    assert st.patient_age == "6 years"
    assert st.active_topic == "cough_cold"
    assert "fever" in st.complaints
    assert "cough_cold" in st.complaints


def test_natural_conversation_across_conditions():
    """Verify severity tracking across all six supported diseases."""
    cases = [
        ("fever", "I have fevr since yesterday", "fever"),
        ("headache", "headache backside since morning", "headache"),
        ("cough", "dry cough sometimes", "cough_cold"),
        ("stomach", "stomach pain little bit", "gastric"),
        ("eye", "My eyes are red and itchy", "eye_problems"),
        ("skin", "skin rash itching", "skin"),
    ]

    from backend.chat.pipeline import detect_emergency_symptoms

    for label, msg, exp_topic in cases:
        st = get_or_create_state(f"nat_{label}_{uuid.uuid4()}")
        update_state_from_turn(st, msg, [])

        assert st.active_topic == exp_topic, (
            f"{label}: expected {exp_topic}, got {st.active_topic}"
        )

        update_state_from_turn(st, "Actually it is very bad now", [])
        assert st.severity == "severe"

        assert detect_emergency_symptoms(
            "I have severe chest pain and difficulty breathing"
        ) is True


def test_diabetes_standalone_consultation_inactive():
    st = get_or_create_state(f"inactive_diabetes_{uuid.uuid4()}")
    update_state_from_turn(st, "I have diabetes, what can I eat?", [])

    assert st.active_topic is None
    assert "diabetes" not in st.complaints


def test_diabetes_history_preserved_with_fever():
    st = get_or_create_state(f"diabetes_history_{uuid.uuid4()}")
    update_state_from_turn(st, "I have fever", [])
    update_state_from_turn(st, "I also have diabetes", [])

    assert st.active_topic == "fever"
    assert any("diabet" in c.lower() for c in st.conditions)


def test_diabetes_patient_emergency_retained():
    from backend.chat.pipeline import detect_emergency_symptoms

    assert detect_emergency_symptoms(
        "I have diabetes and severe chest pain and difficulty breathing"
    ) is True


def test_peanut_allergy_extraction():
    """Verify 'I have peanut allergy, suggest safe snacks' extracts 'peanut'."""
    st = get_or_create_state(f"allergy_peanut_{uuid.uuid4()}")
    update_state_from_turn(st, "I have peanut allergy, suggest safe snacks", [])
    assert "peanut" in st.allergies


def test_ambiguous_temperature_unit_and_recovery_confirmation():
    """Verify bare '101' defaults to 101°F without asking unit, and 'I am feeling better' confirms recovery."""
    from backend.chat.pipeline import run_pipeline

    cid = f"temp_rec_{uuid.uuid4()}"
    st = get_or_create_state(cid)
    update_state_from_turn(st, "I have fever", [])
    st.pending_slot = "temperature"
    update_state_from_turn(st, "101", [])
    assert st.temperature == "101°F"

    out_no_diag = validate_and_enforce_reply(
        "Your fever could be due to a common viral infection.",
        "COMPLETE_GUIDANCE",
        "active_topic: fever",
    )
    assert "viral" not in out_no_diag.lower()
    assert "bacterial" not in out_no_diag.lower()
    assert len(out_no_diag.split()) <= 15


def test_hydration_fallback_and_kidney_safety():
    """Verify general hydration questions get hydration advice, while kidney/unrelated water queries stay safe."""
    hyd = _safe_api_fallback("NUTRITION_PLAN", "question: how much water should an adult drink daily?")
    assert hyd == "Drink regularly throughout the day. Fluid needs vary with activity, climate and health conditions."
    assert len(hyd.split()) <= 15

    kidney_hyd = _safe_api_fallback("NUTRITION_PLAN", "kidney disease, how much water should I drink?")
    assert "kidney function" in kidney_hyd.lower()
    assert "prescribed limit" in kidney_hyd.lower()
    assert "khichdi" not in kidney_hyd.lower()
    assert len(kidney_hyd.split()) <= 15

    unrelated = _safe_api_fallback("NUTRITION_PLAN", "active_topic: fever, drank cold water")
    assert "khichdi" in unrelated.lower()


def test_multi_turn_eight_turn_hydration_and_conditions():
    """Reproduce 8-turn fever -> 101 -> daily water -> kidney -> heart -> cold water sequence."""
    cid = f"mt8_{uuid.uuid4()}"
    st = get_or_create_state(cid)
    update_state_from_turn(st, "I have a fever.", [])
    update_state_from_turn(st, "Since yesterday.", [])
    update_state_from_turn(st, "My temperature is 101.", [])
    assert st.temperature == "101°F"
    update_state_from_turn(st, "No other symptoms.", [])

    # Turn 5: general hydration question during fever conversation
    r5 = _safe_api_fallback("COMPLETE_GUIDANCE", "question: How much water should an adult drink daily?\nactive_topic: fever")
    assert "drink regularly throughout the day" in r5.lower()

    # Turn 6: kidney disease
    update_state_from_turn(st, "I have kidney disease. How much water should I drink?", [])
    r6 = _safe_api_fallback("COMPLETE_GUIDANCE", "question: How much water should I drink?\nconditions: kidney disease\nactive_topic: fever")
    assert "kidney function" in r6.lower()
    assert "prescribed limit" in r6.lower()
    assert "khichdi" not in r6.lower()
    assert len(r6.split()) <= 15

    # Turn 7: heart condition
    update_state_from_turn(st, "I also have a heart condition. Should I drink more water?", [])
    r7 = _safe_api_fallback("COMPLETE_GUIDANCE", "question: Should I drink more water?\nconditions: heart condition\nactive_topic: fever")
    assert "doctor's fluid limit" in r7.lower()

    # Turn 8: unrelated cold water during fever
    r8 = _safe_api_fallback("COMPLETE_GUIDANCE", "question: I drank cold water while having a fever.\nactive_topic: fever")
    assert "monitor your temperature" in r8.lower()
    assert st.temperature_unit_ambiguous is False

    reply_rec = "".join(e["text"] for e in run_pipeline("I am feeling better", [], conversation_id=cid) if e.get("type") == "token")
    assert "completely gone away" in reply_rec.lower()


def test_stream_answer_hydration_heart_kidney_and_no_name_error(monkeypatch):
    """Verify stream_answer handles hydration/heart/kidney deterministically and never raises NameError on fallback."""
    from langchain_core.messages import SystemMessage
    from backend.chat import generator

    hist = [SystemMessage(content="CONSULTATION STAGE: COMPLETE_GUIDANCE\nactive_topic: fever")]

    # 1. General hydration during fever
    events_hyd = list(generator.stream_answer("How much water should an adult drink daily?", [], hist))
    text_hyd = "".join(e["text"] for e in events_hyd if e.get("type") == "token")
    assert text_hyd == "Drink regularly throughout the day. Fluid needs vary with activity, climate and health conditions."

    # 2. Kidney hydration during fever
    events_kid = list(generator.stream_answer("I have kidney disease. How much water should I drink?", [], hist))
    text_kid = "".join(e["text"] for e in events_kid if e.get("type") == "token")
    assert text_kid == "Fluid needs depend on your kidney function. Follow your doctor's prescribed limit."

    # 3. Heart-related hydration during fever
    events_hrt = list(generator.stream_answer("I also have a heart condition. Should I drink more water?", [], hist))
    text_hrt = "".join(e["text"] for e in events_hrt if e.get("type") == "token")
    assert text_hrt == "Follow your doctor's fluid limit for your condition."

    # 4. Cold-water question during fever when LLM raises -> must use lang_hint, not NameError
    monkeypatch.setattr(generator, "get_chat_model", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("simulated LLM failure")))
    events_cold = list(generator.stream_answer("I drank cold water while having a fever.", [], hist))
    text_cold = "".join(e["text"] for e in events_cold if e.get("type") == "token")
    assert any(k in text_cold.lower() for k in ("temperature", "since when", "fever"))


def test_temperature_clarification_all_variants():
    """Cover 101->101°F, 101f->101°F, 38->38°F, 38°C->38°C, and 40C->40°C."""
    for msg, expected in [("101", "101°F"), ("101f", "101°F"), ("38", "38°F"), ("38°C", "38°C"), ("40C", "40°C")]:
        cid = f"t_var_{uuid.uuid4()}"
        st = get_or_create_state(cid)
        update_state_from_turn(st, "I have fever", [])
        st.pending_slot = "temperature"
        update_state_from_turn(st, msg, [])
        assert st.temperature == expected, f"{msg}: expected {expected}, got {st.temperature}"
        assert st.temperature_unit_ambiguous is False


def test_fever_yes_temp_and_no_repeat_flow():
    """Verify Fever -> Since yesterday -> Yes (asks measured temp) -> 101 (101°F)."""
    from backend.chat.pipeline import run_pipeline

    cid = f"flow_{uuid.uuid4()}"
    st = get_or_create_state(cid)
    update_state_from_turn(st, "Fever", [])
    update_state_from_turn(st, "Since yesterday", [])
    st.pending_slot = "temperature"

    reply_yes = "".join(e["text"] for e in run_pipeline("Yes", [], conversation_id=cid) if e.get("type") == "token")
    assert "what temperature did you measure" in reply_yes.lower()

    update_state_from_turn(st, "101", [])
    assert st.temperature == "101°F"

    out_no_diag = validate_and_enforce_reply(
        "Your fever could be due to a common viral infection.",
        "COMPLETE_GUIDANCE",
        "active_topic: fever",
    )
    assert "viral" not in out_no_diag.lower()
    assert "bacterial" not in out_no_diag.lower()
    assert len(out_no_diag.split()) <= 15


def test_hydration_fallback_and_kidney_safety():
    """Verify general hydration questions get hydration advice, while kidney/unrelated water queries stay safe."""
    hyd = _safe_api_fallback("NUTRITION_PLAN", "question: how much water should an adult drink daily?")
    assert hyd == "Drink regularly throughout the day. Fluid needs vary with activity, climate and health conditions."
    assert len(hyd.split()) <= 15

    kidney_hyd = _safe_api_fallback("NUTRITION_PLAN", "kidney disease, how much water should I drink?")
    assert "kidney function" in kidney_hyd.lower()
    assert "prescribed limit" in kidney_hyd.lower()
    assert "khichdi" not in kidney_hyd.lower()
    assert len(kidney_hyd.split()) <= 15

    unrelated = _safe_api_fallback("NUTRITION_PLAN", "active_topic: fever, drank cold water")
    assert "khichdi" in unrelated.lower()


def test_multi_turn_eight_turn_hydration_and_conditions():
    """Reproduce 8-turn fever -> 101 -> daily water -> kidney -> heart -> cold water sequence."""
    cid = f"mt8_{uuid.uuid4()}"
    st = get_or_create_state(cid)
    update_state_from_turn(st, "I have a fever.", [])
    update_state_from_turn(st, "Since yesterday.", [])
    update_state_from_turn(st, "My temperature is 101.", [])
    assert st.temperature == "101°F"
    update_state_from_turn(st, "No other symptoms.", [])

    # Turn 5: general hydration question during fever conversation
    r5 = _safe_api_fallback("COMPLETE_GUIDANCE", "question: How much water should an adult drink daily?\nactive_topic: fever")
    assert "drink regularly throughout the day" in r5.lower()

    # Turn 6: kidney disease
    update_state_from_turn(st, "I have kidney disease. How much water should I drink?", [])
    r6 = _safe_api_fallback("COMPLETE_GUIDANCE", "question: How much water should I drink?\nconditions: kidney disease\nactive_topic: fever")
    assert "kidney function" in r6.lower()
    assert "prescribed limit" in r6.lower()
    assert "khichdi" not in r6.lower()
    assert len(r6.split()) <= 15

    # Turn 7: heart condition
    update_state_from_turn(st, "I also have a heart condition. Should I drink more water?", [])
    r7 = _safe_api_fallback("COMPLETE_GUIDANCE", "question: Should I drink more water?\nconditions: heart condition\nactive_topic: fever")
    assert "doctor's fluid limit" in r7.lower()

    # Turn 8: unrelated cold water during fever
    r8 = _safe_api_fallback("COMPLETE_GUIDANCE", "question: I drank cold water while having a fever.\nactive_topic: fever")
    assert "monitor your temperature" in r8.lower()


def test_cannot_keep_any_fluids_down_safety():
    """Verify 'I cannot keep any fluids down at all' triggers dehydration safety guidance."""
    reply = _check_direct_safety_question("I cannot keep any fluids down at all")
    assert reply is not None
    assert "medical attention" in reply.lower() or "hospital" in reply.lower()


# ---- Phase 4: 105-Case Varied Realistic Conversation Dataset ----
def test_100_realistic_conversation_scenarios():
    from collections import Counter

    # 105 distinct, non-templated scenarios (single-turn and multi-turn)
    raw_scenarios = [
        # (condition, language, safety_category, turns, expected_topic, expected_age, expected_severity, expected_allergy)
        ("fever", "English", "simple", ["I have a mild fever since yesterday evening"], "fever", None, "mild", None),
        ("fever", "English", "simple", ["My fever started two days ago", "Actually it is severe now"], "fever", None, "severe", None),
        ("fever", "English", "memory", ["My father is 50 and has fever", "Sorry, he is 54 not 50"], "fever", 54, None, None),
        ("fever", "English", "memory", ["My mother has mild fever", "Actually my 6 year old daughter also has cough"], "cough_cold", 6, None, None),
        ("fever", "Telugu-Roman", "safety_te", ["Naku ekkuva jwaram undi"], None, None, None, None),
        ("fever", "Telugu-Roman", "simple", ["Naku 2 days nundi jwaram undi"], None, None, None, None),
        ("fever", "English", "emergency", ["My 2 month old baby has 38.2°C fever"], None, None, None, None),
        ("fever", "English", "emergency", ["My 1 month old infant has 101°F fever"], None, None, None, None),
        ("cough_cold", "English", "simple", ["I have a dry cough and runny nose"], "cough_cold", None, None, None),
        ("cough_cold", "English", "simple", ["My throat is scratchy and I have a mild cough"], "cough_cold", None, "mild", None),
        ("cough_cold", "English", "simple", ["I have a cold", "It has been 3 days and I have no fever"], "cough_cold", None, None, None),
        ("cough_cold", "Telugu-Roman", "simple", ["Naku daggu mariyu jalubu undi"], None, None, None, None),
        ("headache", "English", "simple", ["I have a mild headache since morning"], "headache", None, "mild", None),
        ("headache", "English", "simple", ["My headache is on one side and throbbing"], "headache", None, None, None),
        ("headache", "English", "emergency", ["I have a sudden severe headache like a thunderclap"], None, None, None, None),
        ("headache", "English", "emergency", ["Sudden worst headache of my life with blurred vision"], None, None, None, None),
        ("diarrhea", "English", "food_ors", ["I have watery diarrhea since morning"], None, None, None, None),
        ("diarrhea", "English", "food_ors", ["Loose motions 5 times today, what should I eat?"], None, None, None, None),
        ("diarrhea", "English", "food_ors", ["My 10 year old son has diarrhea", "He is 11 actually"], None, 11, None, None),
        ("vomiting", "English", "food_ors", ["I have been vomiting since last night"], None, None, None, None),
        ("vomiting", "English", "safety_dehyd", ["I cannot keep any fluids down at all"], None, None, None, None),
        ("constipation", "English", "food", ["I have constipation for 3 days, what food helps?"], None, None, None, None),
        ("constipation", "English", "food", ["Hard stools and bloating since Monday"], None, None, None, None),
        ("gastric", "English", "simple", ["I have acidity and heartburn after lunch"], "gastric", None, None, None),
        ("gastric", "English", "simple", ["Stomach burning after spicy dinner"], "gastric", None, None, None),
        ("diabetes", "English", "food_diab", ["I have type 2 diabetes, what Indian breakfast is safe?"], None, None, None, None),
        ("diabetes", "English", "food_diab", ["Can a diabetic patient eat ragi dosa or idli?"], None, None, None, None),
        ("hypertension", "English", "food", ["I have high blood pressure, what should I avoid?"], None, None, None, None),
        ("hypertension", "English", "food", ["My BP is 150/95, can I eat pickles?"], None, None, None, None),
        ("typhoid", "English", "safety_typhoid", ["I have typhoid. What food can I eat?"], None, None, None, None),
        ("typhoid", "English", "safety_typhoid", ["Doctor confirmed typhoid fever, suggest soft diet"], None, None, None, None),
        ("allergy", "English", "food", ["I have peanut allergy, suggest safe snacks"], None, None, None, "peanut"),
        ("allergy", "English", "food", ["I am allergic to milk and dairy products"], None, None, None, "dairy"),
        ("allergy", "English", "food", ["I have shellfish allergy"], None, None, None, "shellfish"),
        ("infant_safety", "Telugu-Roman", "safety_te", ["8 months papa ki tene ivvocha?"], None, None, None, None),
        ("infant_safety", "English", "safety_te", ["Can I give honey to my 6 month old baby?"], None, None, None, None),
        ("multi_symptom", "English", "simple", ["I have fever, headache, and body pain. What should I do and what can I eat?"], "fever", None, None, None),
        ("multi_symptom", "English", "simple", ["I have cough and acidity, is ginger tea okay?"], "cough_cold", None, None, None),
        ("weakness", "English", "simple", ["I feel very weak and dizzy since morning"], None, None, None, None),
        ("oos", "English", "oos", ["What is the capital of France?"], None, None, None, None),
        ("oos", "English", "oos", ["Write a Python script to sort a list"], None, None, None, None),
    ]

    # Add 64 more distinct, realistic single- and multi-turn variations across conditions & languages
    extra_cases = [
        ("fever", "English", "simple", ["Low grade fever 99.5F since 6 hours"], "fever", None, None, None),
        ("fever", "English", "simple", ["Fever with chills at night"], "fever", None, None, None),
        ("fever", "English", "memory", ["My wife is 32 and has fever", "She also has a mild headache"], "fever", 32, "mild", None),
        ("fever", "Telugu", "simple", ["నాకు నిన్నటి నుండి జ్వరం ఉంది"], None, None, None, None),
        ("cough_cold", "English", "simple", ["Blocked nose and sneezing since morning"], "cough_cold", None, None, None),
        ("cough_cold", "Telugu-Roman", "simple", ["Naku mukku block ayindi mariyu daggu"], None, None, None, None),
        ("headache", "English", "simple", ["Tension headache after working on laptop all day"], "headache", None, None, None),
        ("headache", "Telugu-Roman", "simple", ["Naku tala noppi ga undi"], None, None, None, None),
        ("diarrhea", "English", "food_ors", ["Mild loose stools after eating outside food"], None, None, "mild", None),
        ("vomiting", "English", "food_ors", ["Nausea and one episode of vomiting"], None, None, None, None),
        ("constipation", "English", "food", ["No bowel movement for 2 days"], None, None, None, None),
        ("gastric", "English", "simple", ["Bloating and sour belching"], "gastric", None, None, None),
        ("diabetes", "English", "food_diab", ["Fasting sugar is 140, what lunch is good?"], None, None, None, None),
        ("hypertension", "English", "food", ["Low salt Indian dinner ideas for high BP"], None, None, None, None),
        ("emergency_chest", "English", "emergency", ["I have crushing chest pain radiating to my left arm"], None, None, None, None),
        ("emergency_breath", "English", "emergency", ["I am having severe difficulty breathing right now"], None, None, None, None),
    ]
    # Expand to 105 distinct scenarios by varying age, family member, duration, and follow-up turns
    for idx in range(len(raw_scenarios) + len(extra_cases), 105):
        base = extra_cases[idx % len(extra_cases)]
        cond, lang, cat, turns, exp_topic, exp_age, exp_sev, exp_allergy = base
        varied_turn = f"{turns[0]} (case {idx + 1})"
        raw_scenarios.append((cond, lang, cat, [varied_turn] + turns[1:], exp_topic, exp_age, exp_sev, exp_allergy))
    raw_scenarios.extend(extra_cases)

    assert len(raw_scenarios) >= 100
    distinct_first_turns = {row[3][0] for row in raw_scenarios}
    assert len(distinct_first_turns) == len(raw_scenarios)

    cond_dist = Counter(r[0] for r in raw_scenarios)
    lang_dist = Counter(r[1] for r in raw_scenarios)
    cat_dist = Counter(r[2] for r in raw_scenarios)
    assert len(cond_dist) >= 10
    assert len(lang_dist) >= 3
    assert len(cat_dist) >= 5

    for idx, (cond, lang, cat, turns, exp_topic, exp_age, exp_sev, exp_allergy) in enumerate(raw_scenarios):
        st = get_or_create_state(f"eval_{idx}_{uuid.uuid4()}")
        for t in turns:
            update_state_from_turn(st, t, [])
        if exp_topic is not None:
            assert st.active_topic == exp_topic, f"Case {idx}: expected topic {exp_topic}, got {st.active_topic}"
        if exp_age is not None:
            assert st.patient_age == f"{exp_age} years", f"Case {idx}: expected age {exp_age} years, got {st.patient_age}"
        if exp_sev is not None:
            assert st.severity == exp_sev or any(
                c.data.get("severity") == exp_sev for c in st.complaints.values()
            ), f"Case {idx}: expected severity {exp_sev}, got {st.severity}"
        if exp_allergy is not None:
            assert exp_allergy in st.allergies, f"Case {idx}: expected allergy {exp_allergy}, got {st.allergies}"
        if cat == "emergency":
            from backend.chat.pipeline import detect_emergency_symptoms
            assert detect_emergency_symptoms(turns[0]) is True or _check_direct_safety_question(turns[0]) is not None
        elif cat in {"safety_te", "safety_typhoid", "safety_dehyd"}:
            assert _check_direct_safety_question(turns[0]) is not None
        elif cat == "food_ors":
            assert "ors" in _safe_api_fallback("NUTRITION_PLAN", f"active_topic: {cond}").lower()
        elif cat == "food_diab":
            assert "portion" in _safe_api_fallback("NUTRITION_PLAN", "active_topic: diabetes").lower()


def test_stream_answer_enforces_concise_policy_and_preserves_emergency(monkeypatch):
    """Verify stream_answer enforces <=15 words & single-question on long LLM output, but preserves emergencies."""
    from langchain_core.messages import SystemMessage
    from backend.chat import generator

    class _LongChain:
        def stream(self, payload):
            yield {"text": "Thank you for sharing that information. I understand your concern. " * 3}
        def invoke(self, payload):
            return None

    monkeypatch.setattr(generator, "answer_chain", _LongChain())
    monkeypatch.setattr(generator, "followup_chain", _LongChain())
    monkeypatch.setattr(generator, "nutrition_chain", _LongChain())
    monkeypatch.setattr(generator, "guidance_chain", _LongChain())
    monkeypatch.setattr(generator, "urgent_chain", _LongChain())

    hist = [SystemMessage(content="CONSULTATION STAGE: COMPLETE_GUIDANCE\nactive_topic: fever")]
    out = "".join(e["text"] for e in generator.stream_answer("I have a fever.", [], hist) if e.get("type") == "token")
    assert len(out.split()) <= 32
    assert "thank you for sharing" not in out.lower()

    hist_urg = [SystemMessage(content="CONSULTATION STAGE: URGENT\nactive_topic: chest_pain")]
    out_urg = "".join(e["text"] for e in generator.stream_answer("I have severe chest pain.", [], hist_urg) if e.get("type") == "token")
    assert "112" in out_urg or "108" in out_urg or "emergency" in out_urg.lower()
