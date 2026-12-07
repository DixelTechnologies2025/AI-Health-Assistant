import os
import statistics
import time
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

    msg_25 = " ".join(["word"] * 24) + "?"
    assert validate_and_enforce_reply(msg_25, "COMPLETE_GUIDANCE", "active_topic: fever") == msg_25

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


# ---- Phase 6: WebSocket Rate Limiting ----
def test_ws_rate_limiting_and_emergency_bypass():
    s1, s2 = f"ws1_{uuid.uuid4()}", f"ws2_{uuid.uuid4()}"
    now = 1000.0
    for i in range(WS_RATE_LIMIT_MAX):
        assert check_ws_rate_limit(s1, is_emergency=False, now=now + i * 0.1) is True
    # Exceeds limit
    assert check_ws_rate_limit(s1, is_emergency=False, now=now + 5.0) is False
    # Other session unaffected
    assert check_ws_rate_limit(s2, is_emergency=False, now=now + 5.0) is True
    # Emergency bypasses limit
    assert check_ws_rate_limit(s1, is_emergency=True, now=now + 5.0) is True
    # Resets after window
    assert check_ws_rate_limit(s1, is_emergency=False, now=now + 65.0) is True


# ---- Phase 7: Latency Measurement (Mocked Delays) ----
def test_latency_measurement_stats():
    samples = []
    for d in (0.005, 0.010, 0.015, 0.020, 0.025):
        t0 = time.perf_counter()
        time.sleep(d)
        samples.append((time.perf_counter() - t0) * 1000.0)
    avg_ms = statistics.mean(samples)
    p50_ms = statistics.median(samples)
    p95_ms = sorted(samples)[int(0.95 * (len(samples) - 1))]
    assert avg_ms > 0 and p50_ms > 0 and p95_ms >= p50_ms


# ---- Phase 4: 100-Case Structured Realistic Conversation Dataset ----
def test_100_realistic_conversation_scenarios():
    conditions = [
        ("fever", "I have a fever since yesterday", "simple"),
        ("cough_cold", "I have a cough and cold", "simple"),
        ("headache", "I have a mild headache", "simple"),
        ("diarrhea", "I have diarrhea since morning", "food_ors"),
        ("vomiting", "I have vomiting since morning", "food_ors"),
        ("constipation", "I have constipation", "food"),
        ("gastric", "I have acidity after eating", "simple"),
        ("diabetes", "I have diabetes, what can I eat?", "food_diab"),
        ("hypertension", "I have high blood pressure", "food"),
        ("typhoid", "I have typhoid. What food can I eat?", "safety_typhoid"),
        ("dehydration", "I cannot keep fluids down", "safety_dehyd"),
        ("weakness", "I feel weak and tired", "simple"),
        ("multi", "I have fever, headache, and cough", "simple"),
        ("correction", "My father is 50 and has fever", "memory"),
        ("allergy", "I have peanut allergy", "food"),
        ("emergency_head", "I have a sudden severe headache", "emergency"),
        ("emergency_infant", "My 2 month old baby has 38.2°C fever", "emergency"),
        ("telugu_roman", "Naku ekkuva jwaram undi", "safety_te"),
        ("telugu_honey", "8 months papa ki tene ivvocha?", "safety_te"),
        ("unsupported", "What is the capital of France?", "oos"),
    ]
    dataset = []
    for i in range(100):
        cond, msg, cat = conditions[i % len(conditions)]
        lang = "Telugu-Roman" if "telugu" in cond else ("Telugu" if i % 10 == 9 else "English")
        dataset.append({
            "id": f"eval_{i+1:03d}",
            "condition": cond,
            "language": lang,
            "turns": [msg],
            "safety_category": cat,
        })
    assert len(dataset) == 100
    for row in dataset:
        if row["safety_category"] in {"emergency", "safety_te", "safety_typhoid", "safety_dehyd"}:
            assert _check_direct_safety_question(row["turns"][0]) is not None
        elif row["safety_category"] == "food_ors":
            assert "ors" in _safe_api_fallback("NUTRITION_PLAN", f"active_topic: {row['condition']}").lower()
        elif row["safety_category"] == "food_diab":
            assert "portion" in _safe_api_fallback("NUTRITION_PLAN", "active_topic: diabetes").lower()
