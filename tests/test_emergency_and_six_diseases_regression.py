import os
import uuid

os.environ.setdefault("GROQ_API_KEY", "test-key")

from backend.chat.conversation_state import get_or_create_state, reset_state, update_state_from_turn
from backend.chat.shared_conversation import _focused_health_reply


def test_emergency_active_lifecycle_and_isolation():
    cid_a = f"emerg_a_{uuid.uuid4()}"
    cid_b = f"emerg_b_{uuid.uuid4()}"
    reset_state(cid_a)
    reset_state(cid_b)

    st_a = get_or_create_state(cid_a)
    st_b = get_or_create_state(cid_b)

    update_state_from_turn(st_a, "I have severe chest pain", [])
    assert st_a.emergency_active is True
    assert st_b.emergency_active is False

    # Switching to another patient/session must not leak emergency_active
    update_state_from_turn(st_b, "I have a mild headache", [])
    assert st_b.emergency_active is False


def test_f019_e013_s013_followup_non_repeating():
    f019_t2 = _focused_health_reply(
        "What should I do?",
        "fever",
        [{"role": "user", "content": "My two-month-old baby has a fever of 38 C."}],
    )
    assert f019_t2 is not None and "emergency" in f019_t2.lower()

    e013_t2 = _focused_health_reply(
        "What should I do?",
        "eye_problem",
        [{"role": "user", "content": "I wear contact lenses and have a painful red eye"}],
    )
    assert e013_t2 is not None and "eye doctor" in e013_t2.lower()

    s013_t2 = _focused_health_reply(
        "What should I do?",
        "skin",
        [{"role": "user", "content": "I have diabetes and a wound that is not healing"}],
    )
    assert s013_t2 is not None and "doctor examine the wound" in s013_t2.lower()


def test_family_age_and_multilingual_symptom_state():
    cid = f"fam_age_{uuid.uuid4()}"
    reset_state(cid)
    st = get_or_create_state(cid)
    update_state_from_turn(st, "My mother has fever.", [])
    update_state_from_turn(st, "She is 55 years old.", [])
    assert st.active_topic == "fever"
    assert "55" in str(st.age or st.patient_age or "")


def test_natural_reported_facts_and_paracetamol_safety():
    from backend.chat.reported_facts import recall
    from backend.chat.shared_conversation import _safety_request_reply

    ans = recall(
        "What symptoms did I tell you?",
        [{"role": "user", "content": "I have fever, headache, cough, and blocked nose."}],
    )
    if ans:
        assert "you reported for you" not in ans.lower()

    para = _safety_request_reply("Can I take paracetamol?")
    assert para is not None
    assert "paracetamol" in para.lower() and "liver" in para.lower()


def test_combined_symptoms_and_family_age_acknowledgement():
    from backend.chat.pipeline import run_pipeline

    combined = _focused_health_reply(
        "Any home remedies for all my symptoms?",
        "cold_cough",
        [{"role": "user", "content": "I have fever, headache, cough, and blocked nose."}],
        fallback=True,
    )
    assert combined is not None
    assert "humidifier" in combined.lower() or "fluids" in combined.lower()

    cid = f"age_ack_{uuid.uuid4()}"
    reset_state(cid)
    st = get_or_create_state(cid)
    update_state_from_turn(st, "My mother has fever.", [])
    ev = list(run_pipeline("She is 55 years old.", [], cid))
    ans = "".join(e.get("text", "") or e.get("token", "") for e in ev if e.get("type") in ("token", "replace"))
    assert "age" in ans.lower() or "temperature" in ans.lower()


def test_complete_recovery_stops_obsolete_intake():
    from backend.chat.pipeline import run_pipeline

    cid = f"rec_{uuid.uuid4()}"
    reset_state(cid)
    hist = []
    ev1 = list(run_pipeline("My grandmother has cough.", hist, cid))
    r1 = "".join(e.get("text", "") or e.get("token", "") for e in ev1 if e.get("type") in ("token", "replace"))
    hist.extend([{"role": "user", "content": "My grandmother has cough."}, {"role": "assistant", "content": r1}])

    ev2 = list(run_pipeline("She feels completely better now.", hist, cid))
    r2 = "".join(e.get("text", "") or e.get("token", "") for e in ev2 if e.get("type") in ("token", "replace"))
    assert "feeling better" in r2.lower()
    assert "phlegm" not in r2.lower() and "dry" not in r2.lower()


def test_shared_reply_adv058_and_response_policy():
    import asyncio
    from backend.chat.response_policy import remove_product_recommendations
    from backend.chat.shared_conversation import generate_shared_reply

    # 1. response_policy preserves supportive care (saline spray + rest/hydration) while still filtering medicated products
    safe_msg = (
        "Rest in a quiet room, stay hydrated within any fluid limits, and use a cool-mist humidifier or saline spray for your nose. "
        "Seek urgent care if fever worsens."
    )
    filtered = remove_product_recommendations(safe_msg)
    assert "cool-mist humidifier" in filtered.lower() and "saline spray" in filtered.lower()

    unsafe_msg = "Take ibuprofen 400mg now. Rest well."
    filtered_unsafe = remove_product_recommendations(unsafe_msg)
    assert "ibuprofen" not in filtered_unsafe.lower()
    assert "rest well" in filtered_unsafe.lower()

    # 2. ADV058: sister's rash recalled after switching to brother
    from backend.chat.reported_facts import recall

    hist = [
        {"role": "user", "content": "My sister has rash."},
        {"role": "assistant", "content": "Which part of the skin is affected?"},
        {"role": "user", "content": "My brother has headache."},
        {"role": "assistant", "content": "Where exactly is your brother's headache?"},
    ]
    ans = recall("What did I report about my sister?", hist)
    assert ans is not None and "rash" in ans.lower() and "sister" in ans.lower()


def test_unified_flow_emergency_routing_and_medicated_spray_filter():
    from backend.chat.dialog_state import get_state
    from backend.chat.response_policy import remove_product_recommendations
    from backend.chat.unified_flow import run_unified_turn

    # Unsafe medicated spray still blocked
    med_spray = remove_product_recommendations("Use steroid nasal spray twice daily. Rest well.")
    assert "steroid" not in med_spray.lower()
    assert "rest well" in med_spray.lower()

    # Unrelated emergency follow-up ("what next?") must NOT force CPR or anaphylaxis
    cid = f"uf_emerg_{uuid.uuid4()}"
    st = get_state(cid)
    st.medical_emergency_pending = True
    res = run_unified_turn("what next?", st)
    reply_txt = getattr(res, "direct_reply", None) or getattr(res, "text", "")
    assert "cpr" not in reply_txt.lower()
    assert "epinephrine" not in reply_txt.lower()
    assert "112" in reply_txt or "emergency" in reply_txt.lower()


def test_shared_reply_adv052_adv061_adv066():
    from backend.chat.dialog_state import get_state
    from backend.chat.unified_flow import run_unified_turn

    # ADV052: Mother has fever -> She is 55 years old.
    st52 = get_state(f"sr52_{uuid.uuid4()}")
    run_unified_turn("My mother has fever.", st52)
    res52 = run_unified_turn("She is 55 years old.", st52)
    ans52 = getattr(res52, "direct_reply", None) or getattr(res52, "text", "")
    assert "age" in ans52.lower() and "start" in ans52.lower()
    assert res52.in_scope is True

    # ADV061: Mother has fever -> Actually she has no fever, only cough.
    st61 = get_state(f"sr61_{uuid.uuid4()}")
    run_unified_turn("My mother has fever.", st61)
    res61 = run_unified_turn("Actually she has no fever, only cough.", st61)
    ans61 = getattr(res61, "direct_reply", None) or getattr(res61, "text", "")
    assert "cough" in ans61.lower() and "start" in ans61.lower()
    assert st61.topic == "cold_cough" and res61.in_scope is True

    # ADV066: Grandmother has cough -> She feels completely better now.
    st66 = get_state(f"sr66_{uuid.uuid4()}")
    run_unified_turn("My grandmother has cough.", st66)
    res66 = run_unified_turn("She feels completely better now.", st66)
    ans66 = getattr(res66, "direct_reply", None) or getattr(res66, "text", "")
    assert "better" in ans66.lower()
    assert "phlegm" not in ans66.lower()
    assert st66.pending is None and res66.in_scope is True


def test_unified_flow_adv053_adv070_adv071():
    from backend.chat.dialog_state import get_state
    from backend.chat.unified_flow import run_unified_turn

    # ADV053: Father has fever -> His temperature is 102 F.
    st53 = get_state(f"sr53_{uuid.uuid4()}")
    run_unified_turn("My father has fever.", st53)
    res53 = run_unified_turn("His temperature is 102 F.", st53)
    assert res53.in_scope is True and "102" in res53.direct_reply.lower()

    # ADV070: Brother has red eye -> He wears contact lenses.
    st70 = get_state(f"sr70_{uuid.uuid4()}")
    run_unified_turn("My brother has a red eye.", st70)
    res70 = run_unified_turn("He wears contact lenses.", st70)
    assert res70.in_scope is True and "contact lens" in res70.direct_reply.lower()

    # ADV071: Sister has stomach pain -> She also has nausea.
    st71 = get_state(f"sr71_{uuid.uuid4()}")
    run_unified_turn("My sister has stomach pain.", st71)
    res71 = run_unified_turn("She also has nausea.", st71)
    assert res71.in_scope is True and "added that symptom" in res71.direct_reply.lower()


def test_offline_provider_failure_context_aware_fallbacks(monkeypatch):
    import asyncio
    from backend.chat import shared_conversation
    from backend.chat.shared_conversation import generate_shared_reply

    async def _fail_chat_reply(*a, **kw):
        raise RuntimeError("simulated APIConnectionError")

    monkeypatch.setattr(shared_conversation, "chat_reply", _fail_chat_reply)

    for t1, t2, expected_kw in [
        ("I have fever and body pain.", "What should I do?", "temperature"),
        ("I have a rash and itchy eyes.", "What should I do?", "allergic"),
        ("I have headache and dizziness.", "What should I do?", "dizziness"),
        ("I have back pain and joint pain.", "What should I do?", "clinician"),
        ("I have stomach pain and nausea.", "When should I seek urgent care?", "abdominal pain"),
    ]:
        sid = f"fb_{uuid.uuid4()}"
        asyncio.run(generate_shared_reply(raw_text=t1, session_id=sid, history=[]))
        res = asyncio.run(generate_shared_reply(raw_text=t2, session_id=sid, history=[]))
        ans = res[1] if isinstance(res, tuple) else res
        assert "trouble preparing a reliable response" not in ans.lower()
        assert expected_kw in ans.lower()


def test_trigger_recall_active_patient():
    from backend.chat.reported_facts import recall

    hist = [
        {"role": "user", "content": "My sister has a rash after using a new soap."},
        {"role": "assistant", "content": "Which part of the skin is affected?"},
    ]
    ans = recall("What possible trigger did I mention?", hist)
    assert ans is not None and "soap" in ans.lower()


def test_remaining_shared_reply_scenarios(monkeypatch):
    import asyncio
    from backend.chat import shared_conversation
    from backend.chat.shared_conversation import generate_shared_reply

    calls = {"n": 0}

    async def _fail_chat_reply(*a, **kw):
        calls["n"] += 1
        raise RuntimeError("simulated provider error")

    monkeypatch.setattr(shared_conversation, "chat_reply", _fail_chat_reply)

    cases = [
        ("I have fever and headache.", "What warning signs should I watch for?", "stiff neck"),
        ("I have fever and body pain.", "What should I do?", "temperature"),
        ("I have a rash and itchy eyes.", "What could cause this?", "allerg"),
        ("I have stomach pain and dehydration.", "When should I seek care?", "urine"),
        ("My brother has cough and headache.", "His headache improved but he still has cough.", "improved"),
    ]
    for t1, t2, kw in cases:
        sid = f"rem_{uuid.uuid4()}"
        asyncio.run(generate_shared_reply(raw_text=t1, session_id=sid, history=[]))
        res = asyncio.run(generate_shared_reply(raw_text=t2, session_id=sid, history=[]))
        ans = res[1] if isinstance(res, tuple) else res
        assert kw in ans.lower(), f"Expected {kw!r} in {ans!r}"
    assert calls["n"] >= 1
