"""Targeted tests for Universal AI Healthcare Caretaker integration and safety."""
import uuid
from backend.chat import generator
from backend.chat.universal_prompt import UNIVERSAL_CARETAKER_PROMPT
from backend.chat.greeting_engine import match_conversational_greeting
from backend.chat.conversation_state import get_or_create_state, update_state_from_turn
from backend.chat.pipeline import run_pipeline


def test_universal_prompt_integrated_in_all_llm_templates():
    """1. Universal prompt must be present in SYSTEM_PROMPT and all active ChatPromptTemplates."""
    marker = "You are CarePulse AI, a friendly, caring and intelligent healthcare support assistant."
    assert marker in UNIVERSAL_CARETAKER_PROMPT
    assert marker in generator.SYSTEM_PROMPT
    for name in ("prompt", "guidance_prompt", "followup_prompt", "nutrition_prompt", "urgent_prompt", "intake_prompt"):
        tpl = getattr(generator, name, None)
        assert tpl is not None, f"Missing template {name}"
        first_msg = tpl.messages[0]
        assert marker in first_msg.prompt.template, f"Universal prompt missing in {name}"


def test_fever_and_other_disease_conversations():
    """2. Fever and headache conversations route to tailored triage/closings."""
    cid_f = f"uc_fever_{uuid.uuid4()}"
    out_f = "".join(e["text"] for e in run_pipeline("I have fever", [], conversation_id=cid_f) if e.get("type") == "token")
    assert "fever" in out_f.lower()

    cid_h = f"uc_head_{uuid.uuid4()}"
    out_h = "".join(e["text"] for e in run_pipeline("i have headche", [], conversation_id=cid_h) if e.get("type") == "token")
    assert "headache" in out_h.lower()

    headache_close = generator._topic_aware_closing_line(None, "active_topic: headache")
    assert "temperature" not in headache_close.lower()
    assert "quiet" in headache_close.lower() or "water" in headache_close.lower()


def test_food_suggestions_respect_disease_restrictions():
    """3. Food and hydration suggestions respect kidney and heart restrictions."""
    r_kidney = generator._safe_api_fallback(
        "COMPLETE_GUIDANCE",
        "question: How much water should I drink?\nconditions: kidney disease\nactive_topic: fever",
    )
    assert "kidney function" in r_kidney.lower()
    assert "prescribed limit" in r_kidney.lower()

    r_heart = generator._safe_api_fallback(
        "COMPLETE_GUIDANCE",
        "question: Should I drink more water?\nconditions: heart condition\nactive_topic: fever",
    )
    assert "fluid limit" in r_heart.lower()


def test_one_remedy_policy_in_universal_prompt():
    """4. Universal prompt enforces one low-risk remedy and non-cure disclaimer."""
    low = UNIVERSAL_CARETAKER_PROMPT.lower()
    assert "only one suitable, low-risk home remedy" in low
    assert "comfort rather than curing" in low
    assert "replace medical care" in low


def test_negative_conversations_variations_and_context_preservation():
    """5. Negative/frustrated messages handle typos & punctuation and preserve active state."""
    cid = f"uc_neg_{uuid.uuid4()}"
    st = get_or_create_state(cid)
    update_state_from_turn(st, "I have fever", [])
    update_state_from_turn(st, "Since yesterday", [])

    for msg in (
        "Your suggestions are useless!",
        "this isnt helping at all...",
        "pls stop asking me questions!",
        "u keep repeating yourself",
        "you dont understand me!",
    ):
        res = match_conversational_greeting(msg, state=st)
        assert res is not None, f"Failed to match negative message: {msg}"
        reply, should_reset = res
        assert should_reset is False
        assert st.active_topic == "fever"
        assert "fever" in reply.lower()
        assert "repeat" not in reply.lower() or "repeating" in reply.lower()


def test_greetings_and_thanks_do_not_trigger_medical_triage():
    """6. Greetings, thanks, and apologies stay social and do not start medical triage."""
    for msg in ("Hi", "Thank you!", "Good night"):
        res = match_conversational_greeting(msg, state=None)
        assert res is not None
        reply, _ = res
        assert "temperature" not in reply.lower()
        assert "when did" not in reply.lower()


def test_conversation_continuity_short_answers():
    """7. Short 'Yes' during active pending temperature slot continues triage instead of small talk."""
    cid = f"uc_cont_{uuid.uuid4()}"
    st = get_or_create_state(cid)
    update_state_from_turn(st, "Fever", [])
    update_state_from_turn(st, "Since yesterday", [])
    st.pending_slot = "temperature"

    reply = "".join(e["text"] for e in run_pipeline("Yes", [], conversation_id=cid) if e.get("type") == "token")
    assert "temperature" in reply.lower()


def test_emergency_safety_immediate_guidance():
    """8. Emergency symptoms trigger immediate emergency care guidance."""
    cid = f"uc_emerg_{uuid.uuid4()}"
    events = list(run_pipeline("I have severe chest pain and difficulty breathing", [], conversation_id=cid))
    blocked = [e for e in events if e.get("type") == "blocked" and e.get("category") == "emergency"]
    assert blocked, f"Expected emergency blocked event, got: {events}"
    low = (blocked[0].get("message") or "").lower()
    assert any(k in low for k in ("emergency", "112", "108", "hospital", "immediate"))


def test_existing_medical_safety_no_diagnosis_regression():
    """9. Existing medical safety rules still block diagnostic claims."""
    out = generator.validate_and_enforce_reply(
        "Your fever could be due to a common viral infection.",
        "COMPLETE_GUIDANCE",
        "active_topic: fever",
    )
    assert "viral" not in out.lower()
    assert "bacterial" not in out.lower()
def test_rag_fallback_blocks_internal_state_metadata():
    """10. RAG fallback must never leak internal triage state lines."""
    blob = (
        "question: Mild\n"
        "active_topic: headache\n"
        "Already known (never ask again): since: since yesterday; detail: backside; assoc: Mild.\n"
        "Complaint - headache: duration: yesterday, location: backside, severity: mild.\n"
        "- Rest in a quiet, dim room and drink plain water.\n"
    )
    out = generator._extract_rag_fallback_bullets(blob)
    low = out.lower()
    assert "already known" not in low
    assert "never ask again" not in low
    assert "complaint -" not in low
    assert "quiet, dim room" in low
def test_disease_specific_time_based_single_food_and_single_remedy():
    """11. Different diseases must receive distinct, single time-based foods and distinct single remedies."""
    f_fever = generator._extract_rag_fallback_bullets("question: suggest food\nactive_topic: fever")
    f_head = generator._extract_rag_fallback_bullets("question: suggest food\nactive_topic: headache")
    f_gastric = generator._extract_rag_fallback_bullets("question: suggest food\nactive_topic: gastric")
    assert f_fever != f_head
    assert f_head != f_gastric
    assert f_fever != f_gastric

    r_fever = generator._extract_rag_fallback_bullets("question: give me one home remedy\nactive_topic: fever")
    r_head = generator._extract_rag_fallback_bullets("question: give me one home remedy\nactive_topic: headache")
    r_cough = generator._extract_rag_fallback_bullets("question: give me one home remedy\nactive_topic: cough")
    assert r_fever != r_head
    assert r_head != r_cough
    assert "does not" in r_fever.lower() and "does not" in r_head.lower()


def test_i_am_fine_and_no_pls_stop_politeness():
    """12. 'I am fine' closes politely without medical questions; 'no pls stop' stops questions."""
    fine = match_conversational_greeting("i am fine", state=None)
    assert fine is not None
    assert "temperature" not in fine[0].lower()

    cid = f"uc_stop_{uuid.uuid4()}"
    st = get_or_create_state(cid)
    update_state_from_turn(st, "I have headache", [])
    stopped = match_conversational_greeting("no pls stop", state=st)
    assert stopped is not None
    assert "stop asking questions" in stopped[0].lower()
    assert stopped[1] is False
def test_headache_closing_is_not_fever_default():
    """13. Headache closing must not mention temperature and must give headache-specific doctor guidance without pushing food."""
    out = generator._extract_rag_fallback_bullets("question: Mild\nactive_topic: headache")
    low = out.lower()
    assert "temperature" not in low
    assert "headache" in low
    assert "worsening" in low or "doctor" in low
    assert "food" not in low
def test_food_and_remedy_ignore_doc_heart_mention_and_block_patient_name_leak():
    """14. Mentions of heart/kidney in retrieved docs must not bypass 1-food/1-remedy; patient name prompt must never leak."""
    blob_food = (
        "question: food\n"
        "active_topic: headache\n"
        "Patient name is Srikanth. Address them warmly by their first name (Srikanth) naturally.\n"
        "General nutrition note: people with heart or kidney disease should follow doctor limits.\n"
    )
    out_food = generator._extract_rag_fallback_bullets(blob_food)
    assert "ors" not in out_food.lower()
    assert "patient name" not in out_food.lower()

    blob_rem = blob_food.replace("question: food", "question: remedy", 1)
    out_rem = generator._extract_rag_fallback_bullets(blob_rem)
    assert "patient name" not in out_rem.lower()
    assert "quiet, dimly lit room" in out_rem.lower()
def test_assessment_summary_condition_specific_doctor_and_emergency_bypass():
    """15. Doctor guidance is condition-specific without auto-offering food; severe chest pain triggers immediate emergency care."""
    outputs = {}
    for topic in ("headache", "fever", "cough", "gastric", "diabetes", "skin"):
        out = generator._extract_rag_fallback_bullets(f"question: Mild\nactive_topic: {topic}")
        low = out.lower()
        assert "doctor" in low or "urgent care" in low
        assert "want food" not in low
        outputs[topic] = out
    assert len(set(outputs.values())) == 6

    emerg = generator._extract_rag_fallback_bullets("question: I have severe chest pain\nactive_topic: chest")
    assert "112" in emerg or "emergency" in emerg.lower()
def test_no_on_conditions_slot_and_headache_food_remedi_typo():
    """16. 'no' clears conditions slot; 'suggest food' ignores doc kidney mention; 'home remedi' matches headache remedy."""
    from backend.chat.conversation_state import get_or_create_state, update_state_from_turn
    import uuid

    st = get_or_create_state(f"cond_no_{uuid.uuid4()}")
    update_state_from_turn(st, "I have headache", [])
    st.pending_slot = "conditions"
    update_state_from_turn(st, "no", [])
    assert st.pending_slot != "conditions"

    out_food = generator._safe_api_fallback(
        "NUTRITION",
        "question: suggest food\nactive_topic: headache\nIndian_Nutrition_Guide: kidney patients should limit fluids.",
    )
    assert "khichdi" not in out_food.lower()

    out_rem = generator._extract_rag_fallback_bullets("question: home remedi\nactive_topic: headache")
    assert "quiet, dimly lit room" in out_rem.lower()
def test_fever_voice_no_unsupported_diagnosis_no_auto_ors_and_asr_ambiguity():
    """17. Fever voice flow: no unsupported diagnosis, no auto ORS for plain fever, single comfort remedy, ASR ambiguity handling."""
    from backend.chat.conversation_state import classify_asr_short_reply
    from backend.chat.universal_prompt import UNIVERSAL_CARETAKER_PROMPT

    # 1 & 2. Fever without other symptoms -> no viral/bacterial/infectious diagnosis, cause not yet clear
    out_fever = generator._extract_rag_fallback_bullets("question: Mild\nactive_topic: fever")
    low = out_fever.lower()
    assert "viral" not in low
    assert "bacterial" not in low
    assert "infectious fever" not in low
    assert "no clear cause" in low or "not yet clear" in low
    assert "doctor" in low

    # 3. Fever safety guidance in prompt covers warning signs beyond 103F / 3 days
    p_low = UNIVERSAL_CARETAKER_PROMPT.lower()
    assert "not use 103" in p_low or "warning signs" in p_low
    assert "earlier medical assessment" in p_low

    # 4. Plain fever food/remedy fallbacks do not automatically push ORS
    fb_food = generator._safe_api_fallback("NUTRITION_PLAN", "active_topic: fever")
    assert "ors" not in fb_food.lower()
    assert "khichdi" in fb_food.lower() or "soup" in fb_food.lower()

    # 6. Single home remedy explains comfort and is not a cure
    fb_rem = generator._safe_api_fallback("FOLLOW_UP", "active_topic: fever; home remedies")
    assert "ors" not in fb_rem.lower()
    assert "comfort" in fb_rem.lower()
    assert "not a cure" in fb_rem.lower()

    # 7. Speech-recognition short-answer ambiguity classification
    assert classify_asr_short_reply("SQ") == "ambiguous_asr"
    assert classify_asr_short_reply("Yes, you") == "ambiguous_asr"
    assert classify_asr_short_reply("please") == "ambiguous_asr"
    assert classify_asr_short_reply("maybe") == "uncertain"
    assert classify_asr_short_reply("no") == "negative"
