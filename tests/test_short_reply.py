from backend.chat.short_reply import ShortReplier, clear_short_replier, get_short_replier


def test_short_replier_enforces_15_word_limit_and_one_question():
    sr = ShortReplier(max_words=15)
    long_text = (
        "Sorry you're feeling unwell. Drink plenty of water, rest in a cool room, "
        "wear light clothes, and eat soft khichdi. When did the fever start? "
        "Do you also have a cough?"
    )
    out = sr(long_text, "I have a fever.")
    assert len(out.split()) <= 15
    assert out.count("?") <= 1


def test_short_replier_preserves_emergency_and_safety():
    sr = ShortReplier(max_words=15)
    emerg = "Please seek emergency medical care (112 / 108) or visit the nearest hospital right away."
    assert sr(emerg, "I have chest pain") == emerg

    kidney = "Fluid needs depend on your kidney function. Follow your doctor's prescribed limit."
    assert sr(kidney, "kidney disease") == kidney


def test_short_replier_question_memory_and_session_isolation():
    s1 = get_short_replier("sess_a")
    s2 = get_short_replier("sess_b")
    r1 = s1("Rest well.", "I have a fever.")
    r2 = s1("Rest well.", "I have a fever.")
    assert r1 != r2
    assert s2("Rest well.", "I have a fever.") == r1


def test_validate_and_enforce_reply_uses_short_replier(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    from backend.chat.generator import validate_and_enforce_reply

    long_llm = "Sorry you're uncomfortable. Drink water slowly and rest. When did the headache start?"
    out = validate_and_enforce_reply(long_llm, "COMPLETE_GUIDANCE", "I have a headache.")
    assert len(out.split()) <= 15
    assert out.count("?") <= 1


def test_clear_short_replier_resets_session():
    s1 = get_short_replier("sess_clear")
    s1("Rest well.", "I have a fever.")
    assert len(s1.asked) == 1
    clear_short_replier("sess_clear")
    s2 = get_short_replier("sess_clear")
    assert s2 is not s1
    assert len(s2.asked) == 0


def test_chat_and_voice_tool_produce_identical_multi_turn_responses(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    from backend.chat.pipeline import run_pipeline
    from backend.chat.voice_live import execute_carepulse_tool

    turns = ["I have a fever.", "Since yesterday.", "I have kidney disease. How much water should I drink?"]
    chat_hist, voice_hist = [], []
    for q in turns:
        chat_out = "".join(
            e.get("text", "") for e in run_pipeline(q, chat_hist, conversation_id="cmp_chat_1") if e.get("type") == "token"
        ).strip()
        chat_hist.append({"role": "user", "content": q})
        chat_hist.append({"role": "assistant", "content": chat_out})

        voice_out = execute_carepulse_tool(q, voice_hist, conversation_id="cmp_voice_1")
        assert chat_out == voice_out
