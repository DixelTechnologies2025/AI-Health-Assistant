from backend.chat.voice_live import build_live_setup_message, execute_carepulse_tool


def test_build_live_setup_message_includes_carepulse_tool():
    setup = build_live_setup_message()
    tools = setup["setup"]["tools"][0]["functionDeclarations"]
    assert any(t["name"] == "carepulse_medical_answer" for t in tools)
    assert setup["setup"]["generationConfig"]["responseModalities"] == ["AUDIO"]


def test_execute_carepulse_tool_preserves_safety_and_history():
    history = []
    reply = execute_carepulse_tool(
        "I have kidney disease. How much water should I drink?",
        history,
        conversation_id="voice_live_test_1",
    )
    assert "kidney" in reply.lower() or "limit" in reply.lower()
    assert len(history) == 2


def test_all_six_voice_profiles_mapped_to_distinct_voices():
    from backend.chat.voice_live import VOICE_PROFILES, build_live_setup_message

    assert len(VOICE_PROFILES) == 6
    edge_voices = {v["edge_voice"] for v in VOICE_PROFILES.values()}
    gemini_voices = {v["gemini_voice"] for v in VOICE_PROFILES.values()}
    assert len(edge_voices) == 6
    assert len(gemini_voices) == 6
    for vid, profile in VOICE_PROFILES.items():
        setup = build_live_setup_message(voice_id=vid)
        assert (
            setup["setup"]["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"]
            == profile["gemini_voice"]
        )


def test_execute_carepulse_tool_multi_turn_preserves_context():
    history = []
    r1 = execute_carepulse_tool("I have a fever.", history, conversation_id="vl_mt_1")
    assert r1
    assert len(history) == 2
    r2 = execute_carepulse_tool("I also have kidney disease. How much water should I drink?", history, conversation_id="vl_mt_1")
    assert "kidney" in r2.lower() or "limit" in r2.lower()
    assert len(history) == 4
