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
