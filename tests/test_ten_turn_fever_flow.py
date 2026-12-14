import uuid
import pytest


def _ask(run_pipeline, q: str, hist: list[dict], cid: str) -> str:
    ans = "".join(
        e.get("text", "") for e in run_pipeline(q, hist, conversation_id=cid) if e.get("type") == "token"
    ).strip()
    hist.append({"role": "user", "content": q})
    hist.append({"role": "assistant", "content": ans})
    return ans


def test_ten_turn_fever_flow_offline_fallback(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    from backend.chat import generator
    from backend.chat.conversation_state import get_or_create_state
    from backend.chat.pipeline import run_pipeline

    class _FailChain:
        def stream(self, *a, **kw):
            raise RuntimeError("simulated APIConnectionError")
        def invoke(self, *a, **kw):
            raise RuntimeError("simulated APIConnectionError")

    monkeypatch.setattr(generator, "answer_chain", _FailChain())
    monkeypatch.setattr(generator, "followup_chain", _FailChain())
    monkeypatch.setattr(generator, "nutrition_chain", _FailChain())

    cid = f"tt10_{uuid.uuid4()}"
    hist: list[dict] = []

    r1 = _ask(run_pipeline, "Hi", hist, cid)
    r2 = _ask(run_pipeline, "I am fine", hist, cid)
    r3 = _ask(run_pipeline, "I have fever", hist, cid)
    r4 = _ask(run_pipeline, "Today", hist, cid)
    r5 = _ask(run_pipeline, "I do not know", hist, cid)
    r6 = _ask(run_pipeline, "No", hist, cid)
    assert get_or_create_state(cid).active_topic == "fever"
    assert "headache" not in r6.lower(), f"T6 returned headache advice: {r6}"

    r7 = _ask(run_pipeline, "Yes", hist, cid)
    assert "okay! go ahead" not in r7.lower(), f"T7 returned Go ahead: {r7}"

    r8 = _ask(run_pipeline, "Yes", hist, cid)
    assert "okay! go ahead" not in r8.lower(), f"T8 returned Go ahead: {r8}"

    r9 = _ask(run_pipeline, "Suggest food", hist, cid)
    assert "rice" in r9.lower() or "khichdi" in r9.lower() or "idli" in r9.lower() or "curd" in r9.lower(), f"T9 did not return food: {r9}"

    r10 = _ask(run_pipeline, "No, thank you", hist, cid)
    assert "remedy" not in r10.lower(), f"T10 offered another remedy: {r10}"
