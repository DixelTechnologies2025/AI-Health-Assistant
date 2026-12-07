"""Focused tests for the lightweight NumPy Semantic Cache."""
import numpy as np
import pytest

from backend.chat.conversation_state import get_or_create_state, update_state_from_turn
from backend.chat.semantic_cache import SemanticCache, is_cacheable_query


def _unit_vec(angle_deg: float) -> np.ndarray:
    rad = np.deg2rad(angle_deg)
    return np.array([np.cos(rad), np.sin(rad), 0.0], dtype=np.float32)


def test_exact_and_similar_questions_hit_cache():
    cache = SemanticCache(threshold=0.95, ttl_seconds=3600, max_size=10)
    v1 = _unit_vec(0.0)
    cache.put("What is a normal fever?", v1, "Normal body temperature is around 98.6°F.", topic="fever", now=100.0)

    # Exact match -> HIT
    assert cache.get(v1, topic="fever", now=105.0) == "Normal body temperature is around 98.6°F."

    # Similar question (cos(5 deg) ≈ 0.996 >= 0.95) -> HIT
    v_sim = _unit_vec(5.0)
    assert cache.get(v_sim, topic="fever", now=110.0) == "Normal body temperature is around 98.6°F."

    # Dissimilar question (cos(45 deg) ≈ 0.707 < 0.95) -> MISS
    v_diff = _unit_vec(45.0)
    assert cache.get(v_diff, topic="fever", now=110.0) is None


def test_different_medical_contexts_and_topics_isolated():
    cache = SemanticCache(threshold=0.95, ttl_seconds=3600, max_size=10)
    v = _unit_vec(0.0)
    cache.put("What can I eat?", v, "Try khichdi and ORS.", topic="fever", now=100.0)

    # Different topic -> MISS
    assert cache.get(v, topic="diabetes", now=105.0) is None
    assert cache.get(v, topic="fever", now=105.0) == "Try khichdi and ORS."


def test_ttl_expiration_and_max_size_eviction():
    cache = SemanticCache(threshold=0.95, ttl_seconds=60.0, max_size=2)
    v1, v2, v3 = _unit_vec(0.0), _unit_vec(30.0), _unit_vec(60.0)
    cache.put("q1", v1, "a1", topic="general", now=100.0)
    cache.put("q2", v2, "a2", topic="general", now=101.0)
    assert len(cache) == 2

    # Adding 3rd evicts oldest (q1)
    cache.put("q3", v3, "a3", topic="general", now=102.0)
    assert len(cache) == 2
    assert cache.get(v1, topic="general", now=103.0) is None
    assert cache.get(v3, topic="general", now=103.0) == "a3"

    # Expired after TTL -> MISS
    assert cache.get(v3, topic="general", now=200.0) is None


def test_emergency_and_personalized_queries_bypass_cache():
    # Emergency stage
    assert is_cacheable_query("I have chest pain", stage="URGENT_EMERGENCY") is False
    # Personalized family/age/medication/diagnosis queries
    assert is_cacheable_query("My mother has fever") is False
    assert is_cacheable_query("I am 65 years old with fever") is False
    assert is_cacheable_query("What dosage of paracetamol?") is False
    assert is_cacheable_query("Can you diagnose my rash?") is False

    # State with age/allergies/multi-turn history
    st = get_or_create_state("sc_pers")
    update_state_from_turn(st, "I am 40 years old and have peanut allergy", [])
    assert is_cacheable_query("What can I eat?", stage="NUTRITION_PLAN", state=st) is False
    assert is_cacheable_query("What is a normal fever?", stage="COMPLETE_GUIDANCE", history_len=2) is False

    # General single-turn health-info query -> cacheable
    assert is_cacheable_query("What is a normal fever?", stage="COMPLETE_GUIDANCE", history_len=0) is True


def test_compute_text_embedding_hit_and_miss():
    from backend.chat.semantic_cache import compute_text_embedding

    cache = SemanticCache(threshold=0.95, ttl_seconds=3600, max_size=10)
    v1 = compute_text_embedding("What is a normal fever?")
    assert cache.get(v1, topic="fever", now=100.0) is None
    cache.put("What is a normal fever?", v1, "Normal body temp is 98.6°F.", topic="fever", now=100.0)
    assert cache.get(v1, topic="fever", now=105.0) == "Normal body temp is 98.6°F."


def test_pipeline_integration_hit_miss_and_bypass_logging(monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    import backend.chat.pipeline as pipeline_mod
    from backend.chat.semantic_cache import get_semantic_cache

    get_semantic_cache().clear()
    calls = {"llm": 0}

    def _mock_stream(q, docs, hist, state_prompt=None):
        calls["llm"] += 1
        yield {"type": "token", "text": "Adults generally need about 2 to 3 liters of water daily."}

    monkeypatch.setattr(pipeline_mod, "stream_answer", _mock_stream)
    monkeypatch.setattr(pipeline_mod, "retrieve_context", lambda *a, **kw: [], raising=False)

    # 1. First general-info request -> MISS (calls LLM)
    r1 = "".join(e["text"] for e in pipeline_mod.run_pipeline("How much water should an adult drink daily?", [], conversation_id="sc_int_1") if e.get("type") == "token")
    assert "liters" in r1
    assert calls["llm"] == 1
    out1 = capsys.readouterr().out
    assert "[SEMANTIC CACHE] MISS" in out1

    # 2. Repeated general-info request -> HIT (does NOT call LLM)
    r2 = "".join(e["text"] for e in pipeline_mod.run_pipeline("How much water should an adult drink daily?", [], conversation_id="sc_int_2") if e.get("type") == "token")
    assert r2 == r1
    assert calls["llm"] == 1
    out2 = capsys.readouterr().out
    assert "[SEMANTIC CACHE] HIT" in out2

    # 3. Intake request -> SKIP reason=intake_turn
    list(pipeline_mod.run_pipeline("I have fever", [], conversation_id="sc_int_3"))
    out3 = capsys.readouterr().out
    assert "[SEMANTIC CACHE] SKIP reason=intake_turn" in out3
