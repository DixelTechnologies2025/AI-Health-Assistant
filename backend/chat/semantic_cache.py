"""Lightweight in-memory Semantic Cache using NumPy cosine similarity (no external services)."""
from __future__ import annotations

import logging
import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLD = float(os.getenv("CAREPULSE_SEMANTIC_CACHE_THRESHOLD", "0.95"))
DEFAULT_TTL_SECONDS = float(os.getenv("CAREPULSE_SEMANTIC_CACHE_TTL", "3600"))
DEFAULT_MAX_SIZE = int(os.getenv("CAREPULSE_SEMANTIC_CACHE_MAX_SIZE", "256"))

_PERSONAL_OR_MED_RE = re.compile(
    r"\b(my\s+(?:mother|father|mom|dad|son|daughter|child|baby|wife|husband|age)|"
    r"i\s+am\s+\d+|years?\s+old|months?\s+old|dosage|mg|ml|tablet|medicine|diagnos\w*|prescrib\w*)\b",
    re.I,
)


@dataclass
class CacheEntry:
    embedding: np.ndarray
    answer: str
    topic: str
    created_at: float


def compute_text_embedding(text: str, dim: int = 256) -> np.ndarray:
    """Deterministic, zero-dependency hashed unigram+bigram embedding for semantic similarity."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    for tok in tokens:
        idx = hash(tok) % dim
        vec[idx] += 1.0
    for i in range(len(tokens) - 1):
        idx = hash(f"{tokens[i]}_{tokens[i+1]}") % dim
        vec[idx] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


class SemanticCache:
    """Bounded, TTL-expiring, cosine-similarity cache for general health-info replies."""

    def __init__(
        self,
        threshold: float = DEFAULT_THRESHOLD,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        max_size: int = DEFAULT_MAX_SIZE,
    ) -> None:
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.max_size = max_size
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, v in self._entries.items() if (now - v.created_at) > self.ttl_seconds]
        for k in expired:
            self._entries.pop(k, None)

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def get(
        self,
        query_embedding: np.ndarray,
        topic: str = "",
        now: float | None = None,
    ) -> str | None:
        ts = now if now is not None else time.time()
        self._evict_expired(ts)
        best_key = None
        best_sim = -1.0
        for key, entry in self._entries.items():
            if entry.topic != (topic or ""):
                continue
            sim = self.cosine_similarity(query_embedding, entry.embedding)
            if sim >= self.threshold and sim > best_sim:
                best_sim = sim
                best_key = key
        if best_key is not None:
            self._entries.move_to_end(best_key)
            print(f"[SEMANTIC CACHE] HIT sim={best_sim:.3f}", flush=True)
            logger.info("[SEMANTIC CACHE] HIT sim=%.3f", best_sim)
            return self._entries[best_key].answer
        print("[SEMANTIC CACHE] MISS", flush=True)
        logger.info("[SEMANTIC CACHE] MISS")
        return None

    def put(
        self,
        key_text: str,
        query_embedding: np.ndarray,
        answer: str,
        topic: str = "",
        now: float | None = None,
    ) -> None:
        if not answer or not answer.strip():
            return
        ts = now if now is not None else time.time()
        self._evict_expired(ts)
        cache_key = f"{topic or 'general'}::{key_text.strip().lower()}"
        if cache_key in self._entries:
            self._entries.move_to_end(cache_key)
        self._entries[cache_key] = CacheEntry(
            embedding=np.asarray(query_embedding, dtype=np.float32),
            answer=answer,
            topic=topic or "",
            created_at=ts,
        )
        while len(self._entries) > self.max_size:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


def cacheable_reason(
    question: str,
    stage: str = "",
    state: Any = None,
    history_len: int = 0,
) -> str:
    """Return 'ok' if cacheable, or a privacy-safe bypass reason."""
    if not question or not question.strip():
        return "not_cacheable"
    if history_len > 0:
        return "multi_turn"
    if stage.startswith("URGENT"):
        return "urgent"
    if _PERSONAL_OR_MED_RE.search(question):
        return "personalized"
    if state is not None:
        if getattr(state, "subject_relation", "self") != "self":
            return "personalized"
        if getattr(state, "patient_age", None) or getattr(state, "age", None):
            return "personalized"
        if getattr(state, "conditions", None) or getattr(state, "allergies", None) or getattr(state, "medicines", None):
            return "personalized"
        if getattr(state, "temperature", None) or getattr(state, "glucose", None):
            return "personalized"
        if len(getattr(state, "complaints", {}) or {}) > 1:
            return "personalized"
    return "ok"


def is_cacheable_query(
    question: str,
    stage: str = "",
    state: Any = None,
    history_len: int = 0,
) -> bool:
    """Return True only for safe, general, non-personalized health-info questions."""
    return cacheable_reason(question, stage=stage, state=state, history_len=history_len) == "ok"


_GLOBAL_CACHE = SemanticCache()


def get_semantic_cache() -> SemanticCache:
    return _GLOBAL_CACHE
