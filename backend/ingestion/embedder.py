# embedder.py - Embedding service with caching

import hashlib
import logging
from functools import lru_cache
from typing import Any, Optional

from backend import config
from backend.clients import get_embeddings

logger = logging.getLogger(__name__)

# ==========================================================
# CONFIGURATION
# ==========================================================

DOCUMENT_PREFIX = "search_document: " if config.USE_LOCAL else ""
QUERY_PREFIX = "search_query: " if config.USE_LOCAL else ""


# ==========================================================
# CACHING
# ==========================================================

_embedding_cache: dict[str, list[float]] = {}
_max_cache_size = 10000


def _get_cache_key(text: str) -> str:
    """Generate cache key for text."""
    return hashlib.sha256(text.lower().strip().encode()).hexdigest()[:16]


@lru_cache(maxsize=500)
def _cached_embed_query(query: str) -> list[float]:
    """Cached embedding with LRU eviction."""
    return get_embeddings().embed_query(query)


def get_embedding(query: str, use_cache: bool = True) -> list[float]:
    """Get embedding with optional caching."""
    if use_cache:
        return _cached_embed_query(query)
    return get_embeddings().embed_query(query)


def clear_embedding_cache() -> None:
    """Clear the embedding cache."""
    global _embedding_cache
    _embedding_cache.clear()
    _cached_embed_query.cache_clear()
    logger.info("Embedding cache cleared")


def get_cache_stats() -> dict:
    """Get cache statistics."""
    return {
        "size": len(_embedding_cache),
        "hits": _cache_stats["hits"],
        "misses": _cache_stats["misses"],
        "hit_rate": round(_cache_stats["hits"] / (_cache_stats["hits"] + _cache_stats["misses"]), 4) 
        if (_cache_stats["hits"] + _cache_stats["misses"]) > 0 else 0,
    }


# ==========================================================
# MAIN EMBEDDING FUNCTIONS
# ==========================================================

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed multiple texts (documents)."""
    prefixed_texts = [DOCUMENT_PREFIX + text for text in texts]
    return get_embeddings().embed_documents(prefixed_texts)


def embed_query(text: str) -> list[float]:
    """Embed a single query text."""
    prefixed_text = QUERY_PREFIX + text
    return get_embeddings().embed_query(prefixed_text)


# Cache stats
_cache_stats = {"hits": 0, "misses": 0}