# semantic_search.py - Enhanced semantic search with hybrid retrieval, caching, and analytics

import hashlib
import logging
import time
from functools import lru_cache
from typing import Any, Optional
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from enum import Enum

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun

from backend import config, store
from backend.chat.disease_registry import get_active_doc_types, get_category
from backend.chat.documents import to_document
from backend.ingestion.embedder import embed_query
from backend.models import MetadataFilters

logger = logging.getLogger(__name__)


# ==========================================================
# SEARCH CONFIGURATION
# ==========================================================

class SearchMode(str, Enum):
    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"
    STRICT = "strict"        # Only exact category match
    RELAXED = "relaxed"      # Category + general reports
    AUTO = "auto"            # Automatically choose based on query


DEFAULT_TOP_K = getattr(config, "TOP_K", 5)
DEFAULT_MIN_SIMILARITY = getattr(config, "MIN_SIMILARITY", 0.3)
HYBRID_ALPHA = 0.7  # Weight for semantic vs keyword (0.7 semantic, 0.3 keyword)


# ==========================================================
# EMBEDDING CACHE
# ==========================================================

_embedding_cache: dict[str, list[float]] = {}
_max_cache_size = 10000


def _get_cache_key(text: str) -> str:
    """Generate cache key for text."""
    return hashlib.sha256(text.lower().strip().encode()).hexdigest()[:16]


@lru_cache(maxsize=500)
def _cached_embed_query(query: str) -> list[float]:
    """Cached embedding with LRU eviction."""
    return embed_query(query)


def get_embedding(query: str, use_cache: bool = True) -> list[float]:
    """Get embedding with optional caching."""
    if use_cache:
        return _cached_embed_query(query)
    return embed_query(query)


def clear_embedding_cache() -> None:
    """Clear the embedding cache."""
    global _embedding_cache
    _embedding_cache.clear()
    _cached_embed_query.cache_clear()
    logger.info("Embedding cache cleared")


def get_cache_stats() -> dict:
    """Get cache statistics."""
    total = _cache_stats["hits"] + _cache_stats["misses"]
    hit_rate = _cache_stats["hits"] / total if total > 0 else 0
    return {
        "size": len(_embedding_cache),
        "hits": _cache_stats["hits"],
        "misses": _cache_stats["misses"],
        "hit_rate": round(hit_rate, 4),
    }


# ==========================================================
# KEYWORD SEARCH HELPER
# ==========================================================

def _keyword_search(query: str, doc_type: Optional[str], k: int) -> list[dict]:
    """
    Perform keyword-based search using ChromaDB's where clause with $contains.
    Note: This is a simplified keyword search. For production, consider using
    a proper BM25 index or Tantivy.
    """
    # Extract meaningful keywords (remove stop words, short words)
    stop_words = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "what", "when", "where", "how", "why",
        "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
        "do", "does", "did", "will", "would", "could", "should", "may", "might",
        "can", "i", "you", "he", "she", "it", "we", "they", "my", "your", "his",
        "her", "its", "our", "their", "me", "him", "us", "them", "this", "that",
        "these", "those", "am", "is", "are", "was", "were"
    }
    
    words = query.lower().split()
    keywords = [w for w in words if w not in stop_words and len(w) > 2]
    
    if not keywords:
        return []
    
    # Build where clause for keyword matching
    # ChromaDB supports $contains for text fields
    allowed_types = list(set(get_active_doc_types()) | {"report"})
    if doc_type and doc_type in get_active_doc_types():
        where = {"$or": [{"docType": {"$eq": doc_type}}, {"docType": {"$eq": "report"}}]}
    else:
        where = {"$or": [{"docType": {"$eq": t}} for t in allowed_types]} if allowed_types else None
    
    # For each keyword, we'd need to search - simplified here
    # In practice, you'd use a proper keyword index
    return []


# ==========================================================
# RERANKING
# ==========================================================

def _rerank_results(
    query: str,
    results: list[dict],
    top_k: int,
    use_reranker: bool = False,
) -> list[dict]:
    """
    Rerank results for better relevance.
    Can be extended with cross-encoder reranker for production.
    """
    if not results:
        return []
    
    # Simple reranking: boost results that contain query terms
    query_terms = set(query.lower().split())
    
    for item in results:
        content = item.get("text", "").lower()
        # Count query term matches
        matches = sum(1 for term in query_terms if term in content and len(term) > 3)
        # Boost score slightly for term matches
        item["rerank_score"] = item["score"] + (matches * 0.02)
    
    # Sort by rerank score
    results.sort(key=lambda x: x.get("rerank_score", x["score"]), reverse=True)
    
    return results[:top_k]


# ==========================================================
# ENHANCED RETRIEVER
# ==========================================================

def _local_store_search(query: str, doc_type: Optional[str] = None, k: int = 6) -> list[dict]:
    import json, re
    from pathlib import Path
    from types import SimpleNamespace

    norm_type = (doc_type or "").strip().lower()
    if norm_type in ("all", "general", "none", ""):
        norm_type = ""

    docs: list[dict] = []

    # 1. Prefer ChromaDB metadata-filtered retrieval (covers all 7+ ingested categories with zero embedding memory)
    try:
        if norm_type:
            chroma_items = store.filter_search({"docType": norm_type}) or []
            report_items = store.filter_search({"docType": "report"}) or []
            docs.extend(chroma_items)
            docs.extend(report_items)
        else:
            docs.extend(store.filter_search({}) or [])
    except Exception as exc:
        logger.warning(f"Chroma filter_search failed, falling back to local_store.json: {exc}")

    # 2. Also include local_store.json chunks (deduped by chunkId/text) when needed
    p = Path("data/local_store.json")
    if p.exists():
        raw = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        local_docs = raw if isinstance(raw, list) else raw.get("documents", raw.get("chunks", []))
        seen_texts = {str(d.get("text") or d.get("page_content") or "")[:180] for d in docs}
        for item in local_docs:
            txt = item.get("text") or item.get("page_content") or item.get("content") or ""
            if not txt.strip():
                continue
            meta = dict(item.get("metadata") or {kk: vv for kk, vv in item.items() if kk not in ("text", "page_content", "content", "embedding")})
            item_type = str(meta.get("docType") or meta.get("doc_type") or meta.get("category") or "").lower()
            if norm_type and item_type and item_type not in (norm_type, "report"):
                continue
            if txt[:180] not in seen_texts:
                docs.append({"text": txt, "metadata": meta})
                seen_texts.add(txt[:180])

    if not docs:
        return []

    q_lower = (query or "").lower()
    food_triggers = {
        "food", "foods", "eat", "diet", "meal", "meals", "breakfast", "lunch", "dinner",
        "snack", "cook", "prepare", "fruit", "fruits", "fluid", "fluids", "drink",
        "hydration", "indian", "nutrition", "avoid",
    }
    care_triggers = {"care", "home", "relief", "do", "warning", "doctor", "symptom", "symptoms", "pain"}
    q_terms = set(re.findall(r"[a-z0-9]+", q_lower))
    if q_terms & food_triggers:
        q_terms.update({
            "diet", "food", "foods", "fluids", "hydration", "khichdi", "dal", "idli",
            "oats", "pesarattu", "water", "ors", "avoid", "nutrition", "meal", "eat",
            "breakfast", "lunch", "dinner", "fruit", "fruits", "guava", "apple", "papaya",
        })
    if q_terms & care_triggers:
        q_terms.update({"home", "care", "rest", "hydration", "warning", "emergency", "doctor", "manage"})

    scored = []
    for item in docs:
        text = item.get("text") or item.get("page_content") or item.get("content") or ""
        if not text.strip():
            continue
        meta = dict(item.get("metadata") or {kk: vv for kk, vv in item.items() if kk not in ("text", "page_content", "content", "embedding")})
        item_type = str(meta.get("docType") or meta.get("doc_type") or meta.get("category") or "").lower()

        # Strictly isolate to requested doc_type (plus uploaded general 'report' docs)
        if norm_type and item_type and item_type not in (norm_type, "report"):
            continue

        t_lower = text.lower()
        doc_tokens = re.findall(r"[a-z0-9]+", t_lower)
        if not doc_tokens:
            continue
        hits = sum(1 for tok in doc_tokens if tok in q_terms) if q_terms else 1
        if (q_terms & food_triggers) and any(w in t_lower for w in ("diet", "food", "breakfast", "lunch", "dinner", "fruit", "fluid", "hydration", "khichdi", "idli", "avoid", "eat")):
            hits += 8
        if (q_terms & care_triggers) and any(w in t_lower for w in ("home care", "self-care", "self care", "rest", "warning", "emergency", "doctor", "hydration")):
            hits += 4
        if hits > 0:
            score = hits / (len(doc_tokens) ** 0.45)
            scored.append((score, text, meta))

    if not scored and docs:
        for item in docs[:k]:
            text = item.get("text") or item.get("page_content") or item.get("content") or ""
            meta = dict(item.get("metadata") or {})
            if text.strip():
                scored.append((0.1, text, meta))

    scored.sort(key=lambda x: x[0], reverse=True)
    results = []
    for idx, (score, text, meta) in enumerate(scored[:k]):
        cid = meta.get("id") or f"{meta.get('docType', 'health')}-chunk-{idx}"
        results.append(SimpleNamespace(
            id=cid,
            chunk_id=cid,
            documentId=meta.get("documentId") or meta.get("fileName") or "health-report",
            text=text,
            content=text,
            document=text,
            page_content=text,
            metadata=meta,
            score=round(float(score), 4),
            distance=max(0.0, round(1.0 - min(score, 0.99), 4)),
        ))
    return results


class VectorStoreRetriever(BaseRetriever):
    """Enhanced vector store retriever with hybrid search, caching, and analytics."""
    
    k: int = DEFAULT_TOP_K
    min_score: float = DEFAULT_MIN_SIMILARITY
    search_mode: str = SearchMode.AUTO
    use_reranker: bool = False
    enable_cache: bool = True
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        object.__setattr__(self, "_search_stats", {
            "total_queries": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "avg_latency_ms": 0,
            "empty_results": 0,
        })
    
    def _get_allowed_doc_types(self, doc_type: Optional[str] = None) -> list[str]:
        """Get allowed document types for search."""
        active_types = set(get_active_doc_types())
        allowed = active_types | {"report"}
        
        if doc_type and doc_type in get_active_doc_types():
            return [doc_type, "report"]
        
        return list(allowed)
    
    def _build_where_clause(
        self,
        filters: MetadataFilters,
    ) -> dict:
        """Build ChromaDB where clause."""
        if hasattr(filters, 'model_dump'):
            where_dict = filters.model_dump(exclude_none=True)
        elif isinstance(filters, dict):
            where_dict = filters
        else:
            where_dict = {}
            for field in ["department", "docType", "year", "fileName", "keyword"]:
                value = getattr(filters, field, None)
                if value is not None:
                    where_dict[field] = value
        
        # Remove keyword (handled separately)
        where_dict = {k: v for k, v in where_dict.items() if k != "keyword" and v is not None}
        
        if not where_dict:
            return None
        
        if len(where_dict) == 1:
            k, v = next(iter(where_dict.items()))
            return {k: {"$eq": v}}
        
        # Multiple conditions need $and with $eq operators
        return {"$and": [{k: {"$eq": v}} for k, v in where_dict.items()]}
    
    def search_by_category(
        self,
        query: str,
        doc_type: Optional[str] = None,
        mode: str = SearchMode.AUTO,
        k: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> list[Document]:
        """Retrieve chunks isolated to the active disease category (plus uploaded general reports)."""
        import os
        if os.getenv('LOW_MEMORY_MODE', '0').lower() in ('1', 'true', 'yes') or True:
            return _local_store_search(query=query, doc_type=locals().get('doc_type'), k=locals().get('k', 6))
        vector = get_embedding(query)
        allowed_types = list(set(get_active_doc_types()) | {"report"})

        top_k = k or self.k
        threshold = self.min_score if min_score is None else min_score

        items = []
        if doc_type and doc_type in get_active_doc_types():
            items = store.vector_search(vector, top_k, where={"docType": doc_type}) or []
            report_items = store.vector_search(vector, max(2, top_k // 2), where={"docType": "report"}) or []
            seen_ids = {it.get("id") for it in items if it.get("id")}
            for rit in report_items:
                if rit.get("id") not in seen_ids:
                    items.append(rit)
        else:
            raw_items = store.vector_search(vector, top_k * 2, where=None) or []
            items = [
                it for it in raw_items
                if not allowed_types or (it.get("metadata") or {}).get("docType") in allowed_types
            ][:top_k]

        if not items:
            items = store.vector_search(vector, top_k, where=None) or []
        return [
            to_document(item, source="semantic", score=item["score"])
            for item in items
            if item["score"] >= self.min_score
        ]

    def search_hybrid(
        self,
        query: str,
        doc_type: Optional[str] = None,
        k: Optional[int] = None,
        alpha: float = HYBRID_ALPHA,
    ) -> list[Document]:
        """
        Hybrid search combining semantic and keyword search.
        
        Args:
            query: Search query
            doc_type: Document type filter
            k: Number of results
            alpha: Weight for semantic (alpha) vs keyword (1-alpha)
        """
        # For now, fall back to semantic with expanded query
        # In production, implement proper hybrid with BM25 + vector
        import os
        if os.getenv('LOW_MEMORY_MODE', '0').lower() in ('1', 'true', 'yes') or True:
            return _local_store_search(query=query, doc_type=locals().get('doc_type'), k=locals().get('k', 6))
        expanded_query = self._expand_query_for_hybrid(query, doc_type)
        return self.search_by_category(expanded_query, doc_type, k=k)
    
    def _expand_query_for_hybrid(self, query: str, doc_type: Optional[str]) -> str:
        """Expand query with condition context for better semantic matching."""
        if not doc_type:
            return query
        
        cat = get_category(doc_type)
        if cat:
            # Add symptom label and aliases for better matching
            context_terms = [cat.symptom_label] + list(cat.aliases)[:3]
            return f"{query} {' '.join(context_terms)}"
        return query
    
    def search_with_fallback(
        self,
        query: str,
        doc_type: Optional[str] = None,
        k: Optional[int] = None,
    ) -> list[Document]:
        """
        Search with progressive fallback strategies.
        
        1. Strict category match
        2. Category + general reports
        3. All active categories
        4. Relaxed similarity threshold
        """
        import os
        if os.getenv('LOW_MEMORY_MODE', '0').lower() in ('1', 'true', 'yes') or True:
            return _local_store_search(query=query, doc_type=locals().get('doc_type'), k=locals().get('k', 6))
        k = k or self.k
        
        # Strategy 1: Strict category match
        if doc_type:
            results = self.search_by_category(
                query, doc_type=doc_type, k=k, mode=SearchMode.STRICT
            )
            if results:
                return results
        
        # Strategy 2: Category + reports (default)
        results = self.search_by_category(query, doc_type=doc_type, k=k)
        if results:
            return results
        
        # Strategy 3: All active categories (relaxed)
        results = self.search_by_category(query, doc_type=None, k=k, mode=SearchMode.RELAXED)
        if results:
            return results
        
        # Strategy 4: Lower similarity threshold
        results = self.search_by_category(
            query, doc_type=None, k=k, min_score=self.min_score * 0.7
        )
        
        return results
    
    def _build_chroma_where(self, where_dict: Optional[dict]) -> Optional[dict]:
        """Convert flat dict to ChromaDB where clause with proper $eq format."""
        if not where_dict:
            return None
        
        # Remove keyword (handled separately)
        where_dict = {k: v for k, v in where_dict.items() if k != "keyword" and v is not None}
        
        if not where_dict:
            return None
        
        if len(where_dict) == 1:
            k, v = next(iter(where_dict.items()))
            return {k: {"$eq": v}}
        
        # Multiple conditions need $and with $eq operators
        return {"$and": [{k: {"$eq": v}} for k, v in where_dict.items()]}
    
    def distinct_values(self, field: str) -> list:
        """Get distinct values for a metadata field."""
        try:
            results = self.collection.get(include=["metadatas"])
            values = set()
            for meta in results.get("metadatas", []):
                if field in meta:
                    values.add(meta[field])
            return sorted(list(values))
        except Exception as e:
            logger.error(f"Distinct values failed for {field}: {e}")
            return []
    
    def document_hash_exists(self, content_hash: str) -> Optional[str]:
        """Check if document with hash exists."""
        try:
            results = self.collection.get(
                where={"contentHash": {"$eq": content_hash}},
                include=["metadatas"],
                limit=1
            )
            if results["ids"]:
                return results["metadatas"][0].get("fileName")
            return None
        except Exception:
            return None
    
    def delete_document(self, document_id: str) -> bool:
        """Delete a document by its document_id (removes all chunks)."""
        try:
            results = self.collection.get(
                where={"documentId": {"$eq": document_id}},
                include=["metadatas"]
            )
            if results["ids"]:
                self.collection.delete(ids=results["ids"])
                logger.info(f"Deleted document {document_id} with {len(results['ids'])} chunks")
                return True
            return False
        except Exception as e:
            logger.error(f"Delete document failed: {e}")
            return False
    
    def is_healthy(self) -> bool:
        try:
            self.collection.count()
            return True
        except Exception:
            return False
    
    def get_stats(self) -> dict:
        """Get search statistics."""
        return self._search_stats.copy()
    
    def reset_stats(self) -> None:
        """Reset search statistics."""
        self._search_stats = {
            "total_queries": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "avg_latency_ms": 0,
            "empty_results": 0,
        }
    
    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        """LangChain interface - uses fallback search."""
        return self.search_with_fallback(query, doc_type=None, k=self.k)


# ==========================================================
# SPECIALIZED SEARCH FUNCTIONS
# ==========================================================

def search_by_symptoms(
    symptoms: list[str],
    doc_type: Optional[str] = None,
    k: int = DEFAULT_TOP_K,
) -> list[Document]:
    """Search for documents matching multiple symptoms."""
    query = " ".join(symptoms)
    retriever_instance = VectorStoreRetriever()
    return retriever_instance.search_by_category(query, doc_type, k=k)


def search_lab_values(
    lab_name: str,
    value: str,
    doc_type: Optional[str] = None,
    k: int = DEFAULT_TOP_K,
) -> list[Document]:
    """Search for documents mentioning specific lab values."""
    query = f"{lab_name} {value} interpretation range"
    retriever_instance = VectorStoreRetriever()
    return retriever_instance.search_by_category(query, doc_type, k=k)


def search_medication_info(
    medication: str,
    condition: Optional[str] = None,
    k: int = DEFAULT_TOP_K,
) -> list[Document]:
    """Search for medication-related information."""
    query = f"{medication} dosage side effects interaction"
    if condition:
        query += f" {condition}"
    retriever_instance = VectorStoreRetriever()
    return retriever_instance.search_by_category(query, condition, k=k)


def search_warning_signs(
    condition: str,
    k: int = DEFAULT_TOP_K,
) -> list[Document]:
    """Search for warning signs and emergency symptoms for a condition."""
    query = f"{condition} warning signs emergency symptoms when to see doctor"
    retriever_instance = VectorStoreRetriever()
    return retriever_instance.search_by_category(query, condition, k=k)


# ==========================================================
# GLOBAL INSTANCE & CONVENIENCE
# ==========================================================

# Default retriever instance
retriever = VectorStoreRetriever()


def search_by_category(
    query: str,
    doc_type: Optional[str] = None,
    mode: str = SearchMode.AUTO,
    k: Optional[int] = None,
    min_score: Optional[float] = None,
) -> list[Document]:
    """Module-level wrapper for retriever.search_by_category."""
    return retriever.search_by_category(query=query, doc_type=doc_type, mode=mode, k=k, min_score=min_score)


def get_retriever(**kwargs) -> VectorStoreRetriever:
    """Get a configured retriever instance."""
    return VectorStoreRetriever(**kwargs)


def configure_retriever(
    k: Optional[int] = None,
    min_score: Optional[float] = None,
    search_mode: Optional[str] = None,
    use_reranker: Optional[bool] = None,
    enable_cache: Optional[bool] = None,
) -> None:
    """Configure the global retriever instance."""
    global retriever
    if k is not None:
        retriever.k = k
    if min_score is not None:
        retriever.min_score = min_score
    if search_mode is not None:
        retriever.search_mode = search_mode
    if use_reranker is not None:
        retriever.use_reranker = use_reranker
    if enable_cache is not None:
        retriever.enable_cache = enable_cache
    logger.info(f"Retriever configured: k={retriever.k}, min_score={retriever.min_score}, "
                f"mode={retriever.search_mode}, reranker={retriever.use_reranker}")


# ==========================================================
# EXPORTS
# ==========================================================

__all__ = [
    # Classes
    "VectorStoreRetriever",
    # Search modes
    "SearchMode",
    # Main instance
    "retriever",
    "search_by_category",
    # Configuration
    "configure_retriever",
    "get_retriever",
    # Specialized searches
    "search_by_symptoms",
    "search_lab_values",
    "search_medication_info",
    "search_warning_signs",
    # Cache management
    "clear_embedding_cache",
    "get_cache_stats",
    # Constants
    "DEFAULT_TOP_K",
    "DEFAULT_MIN_SIMILARITY",
    "HYBRID_ALPHA",
]
