def _low_memory_load_docs() -> list[dict]:
    import json
    from pathlib import Path
    p = Path("data/local_store.json")
    if not p.exists():
        return []
    raw = json.loads(p.read_text(encoding="utf-8"))
    return raw if isinstance(raw, list) else raw.get("documents", raw.get("chunks", []))


def _low_memory_query(query_text: str = "", top_k: int = 5, where: dict | None = None):
    import inspect, json, re
    from pathlib import Path

    if not query_text:
        for frame_info in inspect.stack()[1:8]:
            loc = frame_info.frame.f_locals
            for key in ("query_text", "query", "question", "user_message", "text"):
                val = loc.get(key)
                if isinstance(val, str) and val.strip():
                    query_text = val.strip()
                    break
            if query_text:
                break

    p = Path("data/local_store.json")
    if not p.exists():
        return []
    raw = json.loads(p.read_text(encoding="utf-8"))
    docs = raw if isinstance(raw, list) else raw.get("documents", raw.get("chunks", []))
    terms = set(re.findall(r"[a-z0-9]+", (query_text or "").lower()))
    scored = []
    for item in docs:
        text = item.get("text") or item.get("page_content") or item.get("content") or ""
        meta = item.get("metadata") or {k: v for k, v in item.items() if k not in ("text", "page_content", "content", "embedding")}
        if where:
            skip = False
            for wk, wv in where.items():
                if isinstance(wv, dict) and "$in" in wv:
                    if meta.get(wk) not in wv["$in"]:
                        skip = True
                elif meta.get(wk) != wv:
                    skip = True
            if skip:
                continue
        doc_terms = re.findall(r"[a-z0-9]+", text.lower())
        if not doc_terms:
            continue
        overlap = sum(1 for t in doc_terms if t in terms) if terms else 1
        if overlap > 0:
            scored.append((overlap / (len(doc_terms) ** 0.5), text, meta))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            "text": t,
            "content": t,
            "document": t,
            "page_content": t,
            "metadata": m,
            "score": s,
            "distance": max(0.0, 1.0 - s),
        }
        for s, t, m in scored[:top_k]
    ]


# chroma_store.py - Fixed ChromaDB store with proper where clause handling

import os
import uuid
import logging
from typing import Any, Optional

import chromadb
from chromadb.config import Settings

from backend import config
from backend.models import MetadataFilters

logger = logging.getLogger(__name__)


class ChromaStore:
    def __init__(self):
        self.client = None
        self.collection = None
        self._initialize()
    
    def _initialize(self):
        persist_path = getattr(config, "CHROMA_STORE_PATH", "data/chroma_db")
        collection_name = getattr(config, "CHROMA_COLLECTION_NAME", "health_reports")
        
        os.makedirs(persist_path, exist_ok=True)
        
        self.client = chromadb.PersistentClient(
            path=persist_path,
            settings=Settings(anonymized_telemetry=False)
        )
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info(f"ChromaDB initialized at {persist_path}, collection: {collection_name}")
    
    def upsert_chunks(self, chunks: list[dict]) -> None:
        if not chunks:
            return
        
        ids = [c["id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        embeddings = [c["embedding"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )
        logger.info(f"Upserted {len(chunks)} chunks to ChromaDB")
    
    def vector_search(
        self,
        query_embedding: list[float],
        k: int = 5,
        where: Optional[dict] = None
    ) -> list[dict]:
        import os
        if os.getenv('LOW_MEMORY_MODE', '0') == '1':
            return _low_memory_query(top_k=k, where=where)
        try:
            chroma_where = self._build_chroma_where(where)
            
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                where=chroma_where,
                include=["documents", "metadatas", "distances"]
            )
            
            items = []
            if results["ids"] and results["ids"][0]:
                for i in range(len(results["ids"][0])):
                    items.append({
                        "id": results["ids"][0][i],
                        "text": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        "score": 1.0 - results["distances"][0][i],
                    })
            return items
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            return []
    
    def filter_search(self, filters: MetadataFilters | dict) -> list[dict]:
        import os
        if os.getenv('LOW_MEMORY_MODE', '0') == '1':
            fdict = filters if isinstance(filters, dict) else (filters.model_dump(exclude_none=True) if hasattr(filters, 'model_dump') else dict(filters))
            out = []
            for d in _low_memory_load_docs():
                meta = d.get('metadata') or d
                if all(meta.get(k) == v for k, v in fdict.items() if v is not None):
                    txt = d.get('text') or d.get('page_content') or d.get('content') or ''
                    out.append({'text': txt, 'content': txt, 'document': txt, 'metadata': meta})
            return out
        """Search with metadata filters. Accepts both MetadataFilters object and dict."""
        # Convert to dict
        if hasattr(filters, 'model_dump'):
            where_dict = dict(filters.model_dump(exclude_none=True))
        elif isinstance(filters, dict):
            where_dict = dict(filters)
        else:
            where_dict = {}
            for field in ["department", "docType", "year", "fileName", "keyword"]:
                value = getattr(filters, field, None)
                if value is not None:
                    where_dict[field] = value
        
        keyword = where_dict.pop("keyword", None)
        
        try:
            chroma_where = self._build_chroma_where(where_dict)
            logger.debug(f"Chroma where: {chroma_where}")
            
            results = self.collection.get(
                where=chroma_where if chroma_where else None,
                include=["documents", "metadatas"]
            )
            
            items = []
            ids = results.get("ids") if isinstance(results, dict) else None
            if isinstance(ids, (list, tuple)):
                for i in range(len(ids)):
                    item = {
                        "id": ids[i],
                        "text": results["documents"][i],
                        "metadata": results["metadatas"][i],
                        "score": 1.0,
                    }
                    if keyword and keyword.lower() not in item["text"].lower():
                        continue
                    items.append(item)
            elif ids is not None:
                logger.warning(f"Unexpected ChromaDB ids type in filter_search: {type(ids).__name__}")
            
            return items
        except Exception as e:
            logger.error(f"Filter search failed: {e}")
            return []
    
    def _build_chroma_where(self, where_dict: Optional[dict]) -> Optional[dict]:
        """Convert flat dict to ChromaDB where clause with proper $eq format."""
        if not where_dict:
            return None
        
        # Remove keyword (handled separately) and None values
        where_dict = {k: v for k, v in where_dict.items() if k != "keyword" and v is not None}
        
        if not where_dict:
            return None
        
        if len(where_dict) == 1:
            k, v = next(iter(where_dict.items()))
            return {k: {"$eq": v}}
        
        # Multiple conditions need $and with $eq operators
        return {"$and": [{k: {"$eq": v}} for k, v in where_dict.items()]}
    
    def distinct_values(self, field: str) -> list:
        import os
        if os.getenv('LOW_MEMORY_MODE', '0') == '1':
            vals = {(d.get('metadata') or d).get(field) for d in _low_memory_load_docs()}
            return sorted(v for v in vals if v is not None)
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


# Global instance
_store_instance: Optional[ChromaStore] = None


def get_store() -> ChromaStore:
    global _store_instance
    if _store_instance is None:
        _store_instance = ChromaStore()
    return _store_instance


# Convenience functions for backward compatibility
def upsert_chunks(chunks: list[dict]) -> None:
    get_store().upsert_chunks(chunks)

def vector_search(query_embedding: list[float], k: int = 5, where: Optional[dict] = None) -> list[dict]:
    return get_store().vector_search(query_embedding, k, where)

def filter_search(filters: MetadataFilters | dict) -> list[dict]:
    return get_store().filter_search(filters)

def distinct_values(field: str) -> list:
    return get_store().distinct_values(field)

def document_hash_exists(content_hash: str) -> Optional[str]:
    return get_store().document_hash_exists(content_hash)

def delete_document(document_id: str) -> bool:
    return get_store().delete_document(document_id)

def is_healthy() -> bool:
    return get_store().is_healthy()