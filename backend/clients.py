# clients.py - Client initialization for Groq and Ollama (FIXED: reads API key at runtime)

import os
from groq import Groq
from langchain_groq import ChatGroq
from langchain_ollama import OllamaEmbeddings

# ==========================================================
# CONFIGURATION
# ==========================================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Structured output method - use function calling for Groq
STRUCTURED_OUTPUT_METHOD = "function_calling"


# ==========================================================
# GROQ CHAT MODEL
# ==========================================================

def get_chat_model(temperature: float = 0.2, model_name: str | None = None):
    """Get Groq chat model with specified temperature.

    Reads API key at RUNTIME (not import time) to ensure .env is loaded.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is not set. Please check your .env file.")

    model = model_name or os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-20b")

    extra_params = {}
    if "gpt-oss" in model:
        extra_params["reasoning_effort"] = "low"

    return ChatGroq(
        model=model,
        temperature=temperature,
        max_tokens=1024,
        api_key=api_key,
        **extra_params,
    )


# ==========================================================
# EMBEDDINGS
# ==========================================================

class _FastEmbedAdapter:
    """Lightweight embedding adapter that falls back to zero-vectors when fastembed is omitted."""

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5"):
        self.model_name = model_name
        try:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(model_name=model_name)
        except Exception:
            self._model = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._model is None:
            return [[0.0] * 768 for _ in texts]
        prefixed = [f"passage: {t}" if not t.startswith("passage:") else t for t in texts]
        return [vec.tolist() for vec in self._model.embed(prefixed)]

    def embed_query(self, text: str) -> list[float]:
        if self._model is None:
            return [0.0] * 768
        prefixed = f"query: {text}" if not text.startswith("query:") else text
        return next(iter(self._model.embed([prefixed]))).tolist()


_cached_embedder = None


def get_embeddings():
    """Use local Ollama when reachable; automatically fall back to FastEmbed (768-dim) in cloud."""
    global _cached_embedder
    if _cached_embedder is not None:
        return _cached_embedder

    provider = os.getenv("EMBED_PROVIDER", "auto").lower()
    if provider != "fastembed":
        try:
            import httpx
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
            resp = httpx.get(f"{base_url}/api/tags", timeout=1.5)
            if resp.status_code == 200:
                _cached_embedder = OllamaEmbeddings(
                    model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
                    base_url=base_url,
                )
                return _cached_embedder
        except Exception:
            pass

    _cached_embedder = _FastEmbedAdapter(os.getenv("FASTEMBED_MODEL", "BAAI/bge-base-en-v1.5"))
    return _cached_embedder
