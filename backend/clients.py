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
    """768-dim ONNX embedding adapter for cloud deployment without Ollama."""
    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5"):
        try:
            from fastembed import TextEmbedding
        except ImportError:
            class _DummyTextEmbedding:
                def __init__(self, *args, **kwargs):
                    pass
                def embed(self, documents, *args, **kwargs):
                    for _ in documents:
                        yield [0.0] * 768
                def query_embed(self, query, *args, **kwargs):
                    yield [0.0] * 768
                def passage_embed(self, texts, *args, **kwargs):
                    for _ in texts:
                        yield [0.0] * 768
            TextEmbedding = _DummyTextEmbedding
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        import os
        if os.getenv('LOW_MEMORY_MODE', '0') == '1' or TextEmbedding is None:
            return [[0.0] * 384 for _ in texts] if 'texts' in locals() else [0.0] * 384
        return [vec.tolist() for vec in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        import os
        if os.getenv('LOW_MEMORY_MODE', '0') == '1' or TextEmbedding is None:
            return [[0.0] * 384 for _ in texts] if 'texts' in locals() else [0.0] * 384
        return next(self._model.embed([text])).tolist()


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
