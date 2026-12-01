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
    # Read API key at RUNTIME (not import time) to ensure .env is loaded
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is not set. Please check your .env file.")
    
    model = model_name or os.getenv("GROQ_CHAT_MODEL", "llama-3.1-8b-instant")
    
    # Extra params for gpt-oss models
    extra_params = {}
    if "gpt-oss" in model:
        extra_params["reasoning_effort"] = "low"
    
    return ChatGroq(
        model=model,
        temperature=temperature,
        api_key=api_key,
        model_kwargs=extra_params,
    )


# ==========================================================
# EMBEDDINGS
# ==========================================================

def get_embeddings():
    """Get Ollama embeddings client."""
    return OllamaEmbeddings(
        model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )