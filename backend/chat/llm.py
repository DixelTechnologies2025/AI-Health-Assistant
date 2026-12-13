# llm.py - LLM configuration, model management, and utilities

import os
import logging
import time
from functools import lru_cache
from typing import Any, Optional, Type, TypeVar, Union
from enum import Enum

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, ValidationError
from openai import BadRequestError

from backend.clients import (
    STRUCTURED_OUTPUT_METHOD,
    get_chat_model as _get_chat_model,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


# ==========================================================
# MODEL CONFIGURATION
# ==========================================================

class ModelProvider(str, Enum):
    GROQ = "groq"
    OLLAMA = "ollama"
    OPENAI_COMPATIBLE = "openai_compatible"


class ModelType(str, Enum):
    CHAT = "chat"
    VISION = "vision"
    EMBEDDING = "embedding"
    STRUCTURED = "structured"


class ModelConfig(BaseModel):
    """Configuration for a specific model."""
    name: str
    provider: ModelProvider = ModelProvider.GROQ
    model_type: ModelType = ModelType.CHAT
    temperature: float = 0.2
    max_tokens: int = 2000
    timeout: int = 20
    extra_params: dict = {}
    fallback_models: list[str] = []


# Default model configurations
DEFAULT_MODELS = {
    "chat": ModelConfig(
        name=os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-20b"),
        provider=ModelProvider.GROQ,
        model_type=ModelType.CHAT,
        temperature=0.2,
        max_tokens=350,
        extra_params={"reasoning_effort": "low"} if "gpt-oss" in os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-20b") else {},
        fallback_models=[
            "llama-3.3-70b-versatile",
            "llama-3.3-70b-versatile",
            "llama-3.3-70b-versatile",
        ],
    ),
    "chat_low_temp": ModelConfig(
        name=os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-20b"),
        provider=ModelProvider.GROQ,
        model_type=ModelType.CHAT,
        temperature=0.0,
        max_tokens=350,
        extra_params={"reasoning_effort": "low"} if "gpt-oss" in os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-20b") else {},
    ),
    "vision": ModelConfig(
        name=os.getenv("GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct"),
        provider=ModelProvider.GROQ,
        model_type=ModelType.VISION,
        temperature=0.25,
        max_tokens=500,
    ),
    "embedding": ModelConfig(
        name=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        provider=ModelProvider.OLLAMA,
        model_type=ModelType.EMBEDDING,
    ),
    "structured": ModelConfig(
        name=os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-20b"),
        provider=ModelProvider.GROQ,
        model_type=ModelType.STRUCTURED,
        temperature=0.0,
        max_tokens=250,
        extra_params={"reasoning_effort": "low"} if "gpt-oss" in os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-20b") else {},
    ),
}


# ==========================================================
# MODEL MANAGEMENT
# ==========================================================

class ModelManager:
    """Manages LLM instances with caching and fallbacks."""
    
    def __init__(self):
        self._models: dict[str, Any] = {}
        self._configs: dict[str, ModelConfig] = DEFAULT_MODELS.copy()
    
    def register_model(self, key: str, config: ModelConfig) -> None:
        """Register a custom model configuration."""
        self._configs[key] = config
        # Clear cache for this key
        if key in self._models:
            del self._models[key]
    
    @lru_cache(maxsize=10)
    def get_model(self, key: str = "chat", **overrides) -> Any:
        """Get or create a model instance with caching."""
        config = self._configs.get(key)
        if not config:
            raise ValueError(f"Unknown model key: {key}. Available: {list(self._configs.keys())}")
        
        # Merge overrides
        params = {
            "temperature": overrides.get("temperature", config.temperature),
            "max_tokens": overrides.get("max_tokens", config.max_tokens),
            "timeout": overrides.get("timeout", config.timeout),
            **config.extra_params,
            **overrides.get("extra_params", {}),
        }
        
        # Remove None values
        params = {k: v for k, v in params.items() if v is not None}
        
        logger.info(f"Creating model: {config.name} (provider: {config.provider}, type: {config.model_type})")
        logger.debug(f"Model params: {params}")
        
        return _get_chat_model(
            temperature=params.get("temperature", config.temperature),
            model_name=config.name if config.provider == ModelProvider.GROQ else None,
        )
    
    def get_model_with_fallback(self, key: str = "chat", **overrides) -> Any:
        """Get model with automatic fallback on failure."""
        config = self._configs.get(key)
        if not config:
            raise ValueError(f"Unknown model key: {key}")
        
        models_to_try = [config.name] + config.fallback_models
        last_error = None
        
        for model_name in models_to_try:
            try:
                params = {
                    "temperature": overrides.get("temperature", config.temperature),
                    "max_tokens": overrides.get("max_tokens", config.max_tokens),
                    **config.extra_params,
                    **overrides.get("extra_params", {}),
                }
                params = {k: v for k, v in params.items() if v is not None}
                
                logger.info(f"Trying model: {model_name}")
                return _get_chat_model(
                    temperature=params.get("temperature", config.temperature),
                    model_name=model_name,
                )
            except Exception as e:
                logger.warning(f"Model {model_name} failed: {e}")
                last_error = e
                continue
        
        raise RuntimeError(f"All models failed for {key}. Last error: {last_error}")


# Global model manager instance
_model_manager = ModelManager()


def get_model_manager() -> ModelManager:
    """Get the global model manager."""
    return _model_manager


def get_chat_model(
    task_or_temp: str | float = "chat",
    model_name: Optional[str] = None,
    temperature: float = 0.2,
    **kwargs
) -> Any:
    if isinstance(task_or_temp, (int, float)):
        temperature = float(task_or_temp)
    elif isinstance(task_or_temp, str) and task_or_temp:
        return _model_manager.get_model(task_or_temp, temperature=temperature, model_name=model_name, **kwargs)
    """
    Get a chat model instance.
    
    This is the main entry point used throughout the codebase.
    """
    if model_name:
        # Direct model name provided (backward compatibility)
        return _get_chat_model(temperature=temperature, model_name=model_name)
    
    # Use model manager with default chat model
    return _model_manager.get_model("chat", temperature=temperature, **kwargs)


# ==========================================================
# STRUCTURED OUTPUT CHAINS
# ==========================================================

def structured_chain(
    system_prompt: str,
    output_model: Type[T],
    model_key: str = "structured",
    local_model: Optional[str] = None,
    max_retries: int = 2,
) -> Runnable:
    """
    Create a structured output chain with validation and retries.
    
    Args:
        system_prompt: System prompt for the model
        output_model: Pydantic model for structured output
        model_key: Model configuration key
        local_model: Override model name (for backward compatibility)
        max_retries: Maximum retry attempts on validation failure
    
    Returns:
        Runnable that outputs validated Pydantic model instances
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    parser = PydanticOutputParser(pydantic_object=output_model)
    
    # Get model with structured output
    if local_model:
        model = _get_chat_model(0.0, local_model).with_structured_output(
            output_model,
            method=STRUCTURED_OUTPUT_METHOD,
        )
    else:
        model = _model_manager.get_model(model_key).with_structured_output(
            output_model,
            method=STRUCTURED_OUTPUT_METHOD,
        )
    
    # Create chain with retry logic
    chain = prompt | model
    
    # Add validation step
    async def validate_with_retry(input_data: dict, config: RunnableConfig = None) -> T:
        last_error = None
        for attempt in range(max_retries + 1):
            try:
                result = await chain.ainvoke(input_data, config=config)
                # Validate the result
                if isinstance(result, output_model):
                    return result
                # Try to parse if it's a dict
                return output_model.model_validate(result)
            except ValidationError as e:
                last_error = e
                logger.warning(f"Validation failed (attempt {attempt + 1}/{max_retries + 1}): {e}")
                if attempt < max_retries:
                    # Add error feedback to prompt
                    input_data = {
                        **input_data,
                        "input": f"{input_data['input']}\n\nPrevious output failed validation: {e}. Please correct and output valid JSON only."
                    }
                    continue
            except Exception as e:
                logger.error(f"Structured output error: {e}")
                last_error = e
                if attempt < max_retries:
                    continue
                break
        
        raise RuntimeError(f"Structured output failed after {max_retries + 1} attempts: {last_error}")
    
    # Return a runnable that uses the validation function
    from langchain_core.runnables import RunnableLambda
    return RunnableLambda(validate_with_retry)


# ==========================================================
# MESSAGE CONVERSION
# ==========================================================

def to_langchain_messages(
    history: list[dict],
    max_messages: Optional[int] = None,
    include_system: bool = True,
) -> list[BaseMessage]:
    """
    Convert conversation history to LangChain messages.
    
    Args:
        history: List of message dicts with 'role' and 'content'
        max_messages: Maximum number of messages to include (from end)
        include_system: Whether to include system messages
    
    Returns:
        List of LangChain message objects
    """
    messages: list[BaseMessage] = []
    
    # Apply max_messages limit
    if max_messages and len(history) > max_messages:
        history = history[-max_messages:]
    
    for turn in history:
        role = turn.get("role", "").lower()
        content = str(turn.get("content", "") or "").strip()
        
        if not content:
            continue
        
        if role == "system":
            if include_system:
                messages.append(SystemMessage(content=content))
        
        elif role in ("user", "human"):
            messages.append(HumanMessage(content=content))
        
        elif role in ("assistant", "ai"):
            messages.append(AIMessage(content=content))
        
        elif role == "tool":
            tool_call_id = turn.get("tool_call_id")
            if tool_call_id:
                messages.append(ToolMessage(content=content, tool_call_id=tool_call_id))
            else:
                logger.warning(f"Tool message missing tool_call_id: {turn}")
                messages.append(HumanMessage(content=f"[Tool Result] {content}"))
        
        else:
            logger.warning(f"Unknown role in history: {role}")
            messages.append(HumanMessage(content=content))
    
    return messages


def extract_text_content(messages: list[BaseMessage]) -> str:
    """Extract combined text content from messages."""
    parts = []
    for msg in messages:
        if isinstance(msg, (HumanMessage, AIMessage, SystemMessage)):
            parts.append(msg.content)
        elif isinstance(msg, ToolMessage):
            parts.append(f"[Tool: {msg.name or 'unknown'}] {msg.content}")
    return "\n\n".join(parts)


# ==========================================================
# TOKEN COUNTING & COST ESTIMATION
# ==========================================================

# Rough token estimation (4 chars ≈ 1 token for English)
CHARS_PER_TOKEN = 4

def estimate_tokens(text: str) -> int:
    """Rough token estimation."""
    return max(1, len(text) // CHARS_PER_TOKEN)


def estimate_message_tokens(messages: list[BaseMessage]) -> int:
    """Estimate tokens for a list of messages."""
    total = 0
    for msg in messages:
        total += estimate_tokens(str(msg.content))
        # Add overhead for message formatting
        total += 4  # role, formatting overhead
    return total


def estimate_cost(input_tokens: int, output_tokens: int, model: str = "gpt-oss-20b") -> dict:
    """
    Estimate cost (for Groq models, typically free but useful for tracking).
    
    Returns dict with token counts and estimated cost in USD.
    """
    # Groq is typically free, but we track tokens for monitoring
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "estimated_cost_usd": 0.0,  # Groq free tier
        "model": model,
    }


# ==========================================================
# ERROR HANDLING
# ==========================================================

def is_content_filter_error(error: Exception) -> bool:
    """Check if error is a content filter error."""
    return (
        isinstance(error, BadRequestError)
        and getattr(error, "code", None) == "content_filter"
    )


def is_rate_limit_error(error: Exception) -> bool:
    """Check if error is a rate limit error."""
    if isinstance(error, BadRequestError):
        code = getattr(error, "code", "")
        return "rate_limit" in str(code).lower() or "429" in str(code)
    return "rate limit" in str(error).lower() or "429" in str(error)


def is_model_unavailable_error(error: Exception) -> bool:
    """Check if error indicates model is unavailable."""
    error_str = str(error).lower()
    return any(keyword in error_str for keyword in [
        "model not found",
        "model unavailable",
        "model_deleted",
        "does not exist",
        "not available",
    ])


def classify_error(error: Exception) -> dict:
    """Classify error and suggest action."""
    if is_content_filter_error(error):
        return {
            "type": "content_filter",
            "retry": False,
            "fallback": True,
            "message": "Content was filtered. Please rephrase your question.",
        }
    if is_rate_limit_error(error):
        return {
            "type": "rate_limit",
            "retry": True,
            "fallback": True,
            "message": "Rate limit hit. Retrying with fallback model.",
        }
    if is_model_unavailable_error(error):
        return {
            "type": "model_unavailable",
            "retry": True,
            "fallback": True,
            "message": "Model unavailable. Trying fallback model.",
        }
    return {
        "type": "unknown",
        "retry": False,
        "fallback": False,
        "message": f"Error: {error}",
    }


# ==========================================================
# HEALTH CHECKS
# ==========================================================

async def check_model_health(model_key: str = "chat") -> dict:
    """Check if a model is responsive."""
    try:
        model = _model_manager.get_model(model_key)
        # Simple test invocation
        test_messages = [HumanMessage(content="Hello")]
        response = model.invoke(test_messages)
        return {
            "status": "healthy",
            "model": _model_manager._configs[model_key].name,
            "response_length": len(str(response.content)),
        }
    except Exception as e:
        logger.error(f"Model health check failed for {model_key}: {e}")
        return {
            "status": "unhealthy",
            "model": _model_manager._configs.get(model_key, ModelConfig(name="unknown")).name,
            "error": str(e),
        }


def list_available_models() -> list[dict]:
    """List all configured models."""
    return [
        {
            "key": key,
            "name": config.name,
            "provider": config.provider.value,
            "type": config.model_type.value,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
        }
        for key, config in _model_manager._configs.items()
    ]


# ==========================================================
# CONVENIENCE FUNCTIONS (backward compatibility)
# ==========================================================

def get_structured_model(
    output_model: Type[T],
    temperature: float = 0.0,
    model_name: Optional[str] = None,
) -> Any:
    """Get a model configured for structured output (backward compat)."""
    if model_name:
        return _get_chat_model(temperature, model_name).with_structured_output(
            output_model, method=STRUCTURED_OUTPUT_METHOD
        )
    return _model_manager.get_model("structured", temperature=temperature).with_structured_output(
        output_model, method=STRUCTURED_OUTPUT_METHOD
    )


# ==========================================================
# EXPORTS
# ==========================================================

__all__ = [
    # Model config
    "ModelProvider",
    "ModelType",
    "ModelConfig",
    "DEFAULT_MODELS",
    # Manager
    "ModelManager",
    "get_model_manager",
    # Main functions
    "get_chat_model",
    "structured_chain",
    "get_structured_model",
    # Message conversion
    "to_langchain_messages",
    "extract_text_content",
    # Token counting
    "estimate_tokens",
    "estimate_message_tokens",
    "estimate_cost",
    # Error handling
    "is_content_filter_error",
    "is_rate_limit_error",
    "is_model_unavailable_error",
    "classify_error",
    # Health
    "check_model_health",
    "list_available_models",
    # Backward compatibility
    "get_structured_model",
]


# ==========================================================
# IMPORTS (at bottom to avoid circular imports)
# ==========================================================

import os
import logging
from functools import lru_cache
from typing import Any, Optional, Type, TypeVar, Union
from enum import Enum

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, ValidationError
from openai import BadRequestError

from backend.clients import (
    STRUCTURED_OUTPUT_METHOD,
    get_chat_model as _get_chat_model,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
