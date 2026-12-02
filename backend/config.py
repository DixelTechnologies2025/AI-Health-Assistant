# config.py - Enhanced configuration with Pydantic Settings, validation, and environment support

import os
from functools import lru_cache
from typing import Literal, Optional
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

load_dotenv()


# ==========================================================
# ENVIRONMENT DETECTION
# ==========================================================

ENVIRONMENT = os.getenv("ENVIRONMENT", "development").lower()


# ==========================================================
# PYDANTIC SETTINGS CLASSES
# ==========================================================

class AIProviderSettings(BaseSettings):
    """AI provider configuration."""
    
    model_config = SettingsConfigDict(
        env_prefix="",
        case_sensitive=False,
        extra="ignore",
    )
    
    # Provider selection
    ai_provider: Literal["local", "groq", "azure", "chroma"] = Field(
        default="local",
        description="AI provider: local (Ollama), groq, azure, or chroma"
    )
    
    # Derived flags
    @property
    def use_local(self) -> bool:
        return self.ai_provider in ("local", "chroma")
    
    @property
    def use_groq(self) -> bool:
        return self.ai_provider == "groq"
    
    @property
    def use_azure(self) -> bool:
        return self.ai_provider == "azure"
    
    # Groq settings
    groq_api_key: str = Field(default="", description="Groq API key")
    groq_chat_model: str = Field(
        default="openai/gpt-oss-20b",
        description="Groq chat model name"
    )
    groq_vision_model: str = Field(
        default="meta-llama/llama-4-scout-17b-16e-instruct",
        description="Groq vision model for image analysis"
    )
    
    # Ollama settings
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Ollama server base URL"
    )
    ollama_chat_model: str = Field(
        default="qwen2.5:3b",
        description="Ollama chat model"
    )
    ollama_embed_model: str = Field(
        default="nomic-embed-text",
        description="Ollama embedding model"
    )
    ollama_guard_model: str = Field(
        default="qwen2.5:3b",
        description="Ollama guard model for safety"
    )
    
    # Azure OpenAI settings
    azure_openai_endpoint: str = Field(default="", description="Azure OpenAI endpoint")
    azure_openai_api_key: str = Field(default="", description="Azure OpenAI API key")
    azure_openai_api_version: str = Field(
        default="2024-10-21",
        description="Azure OpenAI API version"
    )
    chat_deployment: str = Field(
        default="gpt-4o-mini",
        description="Azure chat deployment name"
    )
    embedding_deployment: str = Field(
        default="text-embedding-3-small",
        description="Azure embedding deployment name"
    )
    embedding_dimensions: int = Field(
        default=768,
        description="Embedding vector dimensions"
    )
    
    # Active model names (computed)
    @property
    def chat_model_name(self) -> str:
        if self.use_groq:
            return self.groq_chat_model
        elif self.use_local:
            return self.ollama_chat_model
        else:
            return self.chat_deployment
    
    @property
    def embedding_model_name(self) -> str:
        if self.use_local or self.use_groq:
            return self.ollama_embed_model
        else:
            return self.embedding_deployment


class StorageSettings(BaseSettings):
    """Storage backend configuration."""
    
    model_config = SettingsConfigDict(
        env_prefix="",
        case_sensitive=False,
        extra="ignore",
    )
    
    # Local storage
    local_store_path: str = Field(
        default="data/local_store.json",
        description="Path to local JSON store"
    )
    
    # ChromaDB
    chroma_store_path: str = Field(
        default="data/chroma_db",
        description="ChromaDB persistence directory"
    )
    chroma_collection_name: str = Field(
        default="health_reports",
        description="ChromaDB collection name"
    )
    
    # Azure Cosmos DB
    cosmos_endpoint: str = Field(default="", description="Cosmos DB endpoint")
    cosmos_key: str = Field(default="", description="Cosmos DB key")
    cosmos_database: str = Field(default="ragdb", description="Cosmos database name")
    cosmos_container: str = Field(default="chunks", description="Cosmos container name")
    
    # Azure Document Intelligence
    docintel_endpoint: str = Field(default="", description="Document Intelligence endpoint")
    docintel_key: str = Field(default="", description="Document Intelligence key")


class ChunkingSettings(BaseSettings):
    """Document chunking configuration."""
    
    model_config = SettingsConfigDict(
        env_prefix="",
        case_sensitive=False,
        extra="ignore",
    )
    
    chunk_size: int = Field(
        default=1800,
        ge=100,
        le=10000,
        description="Maximum chunk size in characters"
    )
    chunk_overlap: int = Field(
        default=200,
        ge=0,
        le=2000,
        description="Overlap between chunks in characters"
    )


class RetrievalSettings(BaseSettings):
    """Retrieval and search configuration."""
    
    model_config = SettingsConfigDict(
        env_prefix="",
        case_sensitive=False,
        extra="ignore",
    )
    
    top_k: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Number of chunks to retrieve"
    )
    min_similarity: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum similarity threshold"
    )
    metadata_limit: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Maximum metadata search results"
    )
    final_context_chunks: int = Field(
        default=6,
        ge=1,
        le=20,
        description="Final chunks for context after merging"
    )
    
    # Search weights for hybrid search
    semantic_weight: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Weight for semantic search in hybrid mode"
    )
    keyword_weight: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Weight for keyword search in hybrid mode"
    )
    
    @field_validator("keyword_weight")
    @classmethod
    def validate_weights(cls, v, info):
        if info.data.get("semantic_weight") is not None:
            total = info.data["semantic_weight"] + v
            if abs(total - 1.0) > 0.01:
                raise ValueError("semantic_weight + keyword_weight must equal 1.0")
        return v


class ChatSettings(BaseSettings):
    """Chat behavior configuration."""
    
    model_config = SettingsConfigDict(
        env_prefix="",
        case_sensitive=False,
        extra="ignore",
    )
    
    max_history_messages: int = Field(
        default=6,
        ge=1,
        le=50,
        description="Maximum conversation history messages"
    )
    max_question_chars: int = Field(
        default=2000,
        ge=100,
        le=10000,
        description="Maximum question length"
    )
    max_agent_steps: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Maximum agent reasoning steps"
    )
    
    # Response settings
    response_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Default response temperature"
    )
    intake_temperature: float = Field(
        default=0.4,
        ge=0.0,
        le=2.0,
        description="Intake phase temperature"
    )
    structured_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Structured output temperature"
    )
    
    # Token limits
    max_tokens: int = Field(
        default=2000,
        ge=100,
        le=8000,
        description="Maximum output tokens"
    )
    intake_max_tokens: int = Field(
        default=450,
        ge=50,
        le=1000,
        description="Intake phase max tokens"
    )
    
    # Timeouts
    request_timeout: int = Field(
        default=60,
        ge=5,
        le=300,
        description="Request timeout in seconds"
    )
    stream_timeout: int = Field(
        default=30,
        ge=5,
        le=120,
        description="Stream timeout in seconds"
    )


class FeatureFlags(BaseSettings):
    """Feature toggles."""
    
    model_config = SettingsConfigDict(
        env_prefix="",
        case_sensitive=False,
        extra="ignore",
    )
    
    # Core features
    enable_rag: bool = Field(default=True, description="Enable RAG pipeline")
    enable_agent: bool = Field(default=True, description="Enable agent mode")
    enable_streaming: bool = Field(default=True, description="Enable streaming responses")
    
    # Medical features
    enable_skin_analysis: bool = Field(default=True, description="Enable skin photo analysis")
    enable_medical_records: bool = Field(default=True, description="Enable medical record upload")
    enable_nutrition: bool = Field(default=True, description="Enable nutrition guidance")
    enable_voice: bool = Field(default=False, description="Enable voice input/output")
    
    # Safety features
    enable_guardrails: bool = Field(default=True, description="Enable safety guardrails")
    enable_emergency_detection: bool = Field(default=True, description="Enable emergency symptom detection")
    enable_medication_safety: bool = Field(default=True, description="Enable medication safety checks")
    
    # Performance features
    enable_embedding_cache: bool = Field(default=True, description="Enable embedding caching")
    enable_query_cache: bool = Field(default=False, description="Enable query result caching")
    enable_async_logging: bool = Field(default=True, description="Enable async logging")
    
    # Language features
    enable_telugu: bool = Field(default=True, description="Enable Telugu support")
    enable_hindi: bool = Field(default=True, description="Enable Hindi support")
    
    # Analytics
    enable_analytics: bool = Field(default=True, description="Enable usage analytics")
    enable_feedback: bool = Field(default=False, description="Enable user feedback collection")


class LoggingSettings(BaseSettings):
    """Logging configuration."""
    
    model_config = SettingsConfigDict(
        env_prefix="",
        case_sensitive=False,
        extra="ignore",
    )
    
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        description="Log level"
    )
    log_format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        description="Log format string"
    )
    log_file: Optional[str] = Field(
        default=None,
        description="Log file path (None for console only)"
    )
    
    # Excel logging
    excel_log_enabled: bool = Field(default=True, description="Enable Excel logging")
    excel_log_dir: str = Field(default="logs", description="Excel log directory")
    excel_rotation: Literal["daily", "weekly", "monthly"] = Field(
        default="daily",
        description="Log rotation frequency"
    )
    excel_max_rows: int = Field(
        default=50000,
        ge=1000,
        description="Max rows per Excel file"
    )
    
    # JSON backup
    json_backup_enabled: bool = Field(default=True, description="Enable JSONL backup")
    json_compress_after_days: int = Field(
        default=7,
        ge=1,
        description="Compress JSON backups after N days"
    )


class ServerSettings(BaseSettings):
    """Server configuration."""
    
    model_config = SettingsConfigDict(
        env_prefix="",
        case_sensitive=False,
        extra="ignore",
    )
    
    host: str = Field(default="0.0.0.0", description="Server host")
    port: int = Field(default=8000, ge=1000, le=65535, description="Server port")
    workers: int = Field(default=1, ge=1, le=16, description="Worker processes")
    
    # CORS
    allowed_origins: str = Field(
        default="http://localhost:4200,http://127.0.0.1:4200",
        description="Comma-separated allowed origins"
    )
    
    # Frontend
    frontend_dist_path: str = Field(
        default="../web/dist/web/browser",
        description="Frontend build directory"
    )
    
    # Timezone
    timezone: str = Field(default="Asia/Kolkata", description="Server timezone")
    
    # File upload limits
    max_upload_size_mb: int = Field(default=5, ge=1, le=100, description="Max upload size in MB")
    max_image_size_mb: int = Field(default=5, ge=1, le=50, description="Max image size in MB")


# ==========================================================
# MAIN SETTINGS CLASS
# ==========================================================

class Settings(BaseSettings):
    """Main application settings aggregating all sections."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        nested_model_default_partial_update=True,
    )
    
    # Environment
    environment: Literal["development", "staging", "production"] = Field(
        default="development",
        description="Application environment"
    )
    
    # Sub-sections
    ai: AIProviderSettings = Field(default_factory=AIProviderSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    chat: ChatSettings = Field(default_factory=ChatSettings)
    features: FeatureFlags = Field(default_factory=FeatureFlags)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)
    
    # Debug
    debug: bool = Field(default=False, description="Debug mode")
    
    @model_validator(mode="after")
    def validate_cross_section(self) -> "Settings":
        """Validate cross-section dependencies."""
        # Ensure weights sum to 1
        if abs(self.retrieval.semantic_weight + self.retrieval.keyword_weight - 1.0) > 0.01:
            raise ValueError("semantic_weight + keyword_weight must equal 1.0")
        
        # Validate AI provider settings
        if self.ai.use_azure and not self.ai.azure_openai_endpoint:
            raise ValueError("AZURE_OPENAI_ENDPOINT required when AI_PROVIDER=azure")
        
        if self.ai.use_groq and not self.ai.groq_api_key:
            raise ValueError("GROQ_API_KEY required when AI_PROVIDER=groq")
        
        return self
    
    @property
    def is_production(self) -> bool:
        return self.environment == "production"
    
    @property
    def is_development(self) -> bool:
        return self.environment == "development"


# ==========================================================
# SETTINGS INSTANCE & ACCESS
# ==========================================================

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


def reload_settings() -> Settings:
    """Force reload of settings (clears cache)."""
    get_settings.cache_clear()
    return get_settings()


# ==========================================================
# BACKWARD COMPATIBILITY ALIASES (module-level for embedder.py etc.)
# ==========================================================

# These maintain compatibility with existing code that accesses config.USE_LOCAL etc.
_settings = get_settings()

# AI Provider
AI_PROVIDER = _settings.ai.ai_provider
USE_LOCAL = _settings.ai.use_local
USE_GROQ = _settings.ai.use_groq
USE_AZURE = _settings.ai.use_azure

# Groq
GROQ_API_KEY = _settings.ai.groq_api_key
GROQ_CHAT_MODEL = _settings.ai.groq_chat_model
GROQ_VISION_MODEL = _settings.ai.groq_vision_model

# Ollama
OLLAMA_BASE_URL = _settings.ai.ollama_base_url
OLLAMA_CHAT_MODEL = _settings.ai.ollama_chat_model
OLLAMA_EMBED_MODEL = _settings.ai.ollama_embed_model
OLLAMA_GUARD_MODEL = _settings.ai.ollama_guard_model

# Local Storage
LOCAL_STORE_PATH = _settings.storage.local_store_path

# ChromaDB
CHROMA_STORE_PATH = _settings.storage.chroma_store_path
CHROMA_COLLECTION_NAME = _settings.storage.chroma_collection_name

# Azure OpenAI
AZURE_OPENAI_ENDPOINT = _settings.ai.azure_openai_endpoint
AZURE_OPENAI_API_KEY = _settings.ai.azure_openai_api_key
AZURE_OPENAI_API_VERSION = _settings.ai.azure_openai_api_version
CHAT_DEPLOYMENT = _settings.ai.chat_deployment
EMBEDDING_DEPLOYMENT = _settings.ai.embedding_deployment
EMBEDDING_DIMENSIONS = _settings.ai.embedding_dimensions

# Active Models
CHAT_MODEL_NAME = _settings.ai.chat_model_name
EMBEDDING_MODEL_NAME = _settings.ai.embedding_model_name

# Document Intelligence
DOCINTEL_ENDPOINT = _settings.storage.docintel_endpoint
DOCINTEL_KEY = _settings.storage.docintel_key

# Cosmos DB
COSMOS_ENDPOINT = _settings.storage.cosmos_endpoint
COSMOS_KEY = _settings.storage.cosmos_key
COSMOS_DATABASE = _settings.storage.cosmos_database
COSMOS_CONTAINER = _settings.storage.cosmos_container

# Chunking
CHUNK_SIZE = _settings.chunking.chunk_size
CHUNK_OVERLAP = _settings.chunking.chunk_overlap

# Retrieval
TOP_K = _settings.retrieval.top_k
MIN_SIMILARITY = _settings.retrieval.min_similarity
METADATA_LIMIT = _settings.retrieval.metadata_limit
FINAL_CONTEXT_CHUNKS = _settings.retrieval.final_context_chunks

# Chat
MAX_HISTORY_MESSAGES = _settings.chat.max_history_messages
MAX_QUESTION_CHARS = _settings.chat.max_question_chars
MAX_AGENT_STEPS = _settings.chat.max_agent_steps


# ==========================================================
# VALIDATION & HEALTH CHECK
# ==========================================================

def validate_config() -> tuple[bool, list[str]]:
    """Validate configuration and return (is_valid, errors)."""
    errors = []
    
    try:
        settings = get_settings()
        
        # Check required API keys based on provider
        if settings.ai.use_groq and not settings.ai.groq_api_key:
            errors.append("GROQ_API_KEY is required when AI_PROVIDER=groq")
        
        if settings.ai.use_azure:
            if not settings.ai.azure_openai_endpoint:
                errors.append("AZURE_OPENAI_ENDPOINT is required when AI_PROVIDER=azure")
            if not settings.ai.azure_openai_api_key:
                errors.append("AZURE_OPENAI_API_KEY is required when AI_PROVIDER=azure")
        
        # Check paths exist for local storage
        if settings.ai.use_local:
            chroma_path = Path(settings.storage.chroma_store_path)
            if not chroma_path.parent.exists():
                errors.append(f"ChromaDB parent directory does not exist: {chroma_path.parent}")
        
        # Validate numeric ranges
        if settings.retrieval.min_similarity < 0 or settings.retrieval.min_similarity > 1:
            errors.append("MIN_SIMILARITY must be between 0 and 1")
        
        if settings.chat.response_temperature < 0 or settings.chat.response_temperature > 2:
            errors.append("RESPONSE_TEMPERATURE must be between 0 and 2")
        
        # Check retrieval weights
        if abs(settings.retrieval.semantic_weight + settings.retrieval.keyword_weight - 1.0) > 0.01:
            errors.append("semantic_weight + keyword_weight must equal 1.0")
        
    except Exception as e:
        errors.append(f"Configuration validation error: {e}")
    
    return len(errors) == 0, errors


def get_config_summary() -> dict:
    """Get configuration summary for debugging."""
    settings = get_settings()
    return {
        "environment": settings.environment,
        "ai_provider": settings.ai.ai_provider,
        "chat_model": settings.ai.chat_model_name,
        "embedding_model": settings.ai.embedding_model_name,
        "storage_type": "chroma" if settings.ai.use_local else "cosmos" if settings.ai.use_azure else "local",
        "features": {
            "rag": settings.features.enable_rag,
            "agent": settings.features.enable_agent,
            "skin_analysis": settings.features.enable_skin_analysis,
            "medical_records": settings.features.enable_medical_records,
            "nutrition": settings.features.enable_nutrition,
            "voice": settings.features.enable_voice,
            "guardrails": settings.features.enable_guardrails,
        },
        "retrieval": {
            "top_k": settings.retrieval.top_k,
            "min_similarity": settings.retrieval.min_similarity,
            "hybrid_weights": {
                "semantic": settings.retrieval.semantic_weight,
                "keyword": settings.retrieval.keyword_weight,
            },
        },
        "chat": {
            "max_history": settings.chat.max_history_messages,
            "max_tokens": settings.chat.max_tokens,
            "temperature": settings.chat.response_temperature,
        },
    }


# ==========================================================
# EXPORTS
# ==========================================================

__all__ = [
    # Main settings
    "Settings",
    "get_settings",
    "reload_settings",
    "validate_config",
    "get_config_summary",
    # Section settings
    "AIProviderSettings",
    "StorageSettings",
    "ChunkingSettings",
    "RetrievalSettings",
    "ChatSettings",
    "FeatureFlags",
    "LoggingSettings",
    "ServerSettings",
    # Backward compatibility
    "AI_PROVIDER",
    "USE_LOCAL",
    "USE_GROQ",
    "USE_AZURE",
    "GROQ_API_KEY",
    "GROQ_CHAT_MODEL",
    "GROQ_VISION_MODEL",
    "OLLAMA_BASE_URL",
    "OLLAMA_CHAT_MODEL",
    "OLLAMA_EMBED_MODEL",
    "OLLAMA_GUARD_MODEL",
    "LOCAL_STORE_PATH",
    "CHROMA_STORE_PATH",
    "CHROMA_COLLECTION_NAME",
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_API_VERSION",
    "CHAT_DEPLOYMENT",
    "EMBEDDING_DEPLOYMENT",
    "EMBEDDING_DIMENSIONS",
    "CHAT_MODEL_NAME",
    "EMBEDDING_MODEL_NAME",
    "DOCINTEL_ENDPOINT",
    "DOCINTEL_KEY",
    "COSMOS_ENDPOINT",
    "COSMOS_KEY",
    "COSMOS_DATABASE",
    "COSMOS_CONTAINER",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "TOP_K",
    "MIN_SIMILARITY",
    "METADATA_LIMIT",
    "FINAL_CONTEXT_CHUNKS",
    "MAX_HISTORY_MESSAGES",
    "MAX_QUESTION_CHARS",
    "MAX_AGENT_STEPS",
]


# ==========================================================
# SECTION SETTINGS CLASSES FOR EXPORT
# ==========================================================

__all__ = [
    # Main settings
    "Settings",
    "get_settings",
    "reload_settings",
    "validate_config",
    "get_config_summary",
    # Section settings
    "AIProviderSettings",
    "StorageSettings",
    "ChunkingSettings",
    "RetrievalSettings",
    "ChatSettings",
    "FeatureFlags",
    "LoggingSettings",
    "ServerSettings",
    # Backward compatibility
    "AI_PROVIDER",
    "USE_LOCAL",
    "USE_GROQ",
    "USE_AZURE",
    "GROQ_API_KEY",
    "GROQ_CHAT_MODEL",
    "GROQ_VISION_MODEL",
    "OLLAMA_BASE_URL",
    "OLLAMA_CHAT_MODEL",
    "OLLAMA_EMBED_MODEL",
    "OLLAMA_GUARD_MODEL",
    "LOCAL_STORE_PATH",
    "CHROMA_STORE_PATH",
    "CHROMA_COLLECTION_NAME",
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_API_VERSION",
    "CHAT_DEPLOYMENT",
    "EMBEDDING_DEPLOYMENT",
    "EMBEDDING_DIMENSIONS",
    "CHAT_MODEL_NAME",
    "EMBEDDING_MODEL_NAME",
    "DOCINTEL_ENDPOINT",
    "DOCINTEL_KEY",
    "COSMOS_ENDPOINT",
    "COSMOS_KEY",
    "COSMOS_DATABASE",
    "COSMOS_CONTAINER",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "TOP_K",
    "MIN_SIMILARITY",
    "METADATA_LIMIT",
    "FINAL_CONTEXT_CHUNKS",
    "MAX_HISTORY_MESSAGES",
    "MAX_QUESTION_CHARS",
    "MAX_AGENT_STEPS",
]


# ==========================================================
# SECTION SETTINGS CLASSES FOR EXPORT
# ==========================================================

__all__ = [
    # Main settings
    "Settings",
    "get_settings",
    "reload_settings",
    "validate_config",
    "get_config_summary",
    # Section settings
    "AIProviderSettings",
    "StorageSettings",
    "ChunkingSettings",
    "RetrievalSettings",
    "ChatSettings",
    "FeatureFlags",
    "LoggingSettings",
    "ServerSettings",
    # Backward compatibility
    "AI_PROVIDER",
    "USE_LOCAL",
    "USE_GROQ",
    "USE_AZURE",
    "GROQ_API_KEY",
    "GROQ_CHAT_MODEL",
    "GROQ_VISION_MODEL",
    "OLLAMA_BASE_URL",
    "OLLAMA_CHAT_MODEL",
    "OLLAMA_EMBED_MODEL",
    "OLLAMA_GUARD_MODEL",
    "LOCAL_STORE_PATH",
    "CHROMA_STORE_PATH",
    "CHROMA_COLLECTION_NAME",
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_API_VERSION",
    "CHAT_DEPLOYMENT",
    "EMBEDDING_DEPLOYMENT",
    "EMBEDDING_DIMENSIONS",
    "CHAT_MODEL_NAME",
    "EMBEDDING_MODEL_NAME",
    "DOCINTEL_ENDPOINT",
    "DOCINTEL_KEY",
    "COSMOS_ENDPOINT",
    "COSMOS_KEY",
    "COSMOS_DATABASE",
    "COSMOS_CONTAINER",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "TOP_K",
    "MIN_SIMILARITY",
    "METADATA_LIMIT",
    "FINAL_CONTEXT_CHUNKS",
    "MAX_HISTORY_MESSAGES",
    "MAX_QUESTION_CHARS",
    "MAX_AGENT_STEPS",
]