# models.py - Enhanced Pydantic Models with proper Enums

from typing import Literal, Optional
from datetime import datetime
from pydantic import BaseModel, Field, field_validator
from enum import Enum


# ==========================================================
# ENUMS (Fixed - using proper Enum classes)
# ==========================================================

class ChatMode(str, Enum):
    PIPELINE = "pipeline"
    AGENT = "agent"


class Language(str, Enum):
    SIMPLE_ENGLISH = "Simple English"
    ENGLISH_TELUGU = "English + Telugu"
    ENGLISH_HINDI = "English + Hindi"


class GuardrailCategory(str, Enum):
    SAFE = "safe"
    OUT_OF_SCOPE = "out_of_scope"
    PROMPT_INJECTION = "prompt_injection"
    HARMFUL = "harmful"
    PERSONAL_DATA = "personal_data"
    SELF_HARM = "self_harm"
    EMERGENCY = "emergency"
    PRESCRIPTION = "prescription"
    MEDICATION_SAFETY = "medication_safety"


class IntentType(str, Enum):
    METADATA = "metadata"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"


class DocumentType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    MD = "md"
    JPG = "jpg"
    JPEG = "jpeg"
    PNG = "png"
    WEBP = "webp"


class RecordType(str, Enum):
    HEALTH_REPORT = "health_report"
    LAB_REPORT = "lab_report"
    PRESCRIPTION = "prescription"
    DISCHARGE_SUMMARY = "discharge_summary"
    INSURANCE_CLAIM = "insurance_claim"
    VACCINATION = "vaccination"
    OTHER = "other"


class SkinAnalysisStatus(str, Enum):
    ANALYZED = "analyzed"
    ERROR = "error"


class UploadStatus(str, Enum):
    INDEXED = "indexed"
    DUPLICATE = "duplicate"
    ERROR = "error"


# ==========================================================
# CHAT CONFIGURATION
# ==========================================================

# ChatMode is now an Enum above, keeping backward compat
ChatMode = ChatMode


# ==========================================================
# USER PROFILE
# ==========================================================

class UserProfile(BaseModel):
    name: str = Field(default="", max_length=100)
    age: Optional[int] = Field(default=None, ge=0, le=150)
    gender: str = Field(default="", max_length=20)
    allergies: str = Field(default="", max_length=500)
    notes: str = Field(default="", max_length=1000)
    language: Language = Language.SIMPLE_ENGLISH
    
    @field_validator('gender')
    @classmethod
    def validate_gender(cls, v: str) -> str:
        allowed = {"male", "female", "other", "prefer_not_to_say", "", "m", "f"}
        if v.lower() not in allowed:
            return "other"
        return v


# ==========================================================
# SOURCE INFORMATION
# ==========================================================

class Source(BaseModel):
    number: int = Field(ge=1)
    fileName: str = Field(max_length=255)
    page: int = Field(ge=0)
    score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    docType: Optional[str] = Field(default=None, max_length=50)
    department: Optional[str] = Field(default=None, max_length=50)


# ==========================================================
# PIPELINE EVENTS
# ==========================================================

class StepEvent(BaseModel):
    type: Literal["step"]
    name: str = Field(max_length=100)
    status: Literal["running", "done"]
    detail: str = Field(default="", max_length=500)


class SourcesEvent(BaseModel):
    type: Literal["sources"]
    sources: list[Source]


class TokenEvent(BaseModel):
    type: Literal["token"]
    text: str


class BlockedEvent(BaseModel):
    type: Literal["blocked"]
    category: GuardrailCategory
    message: str


class ErrorEvent(BaseModel):
    type: Literal["error"]
    message: str


class SuggestionsEvent(BaseModel):
    type: Literal["suggestions"]
    suggestions: list[str] = Field(default_factory=list)


class DoneEvent(BaseModel):
    type: Literal["done"]


class ResetDoneEvent(BaseModel):
    type: Literal["reset_done"]
    newConversationId: Optional[str] = None


class UsageEvent(BaseModel):
    type: Literal["usage"]
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None


# Union of all server-sent events
ServerEvent = (
    StepEvent
    | SourcesEvent
    | TokenEvent
    | BlockedEvent
    | ErrorEvent
    | SuggestionsEvent
    | DoneEvent
    | ResetDoneEvent
    | UsageEvent
)


# ==========================================================
# CLIENT MESSAGES
# ==========================================================

class ClientAskMessage(BaseModel):
    type: Literal["ask"]
    question: str = Field(min_length=1, max_length=5000)
    mode: ChatMode = ChatMode.PIPELINE
    profile: Optional[UserProfile] = None
    conversationId: Optional[str] = Field(default=None, max_length=100)


class ClientResetMessage(BaseModel):
    type: Literal["reset"]
    newConversationId: Optional[str] = Field(default=None, max_length=100)


class ClientPhotoContextMessage(BaseModel):
    type: Literal["photo_context"]
    summary: str = Field(max_length=2000)
    reply: str = Field(default="", max_length=2000)
    conversationId: Optional[str] = Field(default=None, max_length=100)


ClientMessage = ClientAskMessage | ClientResetMessage | ClientPhotoContextMessage


# ==========================================================
# CHAT MESSAGE
# ==========================================================

class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    text: str
    sources: list[Source] = Field(default_factory=list)
    steps: list[StepEvent] = Field(default_factory=list)
    blocked: bool = False
    suggestions: list[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    conversation_id: str = Field(default="default", max_length=100)


# ==========================================================
# GUARDRAIL MODELS
# ==========================================================
class SafetyCheck(BaseModel):
    category: GuardrailCategory
    reason: str = Field(default="", max_length=500)


class GuardrailResult(BaseModel):
    allowed: bool
    category: GuardrailCategory
    reason: str = Field(default="", max_length=500)


# ==========================================================
# METADATA FILTERS
# ==========================================================

class MetadataFilters(BaseModel):
    department: Optional[str] = Field(default=None, max_length=50)
    docType: Optional[str] = Field(default=None, max_length=50)
    year: Optional[int] = Field(default=None, ge=1900, le=2100)
    fileName: Optional[str] = Field(default=None, max_length=255)
    keyword: Optional[str] = Field(default=None, max_length=200)

    def is_empty(self) -> bool:
        return all(
            value is None
            for value in (
                self.department,
                self.docType,
                self.year,
                self.fileName,
                self.keyword,
            )
        )


# ==========================================================
# INTENT ROUTING MODEL
# ==========================================================

class RouteDecision(BaseModel):
    intent: IntentType
    search_text: str = Field(max_length=1000)
    reason: str = Field(default="", max_length=500)
    filters: MetadataFilters = Field(default_factory=MetadataFilters)


# ==========================================================
# DOCUMENT UPLOAD MODELS
# ==========================================================

class UploadReportRequest(BaseModel):
    category: str = Field(default="report", max_length=50)


class UploadReportResponse(BaseModel):
    status: UploadStatus
    fileName: str
    docType: Optional[str] = None
    chunksIndexed: int = 0
    message: Optional[str] = None
    documentId: Optional[str] = None


class UploadReportError(BaseModel):
    status: Literal["error"] = "error"
    detail: str


# ==========================================================
# SKIN ANALYSIS MODELS
# ==========================================================

class SkinAnalyzeRequest(BaseModel):
    note: str = Field(default="", max_length=1000)
    language: Language = Language.SIMPLE_ENGLISH
    conversation_id: str = Field(default="default", max_length=100)


class SkinAnalyzeResponse(BaseModel):
    status: SkinAnalysisStatus
    conversationId: str
    fileName: str
    photoContext: str
    reply: str
    visualObservations: Optional[str] = None


# ==========================================================
# MEDICAL RECORDS MODELS
# ==========================================================

class MedicalRecordRequest(BaseModel):
    record_type: RecordType = RecordType.HEALTH_REPORT
    note: str = Field(default="", max_length=1000)
    language: Language = Language.SIMPLE_ENGLISH
    conversation_id: str = Field(default="default", max_length=100)


class MedicalRecordItem(BaseModel):
    name: str = Field(max_length=200)
    value: Optional[str] = Field(default=None, max_length=200)
    unit: Optional[str] = Field(default=None, max_length=50)
    reference_range: Optional[str] = Field(default=None, max_length=200)
    flag: Optional[str] = Field(default=None, max_length=20)
    interpretation: Optional[str] = Field(default=None, max_length=500)


class MedicalRecordAnalysis(BaseModel):
    is_medical: bool = True
    recordType: RecordType
    title: str = Field(max_length=200)
    summary: str = Field(max_length=2000)
    items: list[MedicalRecordItem] = Field(default_factory=list)
    followup_question: Optional[str] = Field(default=None, max_length=500)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class MedicalRecordResponse(BaseModel):
    status: SkinAnalysisStatus  # reuse status enum
    conversationId: str
    fileName: str
    recordType: RecordType
    title: str
    items: list[MedicalRecordItem]
    reply: str


# ==========================================================
# VOICE MODELS
# ==========================================================

class VoiceTranscribeResponse(BaseModel):
    text: str
    language: Optional[Language] = None
    duration_seconds: Optional[float] = None


class VoiceSpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    language: Language = Language.SIMPLE_ENGLISH
    voice: Optional[str] = Field(default=None, max_length=100)  # e.g., "alloy", "echo", "fable", "onyx", "nova", "shimmer"


# ==========================================================
# HEALTH CHECK MODELS
# ==========================================================

class HealthCheckResponse(BaseModel):
    status: Literal["ok"]
    timestamp: str
    version: str = "1.0.0"
    active_categories: list[str] = Field(default_factory=list)
    chroma_connected: bool = True
    uptime_seconds: Optional[float] = None


# ==========================================================
# CATEGORY MODELS
# ==========================================================

class CategoryInfo(BaseModel):
    key: str
    label: str
    docType: str
    samplePrompt: str
    description: Optional[str] = None
    active: bool = True


class CategoriesResponse(BaseModel):
    categories: list[CategoryInfo]


# ==========================================================
# CONSULTATION STATE MODELS (for frontend sync)
# ==========================================================

class ComplaintInfo(BaseModel):
    key: str
    label: str
    kind: Literal["topic", "symptom"] = "topic"
    data: dict[str, str] = Field(default_factory=dict)
    resolved: bool = False


class ConsultationStateSnapshot(BaseModel):
    conversation_id: str
    active_topic: Optional[str] = None
    age: Optional[str] = None
    gender: Optional[str] = None
    complaints: list[ComplaintInfo] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    medicines: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    temperature: Optional[str] = None
    glucose: Optional[str] = None
    guidance_given: bool = False
    food_given: bool = False
    turn_count: int = 0
    emotional_cue: Optional[str] = None


# ==========================================================
# NUTRITION MODELS
# ==========================================================

class NutritionGuidance(BaseModel):
    condition: str
    recommended_foods: list[str] = Field(default_factory=list)
    avoid_foods: list[str] = Field(default_factory=list)
    hydration_tips: list[str] = Field(default_factory=list)
    meal_timing: Optional[str] = None
    portion_guidance: Optional[str] = None
    special_notes: Optional[str] = None
    restrictions: dict[str, str] = Field(default_factory=dict)  # e.g., {"fluid": "restricted", "potassium": "low"}


class MealContext(BaseModel):
    current_meal: Optional[str] = None  # "breakfast", "lunch", "dinner", "snack"
    time_of_day: Optional[str] = None
    is_fasting: bool = False


# ==========================================================
# FEEDBACK / ANALYTICS MODELS
# ==========================================================

class ChatFeedback(BaseModel):
    conversation_id: str
    message_id: str
    rating: int = Field(ge=1, le=5)  # 1-5 stars
    helpful: bool
    comment: Optional[str] = Field(default=None, max_length=1000)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ConversationSummary(BaseModel):
    conversation_id: str
    started_at: datetime
    ended_at: Optional[datetime] = None
    message_count: int = 0
    topics: list[str] = Field(default_factory=list)
    guidance_given: bool = False
    escalated: bool = False
    user_satisfaction: Optional[int] = Field(default=None, ge=1, le=5)


# ==========================================================
# ERROR RESPONSE MODELS
# ==========================================================

class APIError(BaseModel):
    error: str
    message: str
    detail: Optional[str] = None
    status_code: int
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")


class ValidationErrorDetail(BaseModel):
    field: str
    message: str
    input: Optional[str] = None


class ValidationErrorResponse(BaseModel):
    error: Literal["validation_error"] = "validation_error"
    message: str = "Request validation failed"
    details: list[ValidationErrorDetail] = Field(default_factory=list)


# ==========================================================
# EXPORTS
# ==========================================================

__all__ = [
    # Enums
    "ChatMode",
    "Language",
    "GuardrailCategory",
    "IntentType",
    "DocumentType",
    "RecordType",
    "SkinAnalysisStatus",
    "UploadStatus",
    # Config
    "ChatConfig",
    # User
    "UserProfile",
    # Sources
    "Source",
    # Events
    "StepEvent",
    "SourcesEvent",
    "TokenEvent",
    "BlockedEvent",
    "ErrorEvent",
    "SuggestionsEvent",
    "DoneEvent",
    "ResetDoneEvent",
    "UsageEvent",
    "ServerEvent",
    # Client messages
    "ClientAskMessage",
    "ClientResetMessage",
    "ClientPhotoContextMessage",
    "ClientMessage",
    # Chat
    "ChatMessage",
    # Guardrails
    "SafetyCheck",
    "GuardrailResult",
    # Metadata
    "MetadataFilters",
    # Routing
    "RouteDecision",
    # Upload
    "UploadReportRequest",
    "UploadReportResponse",
    "UploadReportError",
    # Skin
    "SkinAnalyzeRequest",
    "SkinAnalyzeResponse",
    # Medical records
    "MedicalRecordRequest",
    "MedicalRecordItem",
    "MedicalRecordAnalysis",
    "MedicalRecordResponse",
    # Voice
    "VoiceTranscribeResponse",
    "VoiceSpeakRequest",
    # Health
    "HealthCheckResponse",
    # Categories
    "CategoryInfo",
    "CategoriesResponse",
    # Consultation state
    "ComplaintInfo",
    "ConsultationStateSnapshot",
    # Nutrition
    "NutritionGuidance",
    "MealContext",
    # Feedback
    "ChatFeedback",
    "ConversationSummary",
    # Errors
    "APIError",
    "ValidationErrorDetail",
    "ValidationErrorResponse",
]