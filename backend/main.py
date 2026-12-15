# Safeguard for groq==0.8.0: strip unsupported reasoning_effort kwarg before any imports
try:
    from groq.resources.chat.completions import Completions as _GroqCompletions, AsyncCompletions as _GroqAsyncCompletions
    _orig_create = _GroqCompletions.create
    _orig_acreate = _GroqAsyncCompletions.create

    def _safe_create(self, *args, **kwargs):
        kwargs.pop("reasoning_effort", None)
        return _orig_create(self, *args, **kwargs)

    async def _safe_acreate(self, *args, **kwargs):
        kwargs.pop("reasoning_effort", None)
        return await _orig_acreate(self, *args, **kwargs)

    _GroqCompletions.create = _safe_create
    _GroqAsyncCompletions.create = _safe_acreate
except Exception:
    pass

# main.py - Enhanced FastAPI application with proper lifecycle and error handling

from pathlib import Path
import asyncio
import base64
import hashlib
import io
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from groq import Groq
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ==========================================================
# LOAD ENVIRONMENT VARIABLES FIRST (before any other imports)
# ==========================================================
from dotenv import load_dotenv
load_dotenv()  # <-- THIS MUST BE FIRST

from backend import config, store
from backend.chat.agent import run_agent
from backend.chat.medical_records import _resolve_models
from backend.chat.conversation_state import get_or_create_state, reset_state
from backend.chat.disease_registry import get_active_doc_types
from backend.chat.pipeline import run_pipeline
from backend.ingestion.embedder import embed_query
try:
    from backend.logs.excel_logger import log_chat_interaction
except ModuleNotFoundError:
    def log_chat_interaction(*args, **kwargs):
        return None

# ==========================================================
# LIFESPAN MANAGEMENT
# ==========================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown."""
    # Startup
    print("[STARTUP] AI Health Assistant API starting...")
    verify_active_report_categories()
    print("[STARTUP] API ready")
    yield
    # Shutdown
    print("[SHUTDOWN] AI Health Assistant API shutting down...")

import html as _html

def _to_expressive_ssml(text: str, voice_name: str) -> str:
    """Wrap spoken reply in Edge-TTS SSML with natural pauses and warm rhythm."""
    clean = " ".join(text.strip().split())
    escaped = _html.escape(clean)
    # Add subtle breath pauses after sentence endings and commas
    escaped = re.sub(r"([.!?])\s+", r'\1<break time="240ms"/> ', escaped)
    escaped = re.sub(r",\s+", r',<break time="120ms"/> ', escaped)
    lang = "te-IN" if "te-IN" in voice_name else "en-US"
    # Slightly warmer, unhurried conversational pace
    return (
        f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="{lang}">'
        f'<voice name="{voice_name}">'
        f'<prosody rate="-3%" pitch="+1Hz">{escaped}</prosody>'
        f'</voice></speak>'
    )

app = FastAPI(
    title="AI Health Assistant API",
    version="1.0.0",
    description="AI-powered health consultation with document-grounded RAG",
    lifespan=lifespan,
)
from fastapi.middleware.cors import CORSMiddleware
from backend.family_voice.router import router as family_voice_router
app.add_middleware(
    CORSMiddleware,
    allow_origins=['https://carepulse-ai.aihealthchatbot.workers.dev', '*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)
app.include_router(family_voice_router)


# ==========================================================
# CORS CONFIGURATION
# ==========================================================

allowed_origins = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["*"],
)

# ==========================================================
# CONSTANTS & CONFIGURATION
# ==========================================================

MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")
ALLOWED_DOC_EXTENSIONS = (".pdf", ".docx", ".txt", ".md")
ALLOWED_MEDICAL_EXTENSIONS = (".pdf", ".jpg", ".jpeg", ".png", ".webp")

# Per-conversation skin photo store (isolated by conversation_id)
SESSION_SKIN_PHOTOS: dict[str, dict[str, str]] = {}

# Privacy retention, WebSocket rate limiting, and latency tracking (no PHI stored)
CHAT_RETENTION_SECONDS = int(os.getenv("CAREPULSE_CHAT_RETENTION_SECONDS", "86400"))
WS_RATE_LIMIT_MAX = int(os.getenv("CAREPULSE_WS_RATE_LIMIT_MAX", "20"))
WS_EMERGENCY_RATE_LIMIT_MAX = int(os.getenv("CAREPULSE_WS_EMERGENCY_RATE_LIMIT_MAX", "5"))
WS_RATE_LIMIT_WINDOW = float(os.getenv("CAREPULSE_WS_RATE_LIMIT_WINDOW", "60"))
LATENCY_WARN_MS = float(os.getenv("CAREPULSE_LATENCY_WARN_MS", "3000"))

SESSION_TIMESTAMPS: dict[str, float] = {}
SESSION_TOKENS: dict[str, str] = {}
WS_RATE_BUCKETS: dict[str, list[float]] = {}
WS_EMERGENCY_BUCKETS: dict[str, list[float]] = {}


def register_session_token(conversation_id: str) -> str:
    """Create or return the cryptographic ownership token for a conversation_id."""
    import secrets
    cid = conversation_id.strip()
    if cid not in SESSION_TOKENS:
        SESSION_TOKENS[cid] = secrets.token_urlsafe(32)
    return SESSION_TOKENS[cid]


def verify_session_token(conversation_id: str, provided_token: str | None) -> bool:
    """Verify ownership token using constant-time comparison."""
    import hmac
    if not conversation_id or not conversation_id.strip() or not provided_token:
        return False
    expected = SESSION_TOKENS.get(conversation_id.strip())
    if not expected:
        return False
    return hmac.compare_digest(provided_token.strip(), expected)


def expire_stale_sessions(now: float | None = None) -> int:
    """Expire stored in-memory session state older than CHAT_RETENTION_SECONDS."""
    import time as _time
    ts = now if now is not None else _time.time()
    expired = [cid for cid, last in list(SESSION_TIMESTAMPS.items()) if (ts - last) > CHAT_RETENTION_SECONDS]
    for cid in expired:
        delete_chat_session(cid)
    return len(expired)


def delete_chat_session(conversation_id: str) -> bool:
    """Delete a single conversation's in-memory state, skin photo, token, and rate-limit bucket."""
    if not conversation_id or not conversation_id.strip():
        return False
    cid = conversation_id.strip()
    reset_state(cid)
    SESSION_SKIN_PHOTOS.pop(cid, None)
    SESSION_TIMESTAMPS.pop(cid, None)
    SESSION_TOKENS.pop(cid, None)
    WS_RATE_BUCKETS.pop(cid, None)
    return True


def _check_bucket(buckets: dict[str, list[float]], key: str, limit: int, ts: float) -> bool:
    bucket = [t for t in buckets.get(key, []) if (ts - t) < WS_RATE_LIMIT_WINDOW]
    if len(bucket) >= limit:
        buckets[key] = bucket
        return False
    bucket.append(ts)
    buckets[key] = bucket
    return True


def check_ws_rate_limit(
    session_key: str,
    is_emergency: bool = False,
    now: float | None = None,
    connection_key: str | None = None,
) -> bool:
    """Return True if allowed, False if rate-limited.

    Enforces both per-conversation and per-connection limits so changing conversationId
    cannot bypass rate limiting. Emergency messages use a dedicated emergency bucket
    to keep safety guidance available while preventing unlimited flooding.
    """
    import time as _time
    ts = now if now is not None else _time.time()
    if is_emergency:
        ekey = connection_key or session_key
        return _check_bucket(WS_EMERGENCY_BUCKETS, ekey, WS_EMERGENCY_RATE_LIMIT_MAX, ts)
    if connection_key and not _check_bucket(WS_RATE_BUCKETS, connection_key, WS_RATE_LIMIT_MAX, ts):
        return False
    return _check_bucket(WS_RATE_BUCKETS, session_key, WS_RATE_LIMIT_MAX, ts)


@app.delete("/api/chat/{conversation_id}")
async def api_delete_chat(
    conversation_id: str,
    request: Request,
    session_token: str | None = None,
):
    """Delete stored in-memory state for a specific conversation after verifying ownership."""
    if not conversation_id or not conversation_id.strip():
        raise HTTPException(status_code=400, detail="Invalid conversation_id")
    token = request.headers.get("X-Session-Token") or session_token
    if not verify_session_token(conversation_id, token):
        raise HTTPException(status_code=403, detail="Unauthorized: invalid or missing session token")
    delete_chat_session(conversation_id)
    return {"deleted": True}


def _extract_auth_user(request: Request) -> str:
    """Resolve authenticated user_id from Bearer or X-Auth-Token header (never conversation_id)."""
    from backend.chat.account_memory import authenticate_token

    auth_header = request.headers.get("Authorization", "")
    token = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else request.headers.get("X-Auth-Token")
    user_id = authenticate_token(token)
    if not user_id:
        raise HTTPException(status_code=401, detail="Unauthorized: valid auth token required")
    return user_id


@app.post("/api/auth/register")
async def api_register(payload: dict[str, Any]):
    """Register a new user account."""
    from backend.chat.account_memory import register_user

    try:
        return register_user(str(payload.get("username") or ""), str(payload.get("password") or ""))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/auth/login")
async def api_login(payload: dict[str, Any]):
    """Authenticate an existing user account."""
    from backend.chat.account_memory import login_user

    res = login_user(str(payload.get("username") or ""), str(payload.get("password") or ""))
    if not res:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return res


@app.post("/api/auth/logout")
async def api_logout(request: Request):
    from backend.chat.account_memory import revoke_auth_token

    auth_header = request.headers.get("Authorization", "")
    token = (
        auth_header[7:].strip()
        if auth_header.lower().startswith("bearer ")
        else request.headers.get("X-Auth-Token")
    )

    await asyncio.to_thread(revoke_auth_token, token)
    return {"logged_out": True}


@app.get("/api/account/memory")
async def api_get_account_memory(request: Request, member_relation: str | None = None):
    """View saved health history for the authenticated user."""
    from backend.chat.account_memory import get_user_history

    user_id = _extract_auth_user(request)
    return {"user_id": user_id, "records": get_user_history(user_id, member_relation=member_relation)}


@app.post("/api/account/memory")
async def api_save_account_memory(request: Request, payload: dict[str, Any]):
    """Save health details for the authenticated user only when consent_granted=True."""
    from backend.chat.account_memory import save_health_record

    user_id = _extract_auth_user(request)
    return save_health_record(
        user_id,
        str(payload.get("member_relation") or "self"),
        consent_granted=bool(payload.get("consent_granted", True)),
        member_label=str(payload.get("member_label") or ""),
        age=payload.get("age"),
        conditions=payload.get("conditions") or [],
        allergies=payload.get("allergies") or [],
        notes=payload.get("notes") or [],
    )


@app.delete("/api/account/memory")
async def api_delete_account_memory(request: Request, member_relation: str | None = None):
    """Delete saved health history for the authenticated user."""
    from backend.chat.account_memory import delete_user_history

    user_id = _extract_auth_user(request)
    deleted_count = delete_user_history(user_id, member_relation=member_relation)
    return {"deleted": True, "count": deleted_count}


def inspect_skin_image_visuals(raw_bytes: bytes, filename_hint: str) -> str:
    """Fallback visual feature extraction from image pixels when vision model is unavailable."""
    visual_notes: list[str] = []
    if filename_hint:
        visual_notes.append(f"Context: {filename_hint}")

    try:
        from PIL import Image

        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        img.thumbnail((160, 160))
        pixels = list(img.getdata())
        total = max(len(pixels), 1)

        red_dominant = sum(1 for r, g, b in pixels if r > 140 and r > g + 25 and r > b + 25)
        pale_raised = sum(1 for r, g, b in pixels if r > 185 and g > 155 and b > 145)
        dark_scaly = sum(1 for r, g, b in pixels if r < 115 and g < 95 and b < 85)

        red_pct = round((red_dominant / total) * 100)
        pale_pct = round((pale_raised / total) * 100)
        dark_pct = round((dark_scaly / total) * 100)

        if red_pct >= 18:
            visual_notes.append("Visible inflamed red patches on the skin")
        elif red_pct >= 7:
            visual_notes.append("Localized pinkish-red irritation or bumps on the skin")

        if pale_pct >= 25 and red_pct >= 8:
            visual_notes.append("Raised pale welts surrounded by redness")
        elif dark_pct >= 20:
            visual_notes.append("Dry, darker, or slightly scaly skin patch")
    except Exception:
        pass

    return ". ".join(visual_notes) if visual_notes else "Visible localized skin rash/irritation"


def extract_pages_from_upload(filename: str, raw_bytes: bytes) -> list[tuple[int, str]]:
    """Extract text pages from uploaded document."""
    lower = filename.lower()

    if lower.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx, text))
        return pages

    if lower.endswith(".docx"):
        from docx import Document as DocxDocument

        doc = DocxDocument(io.BytesIO(raw_bytes))
        full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip()).strip()
        return [(1, full_text)] if full_text else []

    text = raw_bytes.decode("utf-8", errors="ignore").strip()
    return [(1, text)] if text else []


def validate_file_upload(
    filename: str,
    raw_bytes: bytes,
    allowed_extensions: tuple,
    max_size: Optional[int] = None,
) -> None:
    """Validate uploaded file."""
    if not filename.lower().endswith(allowed_extensions):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format. Allowed: {', '.join(allowed_extensions)}",
        )

    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if max_size and len(raw_bytes) > max_size:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {max_size // (1024*1024)} MB",
        )


def build_profile_message(profile: dict[str, Any] | None) -> dict[str, str] | None:
    """Build system message from user profile."""
    if not profile:
        return None

    name = str(profile.get("name") or "").strip()
    age = profile.get("age")
    gender = str(profile.get("gender") or "").strip()
    allergies = str(profile.get("allergies") or "").strip()
    notes = str(profile.get("notes") or "").strip()
    language = str(profile.get("language") or "Simple English").strip()

    lines = ["USER PROFILE CONTEXT:"]
    if name:
        lines.append(f"Name: {name}")
    if age:
        lines.append(f"Age: {age}")
    if gender:
        lines.append(f"Gender: {gender}")
    lines.append(f"Language: {language}")
    if allergies:
        lines.append(f"Allergies / Dietary Preferences: {allergies}")
    if notes:
        lines.append(f"Ongoing Health Notes: {notes}")

    return {
        "role": "system",
        "content": "\n".join(lines),
    }


# ==========================================================
# API ENDPOINTS
# ==========================================================

@app.post("/api/reports/upload")
async def upload_report(
    file: UploadFile = File(...),
    category: str = Form("report"),
) -> dict[str, Any]:
    """Upload and index a medical report/document."""
    filename = file.filename or "uploaded_report.txt"
    
    raw_bytes = await file.read()
    validate_file_upload(filename, raw_bytes, ALLOWED_DOC_EXTENSIONS)

    content_hash = hashlib.sha256(raw_bytes).hexdigest()
    duplicate_of = store.document_hash_exists(content_hash)
    if duplicate_of:
        return {
            "status": "duplicate",
            "fileName": duplicate_of,
            "chunksIndexed": 0,
            "message": f"'{duplicate_of}' is already indexed.",
        }

    try:
        pages = extract_pages_from_upload(filename, raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read file: {exc}") from exc

    if not pages:
        raise HTTPException(
            status_code=400,
            detail="No readable text found in this file (scanned image PDFs need OCR).",
        )

    normalized_category = category.strip().lower()
    active_types = get_active_doc_types()
    doc_type = normalized_category if normalized_category in active_types else "report"
    department = "health" if doc_type in active_types else "general"

    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
    document_id = str(uuid.uuid4())
    current_year = datetime.now().year
    new_items: list[dict[str, Any]] = []

    for page_num, page_text in pages:
        chunks = splitter.split_text(page_text)
        for chunk_idx, chunk_text in enumerate(chunks):
            chunk_id = f"{document_id}_p{page_num}_c{chunk_idx}"
            vector = embed_query(chunk_text)
            new_items.append(
                {
                    "id": chunk_id,
                    "documentId": document_id,
                    "text": chunk_text,
                    "embedding": vector,
                    "metadata": {
                        "fileName": filename,
                        "page": page_num,
                        "chunkIndex": chunk_idx,
                        "department": department,
                        "docType": doc_type,
                        "year": current_year,
                        "contentHash": content_hash,
                    },
                }
            )

    store.upsert_chunks(new_items)

    return {
        "status": "indexed",
        "fileName": filename,
        "docType": doc_type,
        "chunksIndexed": len(new_items),
    }


@app.post("/api/skin/analyze")
async def analyze_skin_photo(
    file: UploadFile = File(...),
    note: str = Form(""),
    language: str = Form("Simple English"),
    conversation_id: str = Form("default"),
) -> dict[str, Any]:
    """Analyze skin photo with vision model or fallback."""
    raw_bytes = await file.read()
    
    validate_file_upload(
        file.filename or "skin_photo.jpg",
        raw_bytes,
        ALLOWED_MEDICAL_EXTENSIONS,
        MAX_IMAGE_BYTES,
    )

    content_type = (file.content_type or "image/jpeg").lower()
    if content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format. Please upload a JPG, PNG, or WEBP photo.",
        )

    groq_client = Groq(api_key=config.GROQ_API_KEY or os.getenv("GROQ_API_KEY"))
    b64_image = base64.b64encode(raw_bytes).decode("utf-8")
    data_url = f"data:{content_type};base64,{b64_image}"

    vision_prompt = (
        f"You are a warm, caring healthcare assistant speaking in {language} "
        "(Roman script if Telugu or Hindi). A patient shared a photo of their skin. "
        "Describe only visible features cautiously (such as redness, bumps, dryness, scaling, or swelling) "
        "without claiming a confirmed diagnosis, prescribing medicine, or inventing unseen findings. "
        "End with ONE short question asking when it started and whether it itches or followed a new soap, food, or product."
    )

    reply = ""
    visual_observations = ""

    # 1. Try Groq Vision Model first
    try:
        vision_model = _resolve_models(groq_client)[1] or VISION_MODEL
        vision_res = groq_client.chat.completions.create(
            model=vision_model,
            temperature=0.25,
            max_tokens=220,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"{vision_prompt}\nPatient note: {note or 'None'}"},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
        )
        reply = (vision_res.choices[0].message.content or "").strip()
        visual_observations = reply
    except Exception as vision_exc:
        # 2. Safe pixel-inspection + chat model fallback
        print(f"[WARNING] Vision model failed, using fallback: {vision_exc}")
        filename_hint = (
            os.path.splitext(file.filename or "")[0]
            .replace("-", " ")
            .replace("_", " ")
            .replace("+", " ")
            .strip()
        )
        visual_observations = inspect_skin_image_visuals(raw_bytes, filename_hint)
        model_name = getattr(config, "GROQ_CHAT_MODEL", "openai/gpt-oss-20b")
        extra_kwargs: dict[str, Any] = {}
        if model_name.startswith("openai/gpt-oss"):
            extra_kwargs["reasoning_effort"] = "low"

        try:
            fallback_res = groq_client.chat.completions.create(
                model=model_name,
                temperature=0.3,
                max_tokens=200,
                messages=[
                    {"role": "system", "content": vision_prompt},
                    {
                        "role": "user",
                        "content": f"Visible image observations: {visual_observations}\nPatient note: {note or 'None'}",
                    },
                ],
                **extra_kwargs,
            )
            reply = (fallback_res.choices[0].message.content or "").strip()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Skin image analysis error: {exc}") from exc

    photo_summary = f"{visual_observations}. Note: {note}".strip() if note else visual_observations
    cid = conversation_id or "default"

    SESSION_SKIN_PHOTOS[cid] = {
        "summary": photo_summary,
        "reply": reply,
    }
    state = get_or_create_state(cid)
    state.active_topic = "skin"
    state.uploaded_skin_photo = photo_summary

    return {
        "status": "analyzed",
        "conversationId": cid,
        "fileName": file.filename or "skin_photo.jpg",
        "photoContext": photo_summary,
        "reply": reply,
    }


@app.post("/api/medical-records/analyze")
async def analyze_medical_record_endpoint(
    file: UploadFile = File(...),
    record_type: str = Form("health_report"),
    note: str = Form(""),
    language: str = Form("Simple English"),
    conversation_id: str = Form("default"),
) -> dict[str, Any]:
    """Analyze uploaded medical record (PDF or image)."""
    from backend.chat.medical_records import analyze_medical_upload

    raw_bytes = await file.read()
    validate_file_upload(
        file.filename or "medical_upload",
        raw_bytes,
        ALLOWED_MEDICAL_EXTENSIONS,
    )

    filename = file.filename or "medical_upload"
    content_type = (file.content_type or "").lower()

    result = analyze_medical_upload(
        record_type=record_type,
        filename=filename,
        raw_bytes=raw_bytes,
        content_type=content_type,
        note=note,
        language=language,
    )

    if result.get("is_medical") is False:
        raise HTTPException(status_code=400, detail=result["summary"])

    cid = conversation_id or "default"
    state = get_or_create_state(cid)
    state.uploaded_medical_records.append(result)
    if result.get("items"):
        names = ", ".join(str(i.get("name", "")) for i in result["items"][:5] if i.get("name"))
        if names:
            state.medication_context = f"{result['title']}: {names}"

    reply_parts = [result["summary"]]
    if result.get("items"):
        item_lines = [
            f"- **{i.get('name', 'Item')}**: {i.get('detail', '')} ({i.get('status', '')})"
            for i in result["items"][:8]
            if i.get("name")
        ]
        if item_lines:
            reply_parts.append("\n".join(item_lines))
    if result.get("followup_question"):
        reply_parts.append(result["followup_question"])

    return {
        "status": "analyzed",
        "conversationId": cid,
        "fileName": filename,
        "recordType": result["recordType"],
        "title": result["title"],
        "items": result["items"],
        "reply": "\n".join(p for p in reply_parts if p),
    }


@app.get("/api/medicines/search")
def search_medicines_endpoint(q: str = "", language: str = "Simple English") -> dict[str, Any]:
    """Search medicine uses, precautions, and common side effects."""
    from backend.chat.medical_records import search_medicine_info

    return search_medicine_info(query=q, language=language)


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Detailed health check endpoint."""
    from backend.chat.disease_registry import get_active_categories
    
    return {
        "status": "ok",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "version": "1.0.0",
        "active_categories": [cat.key for cat in get_active_categories()],
        "chroma_connected": store.is_healthy() if hasattr(store, 'is_healthy') else True,
    }


@app.get("/api/categories")
def list_active_categories():
    """List active disease categories for frontend."""
    from backend.chat.disease_registry import get_active_categories

    return {
        "categories": [
            {
                "key": cat.key,
                "label": cat.display_name,
                "docType": cat.doc_type,
                "samplePrompt": f"I have {cat.display_name.lower()} symptoms",
            }
            for cat in get_active_categories()
        ]
    }


@app.post("/api/voice/transcribe-legacy")
async def voice_transcribe(file: UploadFile = File(...)):
    """Transcribe audio to text."""
    from backend.chat.voice import transcribe_audio_bytes

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio recording.")
    text = transcribe_audio_bytes(raw, file.filename or "speech.webm")
    return {"text": text}


@app.post("/api/voice/speak-legacy")
async def voice_speak(payload: dict):
    """Convert text to speech."""
    from fastapi.responses import Response
    from backend.chat.voice import synthesize_speech_mp3

    text = str(payload.get("text") or "").strip()
    language = str(payload.get("language") or "Simple English")
    if not text:
        raise HTTPException(status_code=400, detail="Text is required.")
    mp3_bytes = await synthesize_speech_mp3(text, language)
    return Response(content=mp3_bytes, media_type="audio/mpeg")


# ==========================================================
# WEBSOCKET CHAT ENDPOINT
# ==========================================================

@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket) -> None:
    """WebSocket endpoint for real-time chat."""
    await websocket.accept()
    history: list[dict[str, Any]] = []
    active_conversation_id = str(uuid.uuid4())
    connection_key = f"conn:{uuid.uuid4().hex[:12]}"
    register_session_token(active_conversation_id)
    client_host = websocket.client.host if websocket.client else "unknown"
    
    print(f"[WS CONNECT] Client: {client_host}, Conversation: {active_conversation_id}")

    try:
        while True:
            raw = await websocket.receive_text()
            
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": "Invalid JSON payload",
                }))
                continue

            from backend.chat.account_memory import authenticate_token
            import hashlib

            auth_user_id = authenticate_token(payload.get("authToken"))

            if not auth_user_id:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": "Please sign in to continue.",
                }))
                continue

            msg_type = payload.get("type")
            incoming_cid = str(payload.get("conversationId") or "").strip()

            if not incoming_cid or incoming_cid in ("default", "default_session"):
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": "A unique conversation ID is required.",
                }))
                continue

            scoped_cid = hashlib.sha256(
                json.dumps([str(auth_user_id), incoming_cid]).encode("utf-8")
            ).hexdigest()

            if scoped_cid != active_conversation_id:
                active_conversation_id = scoped_cid
                register_session_token(active_conversation_id)
                history.clear()

            if msg_type == "reset":
                await _handle_reset(websocket, active_conversation_id, history)
                continue

            if msg_type == "photo_context":
                await _handle_photo_context(payload, history, active_conversation_id)
                continue

            if msg_type != "ask":
                continue

            # Process pending skin photo if any
            if active_conversation_id in SESSION_SKIN_PHOTOS:
                await _inject_skin_photo(history, active_conversation_id)

            question = str(payload.get("question") or "").strip()
            if not question:
                continue

            # Prevent duplicate assistant replies when WebSocket reconnects resend the last user turn
            if (
                len(history) >= 2
                and history[-2].get("role") == "user"
                and (history[-2].get("content") or "").strip() == question
                and history[-1].get("role") == "assistant"
                and (history[-1].get("content") or "").strip()
            ):
                await websocket.send_text(json.dumps({"type": "token", "text": history[-1]["content"]}))
                await websocket.send_text(json.dumps({"type": "done"}))
                continue

            import time as _time
            from backend.chat.pipeline import detect_emergency_symptoms
            SESSION_TIMESTAMPS[active_conversation_id] = _time.time()
            expire_stale_sessions()
            if not check_ws_rate_limit(
                active_conversation_id,
                is_emergency=detect_emergency_symptoms(question),
                connection_key=connection_key,
            ):
                await websocket.send_text(json.dumps({
                    "type": "token",
                    "text": "You're sending messages very quickly. Please wait a moment before sending another message.",
                }))
                await websocket.send_text(json.dumps({"type": "done"}))
                continue

            mode = str(payload.get("mode") or "pipeline").strip().lower()
            profile = payload.get("profile")

            # Build session history with profile and authenticated account memory
            session_history = await _build_session_history(history, profile)
            from backend.chat.account_memory import (
                build_account_memory_context,
                authenticate_token,
                get_recovery_preference,
                get_recent_chat_session,
            )
            from backend.chat.recovery_memory import (
                build_previous_consultation_reply,
                is_recovery_greeting,
            )

            if not history and is_recovery_greeting(question):
                recovery_hint = None
                token = payload.get("authToken")

                if await asyncio.to_thread(get_recovery_preference, token):
                    uid = await asyncio.to_thread(authenticate_token, token)

                    if uid:
                        previous = await asyncio.to_thread(
                            get_recent_chat_session,
                            uid,
                            active_conversation_id,
                        )

                        name = str((profile or {}).get("name") or "").strip() if isinstance(profile, dict) else ""

                        recovery_hint = build_previous_consultation_reply(
                            previous, name
                        )
                if recovery_hint:
                    await websocket.send_text(json.dumps({"type": "token", "text": recovery_hint}))
                    await websocket.send_text(json.dumps({"type": "done"}))
                    history.append({"role": "user", "content": question})
                    history.append({"role": "assistant", "content": recovery_hint})
                    continue
            from backend.chat.account_memory import authenticate_token as _auth_tok
            from backend.chat.dialog_state import get_state as _init_d_state
            _early_uid = _auth_tok(payload.get("authToken"))
            _early_prof = str((profile or {}).get("name") or "").strip() if isinstance(profile, dict) else ""
            _display_name = (_early_prof or _early_uid or "").strip()
            if _display_name and _display_name.lower() != "web_guest":
                _first_name = _display_name.split()[0].title()
                _init_d_state(active_conversation_id, name=_first_name)
                session_history.insert(0, {
                    "role": "system",
                    "content": f"Patient name is {_first_name}. Address {_first_name} warmly by their first name naturally in your reply.",
                })
            acct_ctx = build_account_memory_context(payload.get("authToken"))
            if acct_ctx:
                session_history.insert(0, {"role": "system", "content": acct_ctx})

            # Process the question and measure latency (without logging PHI)
            t0 = _time.perf_counter()
            await _process_chat_message(
                websocket=websocket,
                question=question,
                session_history=session_history,
                history=history,
                active_conversation_id=active_conversation_id,
                mode=mode,
                user_name=str((profile or {}).get('name') or '').strip()
                if isinstance(profile, dict) else '',
                user_age=profile.get("age") if isinstance(profile, dict) else None,
            )
            elapsed_ms = (_time.perf_counter() - t0) * 1000.0
            if elapsed_ms > LATENCY_WARN_MS:
                print(f"[LATENCY WARN] pipeline_ms={elapsed_ms:.1f}")

            # Persist unified session turns, token totals, and family-member records in SQLite
            from backend.chat.account_memory import (
                authenticate_token,
                record_user_tokens,
                save_chat_session_turn,
                save_health_record,
            )
            from backend.chat.dialog_state import get_state as _get_d_state
            from backend.chat.human_style import LAST_USAGE

            auth_user_id = authenticate_token(payload.get("authToken"))
            prof_name = str((profile or {}).get("name") or "").strip() if isinstance(profile, dict) else ""
            effective_uid = str(auth_user_id)
            st = get_or_create_state(active_conversation_id)
            dst = _get_d_state(active_conversation_id)
            rel = (
                dst.patient_relation
                if getattr(dst, "patient_relation", "self") != "self"
                else (st.subject_relation or "self")
            ).strip().lower()

            turn_p = int(LAST_USAGE.get("prompt_tokens") or 0)
            turn_c = int(LAST_USAGE.get("completion_tokens") or 0)
            turn_t = int(LAST_USAGE.get("total_tokens") or (turn_p + turn_c))
            if turn_t == 0 and history:
                turn_t = max(1, sum(len(str(m.get("content") or "")) // 4 for m in history[-2:]))
            user_totals = await asyncio.to_thread(record_user_tokens, effective_uid, turn_p, turn_c, turn_t)
            norm_turns = [
                {"role": m.get("role", "user"), "text": str(m.get("content") or "")}
                for m in history[-24:]
                if m.get("role") in ("user", "assistant")
            ]
            from backend.chat.patient_memory import get_patient_session_snapshot

            snapshot = get_patient_session_snapshot(active_conversation_id)

            if snapshot and snapshot["turns"]:
                await asyncio.to_thread(
                    save_chat_session_turn,
                    effective_uid,
                    active_conversation_id,
                    snapshot["topic"],
                    snapshot["facts"],
                    snapshot["turns"],
                    turn_t,
                )
            await websocket.send_text(json.dumps({
                "type": "usage",
                "total_user_tokens": user_totals["total_tokens"],
            }))

            # Automatic health-record writes are disabled until
            # authenticated patient attribution is verified.

    except WebSocketDisconnect:
        print(f"[WS DISCONNECT] Client: {client_host}, Conversation: {active_conversation_id}")
    except Exception as exc:
        print(f"[WS ERROR] {exc}")
        try:
            await websocket.send_text(json.dumps({
                "type": "error",
                "message": "Internal server error. Please try again.",
            }))
        except Exception:
            pass


# ==========================================================
# WEBSOCKET HELPER FUNCTIONS
# ==========================================================
async def _handle_reset(
    websocket: WebSocket,
    conversation_id: str,
    history: list[dict] | None = None,
) -> None:
    """Clear all conversation and patient-specific memory."""

    if history is not None:
        history.clear()

    reset_state(conversation_id)

    from backend.chat.patient_memory import clear_patient_memory
    from backend.chat.patient_history import clear_patient_history

    # Clear text-chat patient memory.
    clear_patient_memory(conversation_id)
    clear_patient_history(conversation_id)

    # Clear cloud-voice patient memory.
    clear_patient_memory(f"fv:{conversation_id}")
    clear_patient_history(f"fv:{conversation_id}")

    SESSION_SKIN_PHOTOS.pop(conversation_id, None)

    new_conversation_id = str(uuid.uuid4())

    await websocket.send_text(json.dumps({
        "type": "reset_done",
        "newConversationId": new_conversation_id,
    }))


async def _handle_photo_context(
    payload: dict, 
    history: list[dict], 
    conversation_id: str
) -> None:
    """Handle skin photo context injection."""
    photo_desc = str(payload.get("summary") or "").strip()
    assistant_ask = str(payload.get("reply") or "").strip()
    
    if photo_desc and not any(
        m.get("content") == f"Uploaded skin photo: {photo_desc}" for m in history
    ):
        history.append({"role": "user", "content": f"Uploaded skin photo: {photo_desc}"})
    
    if assistant_ask and not any(
        m.get("content") == assistant_ask for m in history
    ):
        history.append({"role": "assistant", "content": assistant_ask})
    
    SESSION_SKIN_PHOTOS.pop(conversation_id, None)


async def _inject_skin_photo(history: list[dict], conversation_id: str) -> None:
    """Inject pending skin photo into history."""
    photo_data = SESSION_SKIN_PHOTOS.pop(conversation_id, None)
    if photo_data:
        history.append({"role": "user", "content": f"Uploaded skin photo: {photo_data['summary']}"})
        if photo_data.get("reply"):
            history.append({"role": "assistant", "content": photo_data["reply"]})


async def _build_session_history(
    history: list[dict], 
    profile: Optional[dict]
) -> list[dict]:
    """Build session history with profile message."""
    session_history: list[dict[str, Any]] = []
    profile_msg = build_profile_message(profile)
    if profile_msg:
        session_history.append(profile_msg)
    session_history.extend(history)
    return session_history


async def _process_chat_message(
    websocket: WebSocket,
    question: str,
    session_history: list[dict],
    history: list[dict],
    active_conversation_id: str,
    mode: str,
    user_name: str = '',
    user_age=None,
) -> None:
    """Process a chat message through agent or pipeline."""
    assistant_reply_parts: list[str] = []
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    log_status = "success"
    start_time = time.perf_counter()

    try:
        if mode != "agent":
            from backend.chat.dialog_state import get_state
            from backend.chat.guardrails import BLOCKED_MESSAGES, run_guardrails
            from backend.chat.human_style import chat_reply, simplify_reply
            from backend.family_voice.cloud_voice import clean_conversational_voice
            from backend.chat.pipeline import detect_emergency_symptoms
            from backend.chat.unified_flow import run_unified_turn
            from backend.family_voice.safety import EMERGENCY_SCRIPT as EMERGENCY_REPLY

            from backend.chat.unified_safety import evaluate_unified_safety
            from backend.chat.conversation_state import get_or_create_state

            consultation = get_or_create_state(active_conversation_id)

            from backend.chat.patient_memory import select_patient_state
            from backend.chat.patient_identity import patient_response_instruction
            from backend.chat.patient_history import (
                get_patient_history,
                append_patient_turn,
            )

            safety = await asyncio.to_thread(
                evaluate_unified_safety,
                question,
                history=session_history,
                pending_slot=consultation.pending_slot,
                state_conditions=consultation.conditions,
                check_scope=False,
            )

            gr_res = run_guardrails(question, history=session_history) if safety.allowed else safety

            if not safety.allowed:
                answer = safety.reply_text

                if safety.is_emergency:
                    try:
                        from backend.chat.patient_memory import remember_emergency_fever
                        remember_emergency_fever(
                            active_conversation_id,
                            question,
                            answer,
                            name=user_name,
                        )
                    except Exception:
                        pass
            elif detect_emergency_symptoms(question):
                answer = EMERGENCY_REPLY
            elif not gr_res.allowed and gr_res.category in {"self_harm", "emergency", "prescription", "medication_safety"}:
                answer = BLOCKED_MESSAGES[gr_res.category]
            else:
                identity, dialog = select_patient_state(
                    active_conversation_id, question, name=user_name
                )

                selected_patient = identity.patient

                if dialog is not None and selected_patient == "self":
                    try:
                        age = int(str(user_age).strip())

                        if 0 <= age <= 120:
                            dialog.profile_age = age
                    except (ValueError, TypeError):
                        pass
                clinical_history = (
                    list(get_patient_history(
                        active_conversation_id, selected_patient
                    ))
                    if dialog is not None
                    else []
                )
                if dialog is None:
                    answer = "To avoid mixing medical details, who are we discussing right now?"
                else:
                    cleaned_q = (
                        question.replace("yestraday", "yesterday")
                        .replace("Yestraday", "Yesterday")
                        .replace("ahave", "have")
                        .replace("headche", "headache")
                        .replace("Headche", "Headache")
                        .replace("remedi", "remedy")
                        .replace("Remedi", "Remedy")
                        .replace("do you my name", "do you know my name")
                        .replace("Do you my name", "Do you know my name")
                    )
                    uf = run_unified_turn(cleaned_q, dialog, history=clinical_history)
                    if not uf.in_scope:
                        name_bit = f" {dialog.name}" if dialog.name else ""
                        answer = f"I'm here to help with your health, symptoms, food, or home remedies{name_bit}. How are you feeling right now?"
                    elif uf.direct_reply:
                        answer = uf.direct_reply
                    else:
                        try:
                            from backend.chat.shared_rag import retrieve_health_context_async

                            rag_ctx = await retrieve_health_context_async(
                                uf.norm_text,
                                uf.topic or dialog.topic,
                            )

                            answer = await asyncio.wait_for(
                                chat_reply(
                                    clinical_history,
                                    uf.norm_text,
                                    rag_context=rag_ctx,
                                    memory="",
                                    extra_notes=uf.dialog_notes + chr(10) + patient_response_instruction(selected_patient),
                                    voice=True,
                                    fallback_q=dialog.next_question or "",
                                    short=(not bool(uf.llm_hint)),
                                ),
                                timeout=12,
                            )
                            answer = clean_conversational_voice(answer, dialog.facts) if uf.llm_hint else simplify_reply(answer, voice=True)
                        except Exception:
                            answer = (
                                "I'm having trouble preparing a reliable response right now. "
                                "Please try again. If your symptoms are severe or worsening, "
                                "seek medical attention."
                            )
            if (
                safety.allowed
                and "dialog" in locals()
                and dialog is not None
                and selected_patient
                and answer
            ):
                append_patient_turn(
                    active_conversation_id,
                    selected_patient,
                    question,
                    answer,
                )

            assistant_reply_parts.append(answer)
            await websocket.send_text(json.dumps({"type": "token", "text": answer}))
            await websocket.send_text(json.dumps({"type": "done"}))
            await asyncio.sleep(0)
        else:
            event_stream = run_agent(question, session_history, conversation_id=active_conversation_id)

            for event in event_stream:
                event_type = event.get("type")

                if event_type == "token":
                    assistant_reply_parts.append(str(event.get("text", "")))
                elif event_type == "blocked":
                    log_status = f"blocked:{event.get('category', 'guardrail')}"
                    assistant_reply_parts.append(str(event.get("message", "")))
                elif event_type == "usage":
                    input_tokens = event.get("input_tokens")
                    output_tokens = event.get("output_tokens")
                    continue

                # Send event to client
                await websocket.send_text(json.dumps(event))
                await asyncio.sleep(0)  # Yield control

        # Update history
        history.append({"role": "user", "content": question})
        full_reply = "".join(assistant_reply_parts).strip()
        if full_reply:
            history.append({"role": "assistant", "content": full_reply})

        # Log interaction
        elapsed = time.perf_counter() - start_time
        await asyncio.to_thread(
            log_chat_interaction,
            question=question,
            answer=full_reply,
            response_time=elapsed,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=config.CHAT_MODEL_NAME,
            status=log_status,
            conversation_id=active_conversation_id,
        )

    except Exception as exc:
        import traceback; traceback.print_exc()
        elapsed = time.perf_counter() - start_time
        err_msg = f"Something went wrong: {exc}"
        print(f"[CHAT ERROR] {exc}")
        await asyncio.to_thread(
            log_chat_interaction,
            question=question,
            answer=err_msg,
            response_time=elapsed,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=config.CHAT_MODEL_NAME,
            status="error",
            conversation_id=active_conversation_id,
        )
        await websocket.send_text(
            json.dumps({
                "type": "error",
                "message": err_msg,
            })
        )


# ==========================================================
# FRONTEND SERVING (Production)
# ==========================================================

FRONTEND_DIST = Path(__file__).resolve().parent.parent / "web" / "dist" / "web" / "browser"
if not FRONTEND_DIST.exists():
    FRONTEND_DIST = Path(__file__).resolve().parent.parent / "web" / "dist" / "web"

if FRONTEND_DIST.exists():
    if (FRONTEND_DIST / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

    @app.get("/{full_path:path}")
    async def serve_angular_spa(full_path: str, request: Request):
        # Skip API routes
        if full_path.startswith(("api/", "ws/", "health", "docs", "openapi.json", "redoc")):
            raise HTTPException(status_code=404, detail="Not found")
        
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))


# ==========================================================
# STARTUP VERIFICATION
# ==========================================================

@app.on_event("startup")

def verify_active_report_categories() -> None:
    from backend.chat.disease_registry import get_active_doc_types
    from backend.chat.metadata_search import metadata_search
    from backend.models import MetadataFilters

    try:
        from backend.chat.dialog_state import register_doc_topics
        reports_dir = Path(__file__).resolve().parent / "ingestion" / "health-reports"
        docx_files = sorted(reports_dir.glob("*.docx")) if reports_dir.exists() else []
        register_doc_topics(list(get_active_doc_types()) + [f.name for f in docx_files])

        if os.getenv("LOW_MEMORY_MODE", "0") != "1" and docx_files:
            from backend.ingestion.ingest import ingest_file
            doc_type_map = {
                "cough": "cold_cough",
                "diabetes": "diabetes",
                "eye": "eye",
                "fever": "fever",
                "gastric": "stomach",
                "headache": "headache",
                "skin": "skin",
            }
            for f in docx_files:
                low = f.name.lower()
                dtype = next((v for k, v in doc_type_map.items() if k in low), "report")
                ingest_file(str(f), department="health", doc_type=dtype, year=2026)
    except Exception as exc:
        print(f"[WARN] startup report registration/ingest skipped: {exc}")

    for doc_type in get_active_doc_types():
        result = metadata_search(MetadataFilters(department="health", docType=doc_type))
        # Extract documents list from SearchResult (new) or use directly (old)
        chunks = result.documents if hasattr(result, 'documents') else result
        if not chunks:
            print(f"[WARNING] Active category '{doc_type}' has 0 indexed chunks in ChromaDB.")
        else:
            print(f"[OK] Active category '{doc_type}' verified in ChromaDB ({len(chunks)} chunks).")
@app.get("/api/categories")
def list_active_categories():
    """List active disease categories for frontend."""
    from backend.chat.disease_registry import get_active_categories

    return {
        "categories": [
            {
                "key": cat.key,
                "label": cat.display_name,
                "docType": cat.doc_type,
                "samplePrompt": f"I have {cat.display_name.lower()} symptoms",
            }
            for cat in get_active_categories()
        ]
    }


@app.post("/api/voice/transcribe-legacy")
async def voice_transcribe(file: UploadFile = File(...)):
    """Transcribe audio to text."""
    from backend.chat.voice import transcribe_audio_bytes

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio recording.")
    text = transcribe_audio_bytes(raw, file.filename or "speech.webm")
    return {"text": text}


@app.post("/api/voice/speak-legacy")
async def voice_speak(payload: dict):
    """Convert text to speech."""
    from fastapi.responses import Response
    from backend.chat.voice import synthesize_speech_mp3

    text = str(payload.get("text") or "").strip()
    language = str(payload.get("language") or "Simple English")
    if not text:
        raise HTTPException(status_code=400, detail="Text is required.")
    mp3_bytes = await synthesize_speech_mp3(text, language)
    return Response(content=mp3_bytes, media_type="audio/mpeg")


# ==========================================================
# STARTUP - Load dotenv FIRST
# ==========================================================


# ==========================================================
# FRONTEND SPA STATIC SERVING (Angular Production Build)
# ==========================================================
_SPA_DIST = Path("web/dist/web/browser")
if _SPA_DIST.exists():
    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        if full_path.startswith(("api/", "ws", "docs", "openapi.json")):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = _SPA_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(_SPA_DIST / "index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=False)

@app.on_event("startup")
async def _prewarm_rag():
    try:
        from backend.store.chroma_store import get_store
        store = get_store()
        store.query("fever hydration", top_k=1)
        print("[OK] Pre-warmed ChromaStore and FastEmbed on startup")
    except Exception as exc:
        print(f"[WARN] Startup pre-warm skipped: {exc}")

@app.post("/api/voice/transcribe")
async def transcribe_voice_groq(file: UploadFile = File(...)):
    import os, tempfile
    from groq import Groq
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY not configured")
    suffix = os.path.splitext(file.filename or "speech.webm")[1] or ".webm"
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty audio recording")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        client = Groq(api_key=api_key)
        with open(tmp_path, "rb") as audio_file:
            res = client.audio.transcriptions.create(
                file=(os.path.basename(tmp_path), audio_file.read()),
                model="whisper-large-v3-turbo",
            )
        return {"text": getattr(res, "text", "").strip()}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Transcription failed: {exc}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

@app.get("/api/voice/options")
async def list_voice_options():
    from backend.chat.voice_live import VOICE_PROFILES
    return {"voices": list(VOICE_PROFILES.values())}


@app.post("/api/voice/speak")
async def speak_voice_mp3(payload: dict):
    import io, re
    from fastapi.responses import StreamingResponse
    from backend.chat.voice_live import get_voice_profile

    raw_text = str(payload.get("text") or "")
    clean_text = re.sub(r"```[\s\S]*?```", " ", raw_text)
    clean_text = re.sub(r"[#*_`>~|\[\]]", " ", clean_text)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="No text provided")

    voice_id = payload.get("voice_id")
    profile = get_voice_profile(str(voice_id) if voice_id else None)
    lang_raw = str(payload.get("language") or "").lower()
    has_telugu = "telugu" in lang_raw or bool(re.search(r"[\u0C00-\u0C7F]", clean_text))

    edge_voice = profile["edge_voice"]
    if has_telugu and not edge_voice.startswith("te-IN"):
        edge_voice = "te-IN-ShrutiNeural"

    tone = str(payload.get("tone") or "").lower()
    rate = profile.get("rate", "+0%")
    if tone in ("empathetic", "calm", "reassuring") and rate == "+0%":
        rate = "-6%"
    elif tone == "serious":
        rate = "-4%"

    try:
        import edge_tts
        buf = io.BytesIO()
        communicate = edge_tts.Communicate(clean_text[:1500], voice=edge_voice, rate=rate)
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        if buf.tell() > 0:
            buf.seek(0)
            return StreamingResponse(buf, media_type="audio/mpeg")
    except Exception:
        pass

    from gtts import gTTS

    lang = "te" if has_telugu else "en"
    buf = io.BytesIO()
    tts = gTTS(text=clean_text[:1500], lang=lang, slow=False)
    tts.write_to_fp(buf)
    buf.seek(0)
    return StreamingResponse(buf, media_type="audio/mpeg")


@app.websocket("/ws/voice-live")
async def websocket_voice_live(websocket: WebSocket) -> None:
    """Real-time Gemini Multimodal Live API WebSocket proxy (binary PCM16 + JSON compatible)."""
    import asyncio
    import base64
    import os

    await websocket.accept()
    try:
        import websockets
        from backend.chat.account_memory import (
            authenticate_token,
            build_account_memory_context,
            get_user_voice_preference,
        )
        from backend.chat.guardrails import _check_emergency_patterns
        from backend.chat.voice_live import (
            build_live_setup_message,
            execute_carepulse_tool,
            get_gemini_live_ws_url,
        )
    except Exception:
        try:
            await websocket.send_text(json.dumps({"type": "fallback", "reason": "Voice Live unavailable"}))
            await websocket.close()
        except Exception:
            pass
        return

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        await websocket.send_text(json.dumps({"type": "fallback", "reason": "GEMINI_API_KEY not configured"}))
        await websocket.close()
        return

    history: list[dict[str, Any]] = []
    conversation_id = str(websocket.query_params.get("conversationId") or uuid.uuid4())
    auth_token = (websocket.query_params.get("token") or "").strip() or None
    voice_id: str | None = (websocket.query_params.get("voiceId") or "").strip() or None
    user_id: str | None = authenticate_token(auth_token) if auth_token else None
    if user_id and not voice_id:
        voice_id = get_user_voice_preference(user_id, default="sol")
    memory_context = build_account_memory_context(auth_token) if auth_token else None

    try:
        async with websockets.connect(get_gemini_live_ws_url(api_key), max_size=None) as gemini_ws:
            await gemini_ws.send(
                json.dumps(build_live_setup_message(voice_id=voice_id, memory_context=memory_context))
            )

            async def client_to_gemini() -> None:
                while True:
                    msg = await websocket.receive()
                    if msg.get("type") == "websocket.disconnect":
                        break
                    raw_bytes = msg.get("bytes")
                    if raw_bytes:
                        b64_audio = base64.b64encode(raw_bytes).decode("ascii")
                        await gemini_ws.send(json.dumps({
                            "realtimeInput": {
                                "mediaChunks": [{"mimeType": "audio/pcm;rate=16000", "data": b64_audio}]
                            }
                        }))
                        continue
                    raw_text = msg.get("text")
                    if raw_text:
                        data = json.loads(raw_text)
                        mtype = data.get("type")
                        if mtype == "audio" and data.get("data"):
                            await gemini_ws.send(json.dumps({
                                "realtimeInput": {
                                    "mediaChunks": [{"mimeType": "audio/pcm;rate=16000", "data": data["data"]}]
                                }
                            }))
                        elif mtype == "mic_off":
                            await gemini_ws.send(json.dumps({
                                "realtimeInput": {"audioStreamEnd": True}
                            }))
                        elif mtype == "stop":
                            break

            async def gemini_to_client() -> None:
                async for raw in gemini_ws:
                    data = json.loads(raw)
                    if "toolCall" in data:
                        for call in data["toolCall"].get("functionCalls", []):
                            if call.get("name") == "carepulse_medical_answer":
                                q = str(call.get("args", {}).get("question") or "")
                                answer = await asyncio.to_thread(
                                    execute_carepulse_tool,
                                    q,
                                    history,
                                    conversation_id,
                                    user_id,
                                    auth_token,
                                )
                                await gemini_ws.send(json.dumps({
                                    "toolResponse": {
                                        "functionResponses": [{
                                            "id": call.get("id"),
                                            "name": "carepulse_medical_answer",
                                            "response": {"result": answer},
                                        }]
                                    }
                                }))
                        continue

                    sc = data.get("serverContent") or {}
                    if sc.get("interrupted"):
                        await websocket.send_text(json.dumps({"type": "interrupted"}))

                    in_tx = sc.get("inputTranscription") or {}
                    if in_tx.get("text"):
                        utext = str(in_tx["text"])
                        await websocket.send_text(json.dumps({"type": "user_text", "text": utext}))
                        if _check_emergency_patterns(utext):
                            await websocket.send_text(json.dumps({"type": "safety", "level": "emergency"}))

                    out_tx = sc.get("outputTranscription") or {}
                    if out_tx.get("text"):
                        await websocket.send_text(json.dumps({"type": "ai_text", "text": str(out_tx["text"])}))

                    for part in sc.get("modelTurn", {}).get("parts", []):
                        inline = part.get("inlineData")
                        if inline and inline.get("data"):
                            pcm_bytes = base64.b64decode(inline["data"])
                            await websocket.send_bytes(pcm_bytes)

                    if sc.get("turnComplete"):
                        await websocket.send_text(json.dumps({"type": "turn_complete"}))

            t_up = asyncio.create_task(client_to_gemini())
            t_down = asyncio.create_task(gemini_to_client())
            done, pending = await asyncio.wait({t_up, t_down}, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
    except Exception as exc:
        try:
            await websocket.send_text(json.dumps({"type": "fallback", "reason": str(exc)[:180]}))
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass

@app.get("/api/account/voice-preference")
async def get_account_voice_preference(request: Request):
    from backend.chat.account_memory import get_user_voice_preference

    token = request.headers.get("authorization", "").replace("Bearer ", "").strip()
    user = get_authenticated_user(token)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")
    uid = str(user.get("id") or user.get("user_id") or "")
    return {"voice_id": get_user_voice_preference(uid)}


@app.post("/api/account/voice-preference")
async def set_account_voice_preference(payload: dict, request: Request):
    from backend.chat.account_memory import set_user_voice_preference
    from backend.chat.voice_live import VOICE_PROFILES

    token = request.headers.get("authorization", "").replace("Bearer ", "").strip()
    user = get_authenticated_user(token)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")
    voice_id = str(payload.get("voice_id") or "").strip()
    if voice_id not in VOICE_PROFILES:
        raise HTTPException(status_code=400, detail="Invalid voice_id")
    uid = str(user.get("id") or user.get("user_id") or "")
    set_user_voice_preference(uid, voice_id)
    return {"voice_id": voice_id, "saved": True}
