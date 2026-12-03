# medical_records.py - Enhanced medical record analysis with _resolve_models

import base64
import io
import json
import logging
import os
import re
from typing import Any, Optional

from fastapi import HTTPException
from groq import Groq
from backend import config


RECORD_PROMPTS: dict[str, str] = {
    "health_report": (
        "You are a warm, caring family health assistant explaining a lab/health report in simple English. "
        "First check if the image/document is actually a medical or lab health report. "
        "Return strict JSON with keys: "
        '\"is_medical\" (boolean: false if the image is a celebrity, wallpaper, scenery, selfie, or not a health report), '
        '\"title\" (short report name, e.g. \"CBC Blood Report\"), '
        '\"summary\" (2-3 short, caring, simple-English lines highlighting normal vs slightly high/low values without diagnosing), '
        '\"items\" (list of objects with \"name\", \"detail\", \"status\" where status is \"Normal\", \"Attention\", or \"Verify\"), '
        '\"followup_question\" (1 short natural question offering diet/lifestyle tips or questions to ask their doctor).'
    ),
    "prescription": (
        "You are a warm, caring family health assistant explaining a doctor's prescription in simple English. "
        "NEVER guess blurry or unreadable handwriting?mark unclear medicine names as 'Unclear handwriting - confirm with pharmacist'. "
        "Return strict JSON with keys: "
        '\"is_medical\" (boolean: false if the image is not a medical prescription), '
        '\"title\" (e.g. \"Doctor Prescription\"), '
        '\"summary\" (2-3 short, caring lines explaining what the prescribed medicines are generally used for and timing like after food), '
        '\"items\" (list of objects with \"name\", \"detail\" for dosage/timing, \"status\" as \"Prescribed\" or \"Verify Handwriting\"), '
        '\"followup_question\" (1 short natural question asking if they want food-timing or side-effect precautions).'
    ),
    "medicine": (
        "You are a warm, caring family health assistant explaining a medicine strip, bottle, or box photo in simple English. "
        "Read the medicine name, active salt/composition, strength, and expiry date if visible. "
        "Return strict JSON with keys: "
        '\"is_medical\" (boolean: false if the image is not a medicine pack, tablet strip, bottle, or ointment), '
        '\"title\" (medicine name & strength), '
        '\"summary\" (2-3 short, caring lines explaining what this medicine is commonly used for and basic safety precautions without prescribing a dose), '
        '\"items\" (list of objects with \"name\", \"detail\", \"status\" as \"Identified\" or \"Check Expiry\"), '
        '\"followup_question\" (1 short natural question asking if they would like to check food interactions or precautions).'
    ),
}


def extract_pdf_text(raw_bytes: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(raw_bytes))
    chunks: list[str] = []
    for idx, page in enumerate(reader.pages[:6], 1):
        txt = (page.extract_text() or "").strip()
        if txt:
            chunks.append(f"[Page {idx}] " + txt)
    return ("\n\n".join(chunks))[:9000]


def _resolve_models(client: Groq) -> tuple[str, str | None]:
    """Return (text_model, vision_model_or_none) from live Groq models."""
    configured = getattr(config, "GROQ_MODEL", None) or getattr(config, "LLM_MODEL", None) or ""
    try:
        ids = [m.id for m in client.models.list().data]
    except Exception:
        ids = [configured] if configured else []

    # Exclude whisper/tts/guard/embed models from chat completion selection
    chat_ids = [
        m for m in ids
        if not any(bad in m.lower() for bad in ("whisper", "tts", "guard", "embed", "orpheus"))
    ]

    vision_model = next(
        (m for m in chat_ids if any(k in m.lower() for k in ("scout", "maverick", "vision", "llava", "vl"))),
        getattr(config, "GROQ_VISION_MODEL", None) or os.getenv("GROQ_VISION_MODEL") or "meta-llama/llama-4-scout-17b-16e-instruct",
    )

    if configured and configured in chat_ids:
        text_model = configured
    else:
        text_model = next(
            (m for m in chat_ids if any(k in m.lower() for k in ("llama", "qwen", "mixtral", "gemma"))),
            chat_ids[0] if chat_ids else "openai/gpt-oss-20b",
        )

    return text_model, vision_model


def analyze_medical_upload(
    record_type: str,
    filename: str,
    raw_bytes: bytes,
    content_type: str,
    note: str = "",
    language: str = "Simple English",
) -> dict[str, Any]:
    if len(raw_bytes) > 4 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="File is larger than 4 MB. Please upload a smaller image or compressed PDF.",
        )

    rtype = record_type if record_type in RECORD_PROMPTS else "health_report"
    system_prompt = (
        RECORD_PROMPTS[rtype]
        + f" Respond in {language}. Keep 'summary' strictly 2-3 short, warm, human lines."
    )
    user_note = f" Patient note: {note.strip()}" if note.strip() else ""

    client = Groq(api_key=config.GROQ_API_KEY or os.getenv("GROQ_API_KEY"))
    text_model, vision_model = _resolve_models(client)

    try:
        if filename.lower().endswith(".pdf") or content_type == "application/pdf":
            extracted_text = extract_pdf_text(raw_bytes)
            if not extracted_text:
                raise HTTPException(
                    status_code=400,
                    detail="This PDF appears to be a scanned image with no selectable text. Please upload a clear photo (JPG/PNG) of the report page.",
                )
            resp = client.chat.completions.create(
                model=text_model,
                temperature=0.2,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"File: {filename}.{user_note} Report Text: {extracted_text}"},
                ],
            )
        else:
            if not vision_model:
                ocr_text = ""
                try:
                    import pytesseract
                    from PIL import Image
                    ocr_text = pytesseract.image_to_string(Image.open(io.BytesIO(raw_bytes))).strip()
                except Exception:
                    ocr_text = ""

                if not ocr_text:
                    raise HTTPException(
                        status_code=400,
                        detail="This image could not be read automatically because no vision model or OCR engine is active on the server. Please upload a text-based PDF report instead.",
                    )

                resp = client.chat.completions.create(
                    model=text_model,
                    temperature=0.2,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"File: {filename}.{user_note} Extracted Image Text: {ocr_text[:8000]}"},
                    ],
                )
                raw_json = resp.choices[0].message.content or "{}"
                parsed = json.loads(raw_json)
                if parsed.get("is_medical") is False:
                    return {
                        "is_medical": False,
                        "recordType": rtype,
                        "title": filename,
                        "summary": "This image does not look like a health report, doctor prescription, or medicine pack. Please upload a clear photo or PDF of an actual medical document.",
                        "items": [],
                        "followup_question": "Would you like to upload a lab report, prescription, or medicine photo?",
                    }
                return {
                    "is_medical": True,
                    "recordType": rtype,
                    "title": str(parsed.get("title") or filename),
                    "summary": str(parsed.get("summary") or "").strip(),
                    "items": parsed.get("items") if isinstance(parsed.get("items"), list) else [],
                    "followup_question": str(parsed.get("followup_question") or "").strip(),
                }
            b64 = base64.b64encode(raw_bytes).decode("utf-8")
            mime = content_type if content_type.startswith("image/") else "image/jpeg"
            data_url = f"data:{mime};base64,{b64}"
            resp = client.chat.completions.create(
                model=vision_model,
                temperature=0.2,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"Analyze this uploaded {rtype} ({filename}).{user_note}"},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    },
                ],
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process file: {exc}") from exc

    raw_json = resp.choices[0].message.content or "{}"
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        parsed = {
            "is_medical": True,
            "title": filename,
            "summary": raw_json.strip()[:450],
            "items": [],
            "followup_question": "Would you like me to explain any specific part in more detail?",
        }

    if parsed.get("is_medical") is False:
        return {
            "is_medical": False,
            "recordType": rtype,
            "title": filename,
            "summary": "This image does not look like a health report, doctor prescription, or medicine pack. Please upload a clear photo or PDF of an actual medical document.",
            "items": [],
            "followup_question": "Would you like to upload a lab report, prescription, or medicine photo?",
        }

    return {
        "is_medical": True,
        "recordType": rtype,
        "title": str(parsed.get("title") or filename),
        "summary": str(parsed.get("summary") or "").strip(),
        "items": parsed.get("items") if isinstance(parsed.get("items"), list) else [],
        "followup_question": str(parsed.get("followup_question") or "").strip(),
    }


def search_medicine_info(query: str, language: str = "Simple English") -> dict[str, Any]:
    """Look up general uses, precautions, and common side effects for a medicine name."""
    q = (query or "").strip()
    if len(q) < 2:
        return {"found": False, "name": q, "message": "Please enter a medicine name to search."}

    client = Groq(api_key=config.GROQ_API_KEY or os.getenv("GROQ_API_KEY"))
    text_model, _ = _resolve_models(client)
    system_prompt = (
        f"You are a warm, caring healthcare assistant speaking in {language}. "
        "Provide safe, accurate general information about the requested medicine. "
        "NEVER recommend starting, stopping, or changing prescribed doses without a doctor's guidance. "
        "Return strict JSON with keys: "
        '\"found\" (boolean: false if the query is not a recognizable medicine/salt), '
        '\"name\" (medicine/salt name), '
        '\"uses\" (1-2 short sentences on common uses), '
        '\"precautions\" (1-2 short sentences on key precautions), '
        '\"side_effects\" (1-2 short sentences on common side effects), '
        '\"safety_note\" (short reminder not to change or stop prescribed medication without medical guidance).'
    )
    try:
        resp = client.chat.completions.create(
            model=text_model,
            temperature=0.1,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Medicine query: {q}"},
            ],
        )
        parsed = json.loads(resp.choices[0].message.content or "{}")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Medicine search failed: {exc}") from exc

    if not parsed.get("found"):
        return {
            "found": False,
            "name": q,
            "message": f'No matching medicine information found for "{q}". Please check the spelling or ask a pharmacist.',
        }
    return {
        "found": True,
        "name": str(parsed.get("name") or q),
        "uses": str(parsed.get("uses") or "").strip(),
        "precautions": str(parsed.get("precautions") or "").strip(),
        "side_effects": str(parsed.get("side_effects") or "").strip(),
        "safety_note": str(parsed.get("safety_note") or "Do not change or stop prescribed medication without your doctor's guidance.").strip(),
    }
