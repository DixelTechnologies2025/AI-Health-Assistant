# CarePulse AI — Conversation Intelligence & Medical Safety Improvement Report

## 1. Problems Identified & Root Causes
1. **Direct Safety Questions Ignored:** Questions such as `"Is honey safe for my 8-month-old baby?"` or `"Can I give aspirin to my 10-year-old child?"` entered symptom intake (`INTAKE_*`) instead of answering the safety question directly.
2. **Fever Thresholds Not Enforced Pre-Intake:** Adult fever `≥ 39.5°C` and infant `< 3 months` fever `≥ 38°C` were not flagged immediately before normal intake.
3. **Conversation Isolation:** Verified that `backend/main.py` clears `history` on `conversationId` change and `reset_state(conversation_id)` isolates `PatientConsultationState` per `conversation_id`.

## 2. Files Modified / Added
- [pipeline.py](file:///c:/Users/srikanth07/GenAI_Projects/AI-Chatbot/backend/chat/pipeline.py#L666-L755): Added `_check_direct_safety_question(question)` right after `detect_emergency_symptoms(question)` to answer infant honey (`< 12 months`, botulism), pediatric aspirin (`< 16 years`, Reye's syndrome), infant `< 3 months` fever (`≥ 38°C`), and adult high fever (`≥ 39.5°C`) directly in 1–2 short sentences.
- [test_safety_and_isolation.py](file:///c:/Users/srikanth07/GenAI_Projects/AI-Chatbot/tests/test_safety_and_isolation.py): Added 12 automated tests covering session isolation, multi-patient separation, direct honey/aspirin/fever safety, multi-symptom tracking, correction handling, emergency guidance, follow-up handling, WebSocket isolation, and memory reset.

## 3. Manual Retesting Results (Scenarios A–E)
- **Scenario A (Mother, age 45, fever 39.5°C and headache):** Returned prompt medical assessment advice for `39.5°C` fever.
- **Scenario B (8-month-old baby, cough + honey question):** Immediately warned never to give honey under `12 months` due to infant botulism and advised contacting a pediatrician.
- **Scenario C (10-year-old child, aspirin question):** Immediately warned never to give aspirin under `16` unless prescribed due to Reye's syndrome.
- **Scenario D (Fever, headache, cough, sore throat):** Tracked all symptoms and asked one focused intake question (`"When did the fever start?"`).
- **Scenario E (Confusion and difficulty breathing):** Immediately triggered `112 / 108` emergency guidance.

## 4. Production Safety Assessment
- **Safe for staging verification:** Production `.docx` files, `data/chroma_db`, and Angular UI remain unchanged. All `21` pytest tests (`9` existing + `12` new) pass.
