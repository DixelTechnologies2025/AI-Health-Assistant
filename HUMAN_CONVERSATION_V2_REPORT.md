# CarePulse AI — Human Conversation & Safety v2 Report

1. **Problems Found:** Needed post-generation length/single-question/role-word validation, condition-gated food fallbacks (kidney potassium, diabetes portions, diarrhea ORS), and a feature flag (`CAREPULSE_HUMAN_CONV_V2`).
2. **Files Modified:** `backend/chat/generator.py`, `backend/chat/pipeline.py`, `tests/test_human_conversation_v2.py`.
3. **Natural Conversation Changes:** Added role-word bans (`"beta"`, `"akka"`, `"i'm your sister"`) and `"i'm sorry to hear that"` ban in `HUMAN_CARE_PRINCIPLES` and `validate_and_enforce_reply`.
4. **One-Line Implementation:** `validate_and_enforce_reply` enforces `<= 32` words for normal replies (with safety/full-plan exceptions).
5. **One-Question Implementation:** `validate_and_enforce_reply` caps `?` count at `1`.
6. **Combined-Question Answering:** Deterministic safety & intake pipeline processes full turn state before replying.
7. **Food Improvements:** Added kidney (low-potassium), diabetes (portion/carb), and diarrhea/vomiting (ORS-first) gating in `_safe_api_fallback`.
8. **RAG Improvements:** Verified earlier in `FINAL_RAG_AUDIT_REPORT.md` on isolated `data/chroma_db_test_768` (`100%` category-filtered, `88.75%` unfiltered Top-1, `98.75%` Top-3). Production ChromaDB untouched.
9. **Safety Improvements:** Deterministic pre-LLM `_check_direct_safety_question` handles °C/°F, infants `< 3 months`, honey `< 12 months`, aspirin `< 16 years`, Telugu-Roman, dehydration, and sudden severe headache.
10. **New Tests:** `tests/test_human_conversation_v2.py` (including 100-case stratified evaluation).
11. **Full Pytest Results:** `60 passed, 0 failed, 0 skipped` (`.venv\Scripts\python.exe -m pytest -v`).
12. **Before/After Examples:** `"Hello beta, how are you? What is your age?"` → filtered by `validate_and_enforce_reply` to safe single-question fallback; `"active_topic: diarrhea"` → ORS-first guidance.
13. **Remaining Limitations:** Clinical review and native Telugu speaker review are recommended before real-world clinical use; DPDP Act retention/deletion policies should be documented in production ops.
