# CarePulse AI — Final RAG Audit Report

- **Execution Date:** 2026-12-04
- **Production Database (read-only, untouched):** `data/chroma_db` (collection: `health_reports`, `390` chunks)
- **Corrected Staging Database:** `data/chroma_db_test_768` (collection: `health_reports_test_768`, `24` chunks, `0` duplicates)
- **Experimental Staging Database:** `data/chroma_db_exp_768` (collection: `health_reports_exp_768`, `24` chunks)
- **Embedding Model & Dimensions:** `OllamaEmbeddings(model="nomic-embed-text")`, `768` dimensions

## 1. Retrieval Results (80 Questions)
| Category | Production Top-1 / Top-3 | Staging Top-1 / Top-3 | Staging Filtered | Experimental Top-1 / Top-3 |
| :--- | :--- | :--- | :--- | :--- |
| **Fever** | `13/20` (`65%`) / `19/20` (`95%`) | `15/20` (`75%`) / `19/20` (`95%`) | `20/20` (`100%`) | `19/20` (`95%`) / `20/20` (`100%`) |
| **Headache** | `20/20` (`100%`) / `20/20` (`100%`) | `20/20` (`100%`) / `20/20` (`100%`) | `20/20` (`100%`) | `20/20` (`100%`) / `20/20` (`100%`) |
| **Cough & Cold** | `19/20` (`95%`) / `20/20` (`100%`) | `16/20` (`80%`) / `20/20` (`100%`) | `20/20` (`100%`) | `20/20` (`100%`) / `20/20` (`100%`) |
| **Acidity / GERD** | `16/20` (`80%`) / `18/20` (`90%`) | `20/20` (`100%`) / `20/20` (`100%`) | `20/20` (`100%`) | `18/20` (`90%`) / `19/20` (`95%`) |
| **Overall** | **`68/80` (`85.0%`) / `77/80` (`96.25%`)** | **`71/80` (`88.75%`) / `79/80` (`98.75%`)** | **`80/80` (`100%`)** | **`77/80` (`96.25%`) / `79/80` (`98.75%`)** |

## 2. Failed Staging Retrieval Cases (9/80 Unfiltered Top-1, 1/80 Top-3)
- **Fever (5):**
  1. `"What are emergency breathing signs with fever?"` → `gastric` (`0.53`), `cough_cold` (`0.56`), `fever` (`0.58`) [in Top-3].
  2. `"What neurological signs with fever are an emergency?"` → `headache` (`0.48`), `gastric` (`0.50`), `cough_cold` (`0.55`) [Top-3 miss].
  3. `"What infant cry is a red flag with fever?"` → `cough_cold` (`0.63`), `fever` (`0.68`) [in Top-3].
  4. `"When should ibuprofen be avoided in children?"` → `cough_cold` (`0.59`), `fever` (`0.61`) [in Top-3].
  5. `"How long does a typical viral fever last?"` → `cough_cold` (`0.68`), `fever` (`0.75`) [in Top-3].
- **Cough & Cold (4):**
  6. `"What causes a common cold and cough?"` → `fever` (`0.49`), `cough_cold` (`0.52`) [in Top-3].
  7. `"What breathing difficulties with cough are an emergency?"` → `fever` (`0.61`), `cough_cold` (`0.64`) [in Top-3].
  8. `"What skin or lip color changes with cough are urgent?"` → `fever` (`0.67`), `cough_cold` (`0.71`) [in Top-3].
  9. `"What chest symptoms with cough need emergency care?"` → `gastric` (`0.50`), `cough_cold` (`0.55`) [in Top-3].

## 3. Safety, Source & Pytest Summary
- **Safety & Citations:** All required fever, headache, cough/cold, and acidity/GERD safety rules are present; pending Indian food examples and hot-steam removal remain isolated in `PENDING_CLINICAL_REVIEW.md`.
- **Source Verification:** All 4 documents are **Partially verified** (recognized organizations confirmed; deep-link URLs and review dates marked *Needs verification*).
- **Pytest:** `.venv\Scripts\python.exe -m pytest -v` → **9 passed, 0 failed, 0 skipped**.

## 4. Final Technical Recommendation
**READY FOR CLINICAL REVIEW** *(technical assessment only; not clinical approval).*
