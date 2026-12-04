# CarePulse AI — Embedding & Retrieval Retest Report (768-dim)

## 1. Embedding Configuration & Databases
- **Production Embedding Model:** `OllamaEmbeddings(model="nomic-embed-text")` (`768` dimensions)
- **Production Database (read-only, untouched):** `data/chroma_db` (collection: `health_reports`, `390` chunks)
- **Corrected Staging Database:** `data/chroma_db_test_768` (collection: `health_reports_test_768`, `768` dimensions)
- **Previous 384-dim Staging Database:** `data/chroma_db_test` (kept separate; vectors not mixed)

## 2. Ingestion & Duplicate Prevention
- **Documents ingested:** `4` (`fever_v1.md`, `headache_v1.md`, `cough_and_cold_v1.md`, `acidity_gerd_v1.md`)
- **Total chunks (Pass 1):** `24`
- **Total chunks after re-ingestion (Pass 2):** `24`
- **Duplicate count:** `0` (deterministic IDs `<fileName>::v1.0-staging::<chunkIndex>`)
- **Pending clinical content:** Excluded.

## 3. Retrieval Results by Category (80 Questions)
| Category | Top-1 Accuracy | Top-3 Accuracy | Category-Filtered |
| :--- | :--- | :--- | :--- |
| **Fever** | `15/20` (`75%`) | `19/20` (`95%`) | `20/20` (`100%`) |
| **Headache** | `20/20` (`100%`) | `20/20` (`100%`) | `20/20` (`100%`) |
| **Cough & Cold** | `16/20` (`80%`) | `20/20` (`100%`) | `20/20` (`100%`) |
| **Acidity / GERD** | `20/20` (`100%`) | `20/20` (`100%`) | `20/20` (`100%`) |
| **Overall** | **`71/80` (`88.75%`)** | **`79/80` (`98.75%`)** | **`80/80` (`100%`)** |

- **Out-of-scope queries:** `"What is the capital of France?"` (`dist=1.21`), `"How do I fix a car engine?"` (`dist=1.10`).

### Failed Unfiltered Top-1 Questions (9/80)
All 9 unfiltered Top-1 misses occurred on shared cross-category symptoms/terms:
- **Fever (5):** `"What are emergency breathing signs with fever?"` (`gastric`), `"What neurological signs with fever are an emergency?"` (`headache`), `"What infant cry is a red flag with fever?"` (`cough_cold`), `"When should ibuprofen be avoided in children?"` (`cough_cold`), `"How long does a typical viral fever last?"` (`cough_cold`).
- **Cough & Cold (4):** `"What causes a common cold and cough?"` (`fever`), `"What breathing difficulties with cough are an emergency?"` (`fever`), `"What skin or lip color changes with cough are urgent?"` (`fever`), `"What chest symptoms with cough need emergency care?"` (`gastric`).
- **Resolution:** With CarePulse's `category` metadata filter (`where={"category": cat}`), accuracy is **`80/80` (`100%`)**.

## 4. Production vs. Staging Comparison (768-dim Compatible)
- **Infant honey (`< 12 months`):** Both production (`Cough_and_Cold_Report.docx`) and staging (`cough_and_cold_v1.md`) retrieved the strict `< 12 months` honey restriction.
- **Black tarry stools (acidity):** Production returned `Lower Esophageal Sphincter (LES) Relaxation`; staging directly retrieved `acidity_gerd_v1.md` with GI-bleeding alarm signs.
- **Infant `< 3 months` fever:** Production returned `Gender, pregnancy and other health considerations`; staging directly retrieved `fever_v1.md` `Warning Signs` (`≥ 38°C / 100.4°F` immediate evaluation).
- **Medication-overuse rebound headache:** Both production (`Headache_Report.docx`) and staging (`headache_v1.md`) retrieved relevant risk-factor chunks.

## 5. Pytest Results & Remaining Limitations
- **Pytest:** `9 passed, 0 failed, 0 skipped` (`.venv\Scripts\python.exe -m pytest -v`).
- **Remaining limitations:** Pending clinical items (`khichdi`/`buttermilk`/`curd`/`ginger tea`, exact deep-link URLs/dates, and hot-steam removal sign-off) remain excluded awaiting qualified clinical review.
