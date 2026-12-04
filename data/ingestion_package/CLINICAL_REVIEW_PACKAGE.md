# CarePulse AI — Clinical Review Package

> **Purpose:** Structured review package for a qualified clinician. This is a technical and source-audit package—**not** clinical approval.

## 1. Project & Dataset Overview
- **Staging Package:** `data/ingestion_package/approved_docs/`
- **Embedding Model:** `nomic-embed-text` (`768` dimensions)
- **Production Database (untouched):** `data/chroma_db` (`health_reports`, `390` chunks)
- **Staging Database:** `data/chroma_db_test_768` (`health_reports_test_768`, `24` chunks)

## 2. Four Approved Staging Documents (v1.0-staging)
1. `fever_v1.md` (`7` sections)
2. `headache_v1.md` (`5` sections)
3. `cough_and_cold_v1.md` (`4` sections)
4. `acidity_gerd_v1.md` (`4` sections)

## 3. Source References & Verification Status
| Category | Organizations Cited | Verification Status |
| :--- | :--- | :--- |
| **Fever** | NHS, NHS Inform Scotland, UHCW NHS, CDC | **Partially verified** (organization-level URLs confirmed; deep-link URLs & review dates *Needs verification*) |
| **Headache** | NHS, NHS Inform Scotland, Mayo Clinic, Worcs Acute NHS | **Partially verified** (deep-link URLs & review dates *Needs verification*) |
| **Cough & Cold** | CDC, NHS, NHS Inform Scotland, WHO, Mayo Clinic | **Partially verified** (deep-link URLs & review dates *Needs verification*) |
| **Acidity / GERD** | NIDDK / NIH, Mayo Clinic | **Partially verified** (deep-link URLs & review dates *Needs verification*) |

## 4. Important Medical Safety Precautions Included
- **Fever:** Infant `< 3 months` with `≥ 38°C (100.4°F)` requires immediate evaluation; no cold baths/sponging; glass-test non-fading rash & dehydration red flags.
- **Headache:** Thunderclap, stroke, and meningitis red flags; medication-overuse ("rebound") headache warning (`> 2 days/week`); no confirmed diagnosis.
- **Cough & Cold:** Strict **no honey `< 12 months`** (infant botulism); **no aspirin `< 16 years`** (Reye's syndrome); no OTC cough syrups `< 6 years` without guidance; cool-mist humidifier/warm shower instead of hot steam inhalation over bowl/towel.
- **Acidity / GERD:** Cardiac-mimic chest pain emergency warning; dysphagia, vomiting blood, and black tarry stools alarm signs.

## 5. Changes Compared with Production Knowledge
- **Acidity (`Gastric_Problems_Report.docx`, 13 chunks → `acidity_gerd_v1.md`):** Adds GERD frequency (`> 2x/week`), 2–3 hour post-meal upright rule, GI bleeding red flags, and cardiac-mimic signs.
- **Fever (`Fever_Report.docx` → `fever_v1.md`):** Adds explicit `< 3 months` threshold and no cold-bath/sponging precaution.
- **Cough & Cold (`Cough_and_Cold_Report.docx` → `cough_and_cold_v1.md`):** Adds `< 12 months` honey botulism and `< 16 years` aspirin warnings.

## 6. Known Retrieval Limitations & Failed Questions
- Unfiltered Top-1 retrieval achieved `71/80` (`88.75%`); all `9` misses were shared cross-category terms (e.g., `"breathing"`, `"chest"`, `"neurological signs"`) between `fever`, `cough_cold`, and `gastric`. With CarePulse's `category` metadata filter, accuracy is **`80/80` (`100%`)**.
- `1/80` Top-3 miss: `"What neurological signs with fever are an emergency?"` ranked `headache`, `gastric`, `cough_cold` ahead of `fever` when unfiltered.

## 7. Content Requiring Qualified Clinician Approval
1. **Indian Food Examples (Pending — excluded from `approved_docs/`):** `khichdi`, `buttermilk`, `curd`, and `ginger tea` are CarePulse culinary adaptations, not direct NHS/NIDDK quotes.
2. **Removal of Hot Steam Inhalation (Pending):** Clinical sign-off to remove hot steam inhalation over a bowl/towel from `Cough_and_Cold_Report.docx`.
3. **Exact Deep-Link URLs & Review Dates:** Confirm page-level URLs and publication/review dates in `SOURCES.md`.
