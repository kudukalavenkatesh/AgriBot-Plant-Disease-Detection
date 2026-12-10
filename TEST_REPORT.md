# Smart Plant Health Assistant — Final Validation Test Report

**Test Date:** 2026-12-10  
**Environment:** Windows 11, Python 3.11.9 (`.venv` inside `Flask Deployed App/`), PyTorch `2.15.0`, OpenCV `4.14.0.94`, ReportLab `4.5.1`, Flask `3.1.3`, pypdf `6.21.4`  
**Automated Suite Command:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`  
**Result:** **10/10 tests passed** in `3.334s` (`OK`)

---

## 1. Validation Summary by Phase

| Phase | Scope Tested | Method | Outcome | Notes / Evidence |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1: Environment & Flask Startup** | Virtualenv, dependencies, model loading, all GET routes | Live HTTP server on port `5055` + `test_phase1_routes_and_model_loaded` | **PASS** | `/`, `/index`, `/dashboard`, `/history`, `/market` returned `200 OK`; `/mobile-device` returned `302`; `plant_disease_model_1_latest.pt` loaded cleanly on CPU; `disease_info.csv` & `supplement_info.csv` verified at `39` rows each. |
| **Phase 2: CNN, Validation, Blur & Low Confidence** | All `43` image files in `test_images/`, invalid/unsupported/small/blurry images, 3-tier confidence (`0–44%`, `45–74%`, `75–100%`) | Batch CNN inference + `test_phase2_*` | **PASS** | Tested all `43` images (`35` distinct classes predicted, confidence range `35.14% – 100.0%`). `LOW_CONFIDENCE_THRESHOLD = 45.0` gates `<45%` predictions (`apple_black_rot.JPG` at `35.14%`, simulated `17.5%`) to `Severity: Unknown`, disables disease-specific pesticide/product links/recovery plan, and shows Next Steps + General Plant Care Advice. `45–74%` shows provisional diagnosis banner; `75–100%` shows full recommendations. Corrupted bytes, `.txt` extension, `< 80×80` images, and synthetic blurred images (`Laplacian variance < 75.0`) returned HTTP `400`. |
| **Phase 3: Knowledge Base & Retrieval with Page Numbers** | 5 multi-page PDFs in `knowledge_base/`, page-level chunking, index build, retrieval & citations | `test_phase3_faiss_build_and_page_citations` (mocked embeddings API) | **PASS (with host DLL note)** | All 5 PDFs parsed with 1-based `page` integers (`2–3` pages each). Note: native `faiss-cpu 1.16.1` (`_swigfaiss.pyd`) was blocked by Windows Application Control on this host, so `rag_service.py` executed its `numpy_fallback` L2-normalized inner-product index (`vectors.npy` + `chunks.json`) and returned `Source (Page N)` citations. |
| **Phase 4: OpenAI RAG & Fallback** | Grounded RAG response + live `.env` OpenAI error & fallback | `test_phase4_openai_rag_and_fallback` + live `answer_farmer` call with `.env` | **PASS (mocked RAG + live fallback)** | With mocked OpenAI client + page-labelled chunks, returned `mode="openai_rag"` and `["Tomato_Disease_Management_Guide.pdf (Page 1)"]`. Live call with `.env` `OPENAI_API_KEY` logged `[CHATBOT ERROR] RateLimitError: Error code: 429 ... credit_balance_exhausted` and safely returned `mode="safe_fallback"` with `"AI assistant unavailable. Showing local recommendation data."`. |
| **Phase 5: Multilingual Support (7 Languages)** | `en`, `te`, `hi`, `ta`, `kn`, `ml`, `mr` across `/index` & `/api/assistant` | `test_phase5_and_6_seven_languages_and_voice_ui` | **PASS (offline fallback verified)** | All 7 language codes and names verified in `LANGUAGES` and rendered UI; `/api/assistant` returned HTTP `200` for all 7 codes. Note: in offline sandbox mode, `deep-translator` gracefully triggers `translation_fallback=True` without blocking diagnosis. |
| **Phase 6: Voice Input & Output** | Speech-to-text & text-to-speech controls and locales | Rendered HTML/JS inspection in `test_phase5_and_6_seven_languages_and_voice_ui` & `test_phase7_*` | **PASS (DOM/JS verified)** | Verified `SpeechRecognition`/`webkitSpeechRecognition`, `speechSynthesis`, `#voice-btn`, `#speak-general`, `#chat-voice`, `#speak-last`, and all 7 `*-IN` locales in `/index` and `/submit`. Live microphone/speaker audio playback depends on host browser & OS speech packs. |
| **Phase 7: SQLite, 5-Metric Dashboard, PDF Report & E2E** | `diagnoses` table, 5 metrics math, ReportLab PDF export, full `/submit` → `/dashboard` → `/history` → `/download-report/<id>` → `/api/chat` flow | `test_phase7_sqlite_dashboard_pdf_and_e2e_workflow` | **PASS** | Verified 10-day-old record excluded from `diagnoses_this_week`, exact `total_diagnoses`, `most_common_disease`, `languages_used`, and `recent_predictions`. Verified `%PDF-` header and extracted PDF text for Farmer Name, Date, Crop, Disease, Confidence, Severity Estimate, Symptoms, Causes & Prevention, Pesticides, Organic Alternatives, Recovery Guidance, and Sources with page numbers. |

---

## 2. Defects Found & Fixed During Testing

1. **SQLite connection leak (`WinError 32` on Windows)**:
   - *Finding*: `database/history.py` used `with sqlite3.connect(...) as db:`, which commits transactions without closing connections, locking `.db` files on Windows.
   - *Fix*: Wrapped connections in `@contextmanager _session()` calling `db.close()` in `finally`.
2. **Blur threshold calibration against PlantVillage test images**:
   - *Finding*: Measuring Laplacian variance across all `43` images in `test_images/` showed `min = 84.51` (`orange_haunglongbing.JPG`) and `max = 11413.18`, whereas `GaussianBlur(radius=3)` dropped a sharp leaf (`1776.26`) to `2.84`. A `100.0` cutoff false-rejected `orange_haunglongbing.JPG`.
   - *Fix*: Set default `BLUR_VARIANCE_THRESHOLD` to `75.0` (configurable via `.env`), passing all `43` valid dataset images while rejecting blurred uploads.
3. **FAISS DLL blocked by Windows Application Control on host**:
   - *Finding*: Importing `faiss._swigfaiss` (`faiss-cpu 1.16.1`) raised `ImportError: DLL load failed while importing _swigfaiss: An Application Control policy has blocked this file.`
   - *Fix*: Added an automatic `numpy_fallback` L2-normalized inner-product search (`vectors.npy`) inside `services/rag_service.py` when `import faiss` raises `ImportError`, preserving identical `chunks.json` page-level metadata so local demos remain functional even when Windows Application Control blocks `_swigfaiss.pyd`.

---

## 3. Pre-Demo Checklist for Live Presentation

1. Copy `.env.example` to `.env` inside `Flask Deployed App/` and add a valid `OPENAI_API_KEY` + `FLASK_SECRET_KEY`.
2. Run `.\.venv\Scripts\python.exe scripts\build_faiss_index.py` from `Flask Deployed App/` to generate embeddings for the 5 PDFs in `knowledge_base/`.
3. Launch `.\.venv\Scripts\python.exe app.py` and follow `DEMO_SCRIPT.md`.
4. Ensure Chrome or Edge is used during the live demo for Web Speech API (`SpeechRecognition` and `speechSynthesis`) support.
