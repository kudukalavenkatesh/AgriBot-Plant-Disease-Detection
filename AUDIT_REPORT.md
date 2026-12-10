# Phase 1 — Complete Codebase & Architecture Audit Report

**Project:** Smart Plant Health Assistant (`Flask Deployed App`)  
**Audit Date:** 2026-12-10  
**Scope:** Full static, dependency, security, runtime, UI, database, RAG, and ML model audit prior to Phase 2–12 hardening.

---

## 1. Full Project Structure

```text
Plant-Disease-Detection-main/
├── README.md
├── demo_images/ (5 sample images + Readme.md)
├── Model/ (training notebook & model diagram)
├── test_images/ (43 test images + Readme.md)
└── Flask Deployed App/
    ├── app.py
    ├── CNN.py
    ├── disease_info.csv (39 rows)
    ├── supplement_info.csv (39 rows)
    ├── plant_disease_model_1_latest.pt (210.4 MB)
    ├── requirements.txt
    ├── Procfile
    ├── .env / .env.example / .gitignore
    ├── database/
    │   ├── __init__.py
    │   └── history.py
    ├── services/
    │   ├── __init__.py
    │   ├── prediction_service.py
    │   ├── recommendation_service.py
    │   ├── rag_service.py
    │   ├── chatbot_service.py
    │   ├── translation_service.py
    │   └── pdf_service.py
    ├── scripts/
    │   ├── build_faiss_index.py
    │   └── generate_knowledge_pdfs.py
    ├── knowledge_base/
    │   ├── README.md
    │   ├── Tomato_Disease_Management_Guide.pdf
    │   ├── Potato_Disease_Management_Guide.pdf
    │   ├── Orchard_and_Field_Crop_Diseases_Guide.pdf
    │   ├── Integrated_Pest_Management_Guide.pdf
    │   └── Plant_Pathology_Field_Notes.pdf
    ├── templates/
    │   ├── base.html
    │   ├── home.html
    │   ├── index.html
    │   ├── submit.html
    │   ├── history.html
    │   ├── dashboard.html
    │   ├── market.html
    │   └── contact-us.html
    ├── static/
    │   ├── css/farmer.css
    │   └── uploads/
    └── tests/
        ├── test_rag_safety.py
        └── test_validation_suite.py
```

---

## 2. Audit Findings by Category

### A. Missing Files & Artifacts
1. **`instance/faiss_index/` does not exist yet**: No persisted index (`index.faiss` / `vectors.npy` / `chunks.json`) has been built in `instance/` yet.
2. **Requested final report files**: `FINAL_AUDIT_REPORT.md`, `CHATBOT_TEST_REPORT.md`, `MODEL_TEST_REPORT.md`, `LANGUAGE_TEST_REPORT.md`, `VOICE_TEST_REPORT.md`, `DASHBOARD_TEST_REPORT.md`, `PDF_TEST_REPORT.md`, and `E2E_TEST_REPORT.md` have not yet been generated.
3. **Knowledge base gap**: `Corn : Cercospora Leaf Spot | Gray Leaf Spot` lacks the explicit keyword `Cercospora` in `Orchard_and_Field_Crop_Diseases_Guide.pdf`, and healthy crop notes for Blueberry/Raspberry/Soybean are sparse.

### B. Broken Imports & Dependency Issues
1. **Python 3.11 `.venv` packages**: `py_compile` passed for all 15 `.py` files, and `Flask`, `torch`, `torchvision`, `pandas`, `Pillow`, `opencv-python-headless`, `pypdf`, `reportlab`, `openai`, `deep-translator`, `python-dotenv`, `gunicorn` are installed in `.venv`.
2. **Host Windows Application Control block on `faiss-cpu 1.16.1`**: Importing `faiss` fails on this host with `ImportError: DLL load failed while importing _swigfaiss: An Application Control policy has blocked this file`. `rag_service.py` includes a `numpy_fallback` inner-product vector engine, but `build_index` / `retrieve` currently fail when OpenAI embeddings return `429 credit_balance_exhausted`.

### C. Runtime & Bug Issues
1. **Non-ASCII upload filename crash (`app.py:114`)**: `secure_filename(image.filename).rsplit(".", 1)[1]` throws `IndexError` when farmers upload localized filenames such as `పంట.jpg` or `पत्ता.png` because `secure_filename` strips non-ASCII characters and removes the dot.
2. **Sticky translation failure cache (`services/translation_service.py:13`)**: `@lru_cache(maxsize=1024)` caches `(text, True)` fallback responses permanently when the external translation endpoint transiently fails or is offline.
3. **Missing 404 & 500 error handlers (`app.py`)**: Only HTTP `413` is handled; invalid URLs or API errors return raw HTML instead of clean user/JSON responses.
4. **OpenAI `.env` quota exhaustion**: Live testing with the `.env` `OPENAI_API_KEY` fails with `openai.RateLimitError: 429 (insufficient_quota / credit_balance_exhausted)`.

### D. Security Issues
1. **Missing HTTP security headers (`app.py`)**: No `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, or `Referrer-Policy` headers on responses.
2. **Default secret key fallback (`app.py:45`)**: Uses hardcoded fallback string if `FLASK_SECRET_KEY` is unset; should log a clear startup warning in non-test mode and support stronger defaults.
3. **Unquoted HTML attributes & missing `rel="noopener noreferrer"` (`templates/market.html`, `templates/contact-us.html`)**: Unquoted `src={{...}}` and `href={{...}}` in `market.html` risk attribute injection/broken rendering, and `target="_blank"` links in `market.html` and `contact-us.html` lack `rel="noopener noreferrer"`.
4. **No CSRF protection**: Forms (`/submit`) and JSON endpoints (`/api/chat`, `/api/assistant`) do not use CSRF tokens (noted as a pre-production hardening item for multi-user deployment).

### E. UI & Dead Link Issues
1. **Dead link in `templates/contact-us.html:31`**: `href='manthan-bhikadiya.medium.com'` omits `https://`, causing a broken relative path 404.
2. **Broken/external legacy icons (`templates/contact-us.html`)**: Relies on external `image.flaticon.com` PNG URLs.
3. **Invalid nested `<button>` inside `<a>` (`templates/market.html:35`)** and unquoted `src`/`href` attributes.
4. **Phase 3 Confidence UI inconsistency (`templates/submit.html`)**: When `confidence < 45%`, the left panel still renders the `Severity Estimate` box (`Unknown`) instead of hiding severity estimates entirely from the screen as specified in Phase 3, and citation formatting uses inline `— Page N` rather than explicit `Source:` / `Page:` fields.

### F. Database Issues
1. **`database/history.py`**: Connection lifecycle (`_session()`) now closes SQLite connections cleanly; leftover test/upload artifacts exist in `static/uploads/` and `instance/plant_health.db` and need clean reset in Phase 12.
2. **Static upload hygiene**: Deleted/rejected files are unlinked, while accepted test uploads accumulate in `static/uploads/`.

### G. AI Model Issues
1. **Accuracy / misclassifications on `test_images/`**: Earlier batch run across 43 test images showed `35` predicted classes with `apple_black_rot.JPG` at `35.14%` (misclassified as `Pepper bell : Healthy`), plus several mid-confidence misclassifications (`58%–82%`) due to the supplied pretrained checkpoint weights (cannot be retrained without the training dataset, so strict confidence gating and disclaimers are essential).
2. **Class imbalance & calibration**: Raw softmax probabilities are uncalibrated; `confidence >= 45%` vs `45–74%` vs `>= 75%` warnings remain critical.
