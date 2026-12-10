# Smart Plant Health Assistant — Installation, Architecture & Validation Guide

This project extends a PyTorch 39-class plant disease CNN with a Flask web application, OpenCV blur screening, FAISS retrieval-augmented generation (RAG) with page-level PDF citations, OpenAI grounded farmer Q&A (with safe local fallback), 7-language translation and browser voice support, SQLite diagnosis history, a 5-metric analytics dashboard, transparent severity estimates, recovery guidance, and downloadable PDF diagnosis reports.

## AI Architecture (3 Separate Stages)

1. **Stage 1 — CNN Disease Classifier (`services/prediction_service.py`, `CNN.py`)**: Validates image integrity, dimensions (`>= 80x80`), and sharpness (OpenCV Laplacian variance `>= 100.0`), then predicts one of 39 crop/disease classes with model confidence.
2. **Stage 2 — FAISS Agricultural Retrieval (`services/rag_service.py`)**: Extracts text page-by-page from trusted PDF/TXT/MD/CSV documents in `knowledge_base/`, embeds chunks, persists a FAISS `IndexFlatIP` vector index, and retrieves top matching chunks with **document name and page number** metadata.
3. **Stage 3 — Grounded OpenAI Assistant (`services/chatbot_service.py`)**: Prompts OpenAI Chat Completions using only the retrieved excerpts and explicit agricultural safety rules. When `OPENAI_API_KEY` is missing or the API is unavailable, it displays `"AI assistant unavailable. Showing local recommendation data."` and returns safe local recommendation guidance.

## Installation Guide (Python 3.11 Recommended)

1. Open a terminal in `Flask Deployed App/`.
2. Create and activate a Python 3.11 virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\activate
   ```

   *(On macOS/Linux: `python3.11 -m venv .venv && source .venv/bin/activate`)*

3. Upgrade `pip` and install all dependencies from `requirements.txt`:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

4. Ensure `plant_disease_model_1_latest.pt` is present inside `Flask Deployed App/`.
5. Configure environment variables:
   - Copy `.env.example` to `.env`.
   - Set `FLASK_SECRET_KEY` to a long random string.
   - Set `OPENAI_API_KEY` (required for building OpenAI embeddings and live OpenAI Q&A; if omitted, the app runs in safe local fallback mode).
6. Add or review agricultural reference documents in `knowledge_base/` (5 multi-page PDF guides are included, or generate/update them with `python scripts/generate_knowledge_pdfs.py`).
7. Build the FAISS index:

   ```powershell
   python scripts/build_faiss_index.py
   ```

   This writes `instance/faiss_index/index.faiss` and `instance/faiss_index/chunks.json` (with `source`, `page`, `chunk`, and `text` fields).

8. Start the Flask application:

   ```powershell
   python app.py
   ```

   Visit `http://127.0.0.1:5000`.

## Key Features & Endpoints

- `/` — Home overview
- `/index` — Leaf upload, farmer name, 7-language selector, voice/text general farming assistant
- `/submit` — CNN prediction, confidence score, transparent **Severity Estimate** (`Low` / `Moderate` / `High` + disclaimer), **Evidence-Based Recovery Guidance**, structured treatment/organic guidance, **Download PDF Report**, and grounded RAG Q&A chat
- `/api/chat` — Disease-specific RAG + OpenAI endpoint returning `answer`, `sources`, `source_details` (with page numbers), and `mode`
- `/api/assistant` — General farming Q&A endpoint on the upload page
- `/history` — SQLite diagnosis history table with image links and PDF report downloads
- `/dashboard` — Analytics dashboard showing the 5 agreed metrics:
  1. Total Diagnoses
  2. Most Common Disease
  3. Diagnoses This Week
  4. Languages Used
  5. Recent Predictions
- `/download-report/<record_id>` — Generates and downloads a formatted ReportLab PDF report containing Farmer Name, Date, Crop, Disease, Confidence, Severity Estimate, Symptoms, Causes & Prevention, Pesticides, Organic Alternatives, Recovery Guidance, and Sources
- `/market` — Reference product catalogue

## Supported Languages (Text + Browser Voice)

English (`en` / `en-IN`), Telugu (`te` / `te-IN`), Hindi (`hi` / `hi-IN`), Tamil (`ta` / `ta-IN`), Kannada (`kn` / `kn-IN`), Malayalam (`ml` / `ml-IN`), Marathi (`mr` / `mr-IN`).

## Running Tests

```powershell
python -m unittest discover -s tests -v
```

See `DEMO_SCRIPT.md` for the 3–5 minute presentation walkthrough and `TEST_REPORT.md` for executed validation results.
