# Smart Plant Health Assistant — 3 to 5 Minute Demonstration Script

**Total Target Time:** 4 minutes 00 seconds  
**Audience:** Project Reviewers / Faculty Examiners  
**Pre-Demo Checklist:**
- Virtual environment activated (`Flask Deployed App/.venv/Scripts/activate`)
- `Flask Deployed App/.env` configured (`OPENAI_API_KEY` set for live RAG demo, or unset to demonstrate safe fallback)
- Knowledge base PDFs present in `Flask Deployed App/knowledge_base/` and FAISS index built (`python scripts/build_faiss_index.py`)
- Server running: `python app.py` → `http://127.0.0.1:5000`

---

## Segment 1 — Problem Statement & 3-Stage AI Architecture (0:00 – 0:45)
1. Open the home page (`http://127.0.0.1:5000/`).
2. Explain the separation of responsibilities clearly:
   - **Stage 1 (Vision — PyTorch CNN):** Classifies leaf images across 39 plant/disease classes and outputs a raw prediction + model confidence score.
   - **Stage 2 (Retrieval — FAISS Vector Index):** Searches locally indexed agricultural reference PDFs (`knowledge_base/`) and returns relevant text chunks with **document name and page number** metadata.
   - **Stage 3 (Grounded Response — OpenAI Chat API):** Generates cautious, farmer-friendly answers grounded strictly in those retrieved excerpts (with an automatic safe local-recommendation fallback if the API key or network is unavailable).

---

## Segment 2 — Image Validation, Blur Check & CNN Diagnosis (0:45 – 1:45)
1. Click **Analyze a leaf** (`/index`).
2. Briefly show **input validation**:
   - Mention file type restriction (`JPG`, `PNG`, `WEBP`, max 8 MB), minimum resolution (`80×80`), and **Laplacian blur detection** (`variance < 100` rejected with a clear prompt).
3. Enter Farmer Name (e.g., `Ramesh`), select a language (e.g., **English** or **Telugu / Hindi**), and upload a sample diseased leaf (e.g., `test_images/tomato_early_blight.JPG`).
4. Click **Analyze plant** → navigates to the diagnosis report (`/submit`).
5. Walk through the **Diagnosis Output**:
   - **CNN Prediction & Confidence Bar** (with note that confidence is not a calibrated probability).
   - **Transparent Severity Estimate** (`Low` / `Moderate` / `High`) with explicit basis and disclaimer: *"This is an estimated severity indicator and not a validated agricultural severity assessment."*
   - **Symptoms, Prevention, Pesticides (with safety notice), Organic Alternatives, and Evidence-Based Recovery Guidance**.

---

## Segment 3 — Grounded RAG Q&A, Page Citations & Voice Interaction (1:45 – 2:45)
1. Scroll to **Ask the plant health assistant** on the result page.
2. Demonstrate **Voice Input / Output** (or type a question in compatible Chrome/Edge):
   - Click **Speak question** or type: *"How can I manage early blight safely without guessing pesticide dosage?"*
3. Point out:
   - The response cites the retrieved agricultural guide with **document name and page number** (e.g., `Tomato_Disease_Management_Guide.pdf — Page 1`).
   - Clicking **Read last answer** triggers browser SpeechSynthesis in the selected regional locale (`en-IN`, `hi-IN`, `te-IN`, etc.).
4. *(Optional Live Fallback Check)* Explain that if `OPENAI_API_KEY` is missing or OpenAI is unreachable, the assistant displays `"AI assistant unavailable. Showing local recommendation data."` instead of failing or fabricating dosage advice.

---

## Segment 4 — Multilingual Support, History, Dashboard & PDF Report (2:45 – 3:45)
1. Click **Download PDF report** (`/download-report/<record_id>`) and open the generated PDF:
   - Point out all structured fields: Farmer Name, Date, Crop, Disease, Confidence, Severity Estimate + Disclaimer, Symptoms, Causes & Prevention, Pesticides, Organic Alternatives, Recovery Guidance, and Sources.
2. Navigate to **History** (`/history`) to show SQLite persistence across sessions.
3. Navigate to **Dashboard** (`/dashboard`) to show the **five agreed metrics**:
   1. **Total Diagnoses**
   2. **Most Common Disease**
   3. **Diagnoses This Week**
   4. **Languages Used** (breakdown across the 7 supported languages)
   5. **Recent Predictions** (with one-click PDF report downloads)

---

## Segment 5 — Validation Summary & Wrap-Up (3:45 – 4:15)
1. Summarize validation coverage:
   - Automated unit & integration tests covering CNN predictions on `test_images/`, invalid/blurry/unsupported images, low-confidence handling, FAISS page-level retrieval, OpenAI RAG & no-key fallback, 7-language translation handling, SQLite dashboard math, and ReportLab PDF generation.
2. Close with the core safety principle: *"This system is an AI-assisted screening and extension aid — never a replacement for registered product labels or local agricultural extension officers."*
