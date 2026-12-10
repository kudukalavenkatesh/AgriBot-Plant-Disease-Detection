import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageFilter
from pypdf import PdfReader

import app as flask_app
from database import history as db_history
from services.chatbot_service import UNAVAILABLE_NOTICE, answer_farmer
from services.prediction_service import PredictionService, measure_blur_variance
from services.rag_service import build_index, collect_document_chunks, format_citations, retrieve
from services.recommendation_service import SEVERITY_DISCLAIMER, build_recommendation
from services.translation_service import LANGUAGES


class _FakeEmbeddingItem:
    def __init__(self, embedding):
        self.embedding = embedding


class _FakeEmbeddingResponse:
    def __init__(self, items):
        self.data = items


class _FakeEmbeddingsAPI:
    @staticmethod
    def _embed(text: str) -> list[float]:
        # Deterministic 16-d semantic hash vector focused on key crop/disease tokens
        keywords = [
            "tomato", "early", "blight", "late", "potato", "apple", "scab",
            "corn", "rust", "grape", "organic", "ipm", "label", "dose",
            "severity", "recovery",
        ]
        lower = text.lower()
        vec = [float(lower.count(kw)) + 0.05 for kw in keywords]
        norm = float(np.linalg.norm(vec)) or 1.0
        return [v / norm for v in vec]

    def create(self, model, input):
        return _FakeEmbeddingResponse([_FakeEmbeddingItem(self._embed(t)) for t in input])


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeChatResponse:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


class _FakeChatCompletionsAPI:
    def __init__(self, reply=None, error=None):
        self.reply = reply
        self.error = error
        self.last_messages = None

    def create(self, model, temperature, messages):
        self.last_messages = messages
        if self.error is not None:
            raise self.error
        return _FakeChatResponse(self.reply)


class _FakeChatNamespace:
    def __init__(self, reply=None, error=None):
        self.completions = _FakeChatCompletionsAPI(reply=reply, error=error)


class _FakeOpenAIClient:
    def __init__(self, reply=None, error=None):
        self.embeddings = _FakeEmbeddingsAPI()
        self.chat = _FakeChatNamespace(reply=reply, error=error)


def _make_sharp_image_bytes(color=(45, 140, 55), size=(224, 224)) -> bytes:
    """Create a synthetic textured leaf-like PNG image with high Laplacian variance."""
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = color
    for y in range(0, size[1], 4):
        for x in range(0, size[0], 4):
            if (x + y) % 8 == 0:
                arr[y:y + 2, x:x + 2] = (20, 90, 25)
            else:
                arr[y:y + 2, x:x + 2] = (90, 190, 80)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _make_blurry_image_bytes(size=(224, 224)) -> bytes:
    """Create a heavily blurred image whose Laplacian variance is well below 100."""
    img = Image.open(io.BytesIO(_make_sharp_image_bytes(size=size)))
    blurred = img.filter(ImageFilter.GaussianBlur(radius=12))
    buf = io.BytesIO()
    blurred.save(buf, format="PNG")
    return buf.getvalue()


class ValidationSuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_dir = Path(__file__).resolve().parents[1]
        cls.test_images_dir = cls.base_dir.parent / "test_images"
        cls.prediction_service = flask_app.get_prediction_service()

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)
        self.db_file = self.tmp_path / "test_plant_health.db"
        self.orig_db_path = db_history.DB_PATH
        db_history.DB_PATH = self.db_file
        db_history.init_db(self.db_file)
        self.orig_upload_dir = flask_app.UPLOAD_DIR
        self.test_upload_dir = self.tmp_path / "uploads"
        self.test_upload_dir.mkdir(parents=True, exist_ok=True)
        flask_app.UPLOAD_DIR = self.test_upload_dir
        flask_app.app.config["TESTING"] = True
        self.client = flask_app.app.test_client()

    def tearDown(self):
        db_history.DB_PATH = self.orig_db_path
        flask_app.UPLOAD_DIR = self.orig_upload_dir
        self.tmp_dir.cleanup()

    # --- Phase 1: Environment, Flask startup & Model loading ---
    def test_phase1_routes_and_model_loaded(self):
        self.assertEqual(len(flask_app.disease_info), 39)
        self.assertEqual(len(flask_app.supplement_info), 39)
        self.assertIsInstance(self.prediction_service, PredictionService)
        for route in ["/", "/index", "/history", "/dashboard", "/market", "/contact"]:
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200, f"Route {route} failed")
        mobile_resp = self.client.get("/mobile-device")
        self.assertEqual(mobile_resp.status_code, 302)

    # --- Phase 2: CNN across test_images + invalid, unsupported, blurry, low-confidence ---
    def test_phase2_cnn_all_test_images(self):
        images = sorted(
            p for p in self.test_images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        self.assertGreaterEqual(len(images), 39)
        predicted_classes = set()
        for img_path in images:
            res = self.prediction_service.predict(img_path)
            self.assertIn("class_index", res)
            self.assertIn("confidence", res)
            self.assertGreaterEqual(res["class_index"], 0)
            self.assertLess(res["class_index"], 39)
            self.assertGreater(res["confidence"], 0.0)
            self.assertLessEqual(res["confidence"], 100.0)
            predicted_classes.add(res["class_index"])
        self.assertGreaterEqual(len(predicted_classes), 30)

    def test_phase2_invalid_unsupported_small_and_blurry_images(self):
        # Missing file
        resp = self.client.post("/submit", data={})
        self.assertEqual(resp.status_code, 400)

        # Unsupported extension
        resp = self.client.post(
            "/submit",
            data={"image": (io.BytesIO(b"hello"), "notes.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn(b"Unsupported file type", resp.data)

        # Corrupted JPG bytes
        resp = self.client.post(
            "/submit",
            data={"image": (io.BytesIO(b"not-a-real-image"), "bad.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)

        # Too small (< 80x80)
        small_buf = io.BytesIO()
        Image.new("RGB", (40, 40), color=(30, 120, 40)).save(small_buf, format="PNG")
        small_buf.seek(0)
        resp = self.client.post(
            "/submit",
            data={"image": (small_buf, "tiny.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn(b"too small", resp.data.lower())

        # Blurry image
        blur_bytes = _make_blurry_image_bytes()
        blur_img = Image.open(io.BytesIO(blur_bytes)).convert("RGB")
        self.assertLess(measure_blur_variance(blur_img), 100.0)
        resp = self.client.post(
            "/submit",
            data={"image": (io.BytesIO(blur_bytes), "blurry.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn(b"blurry", resp.data.lower())

    def test_phase2_low_confidence_warning_and_severity(self):
        sharp_bytes = _make_sharp_image_bytes()
        # Tier 1: Low confidence (0-44%) -> disable recommendations, severity=Unknown, general care only
        fake_low = type("LowConfSvc", (), {
            "predict": lambda self, _p: {"class_index": 30, "confidence": 17.5, "blur_variance": 250.0}
        })()
        with patch.object(flask_app, "get_prediction_service", return_value=fake_low):
            resp = self.client.post(
                "/submit",
                data={"farmer_name": "Tester", "language": "en", "image": (io.BytesIO(sharp_bytes), "leaf.png")},
                content_type="multipart/form-data",
            )
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("Low Confidence Prediction", html)
        self.assertIn("Diagnosis Uncertain", html)
        self.assertIn("Unknown", html)
        self.assertIn("Diagnosis confidence is too low to estimate severity reliably.", html)
        self.assertIn("General Plant Care", html)
        self.assertIn("No pesticide recommendation is being shown because confidence is below the safe threshold", html)
        self.assertNotIn("NATIVO FUNGICIDE", html)
        self.assertNotIn("Check seller listing", html)
        self.assertNotIn("Evidence-based recovery guidance", html)
        self.assertIn(SEVERITY_DISCLAIMER, html)

        records = db_history.get_records(db_path=self.db_file)
        self.assertEqual(records[0]["disease_name"], "Uncertain (Low Confidence)")
        self.assertEqual(records[0]["severity_level"], "Unknown")
        pdf_resp = self.client.get(f"/download-report/{records[0]['id']}")
        self.assertEqual(pdf_resp.status_code, 200)
        pdf_text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(pdf_resp.data)).pages)
        self.assertIn("Unknown", pdf_text)
        self.assertIn("None recommended (low-confidence screening result)", pdf_text)
        self.assertNotIn("NATIVO FUNGICIDE", pdf_text)

        # Tier 2: Medium confidence (45-74%) -> provisional diagnosis banner + recommendations
        fake_med = type("MedConfSvc", (), {
            "predict": lambda self, _p: {"class_index": 30, "confidence": 60.0, "blur_variance": 250.0}
        })()
        with patch.object(flask_app, "get_prediction_service", return_value=fake_med):
            med_resp = self.client.post(
                "/submit",
                data={"farmer_name": "TesterMed", "language": "en", "image": (io.BytesIO(sharp_bytes), "leaf_med.png")},
                content_type="multipart/form-data",
            )
        self.assertEqual(med_resp.status_code, 200)
        med_html = med_resp.get_data(as_text=True)
        self.assertIn("Medium Confidence", med_html)
        self.assertIn("Provisional diagnosis. Review recommendations carefully", med_html)
        self.assertIn("NATIVO FUNGICIDE", med_html)
        self.assertIn("Evidence-based recovery guidance", med_html)

        # Tier 3: High confidence (75-100%) -> likely reliable + recommendations
        fake_high = type("HighConfSvc", (), {
            "predict": lambda self, _p: {"class_index": 30, "confidence": 92.0, "blur_variance": 250.0}
        })()
        with patch.object(flask_app, "get_prediction_service", return_value=fake_high):
            high_resp = self.client.post(
                "/submit",
                data={"farmer_name": "TesterHigh", "language": "en", "image": (io.BytesIO(sharp_bytes), "leaf_high.png")},
                content_type="multipart/form-data",
            )
        self.assertEqual(high_resp.status_code, 200)
        high_html = high_resp.get_data(as_text=True)
        self.assertIn("High Confidence", high_html)
        self.assertIn("Diagnosis likely reliable", high_html)
        self.assertIn("NATIVO FUNGICIDE", high_html)

    # --- Phase 3: Knowledge base PDFs & FAISS retrieval with page numbers ---
    def test_phase3_faiss_build_and_page_citations(self):
        kb_dir = self.base_dir / "knowledge_base"
        chunks = collect_document_chunks(kb_dir)
        self.assertGreater(len(chunks), 5)
        pdf_chunks = [c for c in chunks if c["source"].endswith(".pdf")]
        self.assertTrue(pdf_chunks)
        self.assertTrue(all(isinstance(c["page"], int) and c["page"] >= 1 for c in pdf_chunks))

        idx_dir = self.tmp_path / "faiss_idx"
        fake_client = _FakeOpenAIClient()
        stats = build_index(knowledge_dir=kb_dir, index_dir=idx_dir, client=fake_client)
        self.assertGreaterEqual(stats["documents"], 5)
        self.assertIn(stats["backend"], {"faiss", "numpy_fallback"})
        self.assertTrue((idx_dir / "chunks.json").exists())

        hits = retrieve("Tomato early blight concentric rings management", top_k=3, index_dir=idx_dir, client=fake_client)
        self.assertTrue(hits)
        self.assertIn("page", hits[0])
        self.assertIsInstance(hits[0]["page"], int)
        citations = format_citations(hits)
        self.assertTrue(any("Page " in c["label"] for c in citations))

    # --- Phase 4: OpenAI grounded RAG & missing/unavailable fallback ---
    def test_phase4_openai_rag_and_fallback(self):
        rec = build_recommendation(
            flask_app.row_to_dict(flask_app.disease_info, 30),
            flask_app.row_to_dict(flask_app.supplement_info, 30),
            30,
            confidence=89.0,
        )
        fake_contexts = [
            {
                "source": "Tomato_Disease_Management_Guide.pdf",
                "page": 1,
                "chunk": 0,
                "text": "Early blight produces concentric rings on lower leaves; use drip irrigation and sanitation.",
                "score": 0.91,
            }
        ]
        mock_client = _FakeOpenAIClient(
            reply="Use drip irrigation and remove infected lower leaves [Source: Tomato_Disease_Management_Guide.pdf, Page 1]."
        )
        rag_res = answer_farmer(
            "How should I manage early blight?",
            "Tomato : Early Blight",
            89.0,
            rec,
            language="en",
            client=mock_client,
            contexts_override=fake_contexts,
        )
        self.assertEqual(rag_res["mode"], "openai_rag")
        self.assertEqual(rag_res["sources"], ["Tomato_Disease_Management_Guide.pdf (Page 1)"])
        self.assertEqual(rag_res["source_details"][0]["page"], 1)

        # Missing API key fallback
        old_key = os.environ.pop("OPENAI_API_KEY", None)
        try:
            fb = answer_farmer(
                "How often should I spray?",
                "Tomato : Early Blight",
                89.0,
                rec,
                language="en",
                contexts_override=[],
            )
            self.assertEqual(fb["mode"], "safe_fallback")
            self.assertEqual(fb["notice"], UNAVAILABLE_NOTICE)
            self.assertIn(UNAVAILABLE_NOTICE, fb["answer"])

            # API failure fallback + [CHATBOT ERROR] terminal logging
            err_client = _FakeOpenAIClient(error=RuntimeError("API unreachable"))
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                fb_err = answer_farmer(
                    "How do I treat this?",
                    "Tomato : Early Blight",
                    89.0,
                    rec,
                    language="en",
                    client=err_client,
                    contexts_override=fake_contexts,
                )
            self.assertEqual(fb_err["mode"], "safe_fallback")
            self.assertEqual(fb_err["notice"], UNAVAILABLE_NOTICE)
            self.assertIn("[CHATBOT ERROR]", buf.getvalue())
            self.assertIn("API unreachable", buf.getvalue())
        finally:
            if old_key is not None:
                os.environ["OPENAI_API_KEY"] = old_key

    # --- Phase 5 & 6: All 7 languages & Voice UI compatibility ---
    def test_phase5_and_6_seven_languages_and_voice_ui(self):
        expected_langs = {"en", "te", "hi", "ta", "kn", "ml", "mr"}
        self.assertEqual(set(LANGUAGES.keys()), expected_langs)

        index_html = self.client.get("/index").get_data(as_text=True)
        for code, meta in LANGUAGES.items():
            self.assertIn(meta["speech"], index_html)
            self.assertIn(meta["name"], index_html)
            # General assistant works for every language (gracefully translates or falls back offline)
            resp = self.client.post(
                "/api/assistant",
                json={"question": "How can I prevent fungal spread?", "language": code},
            )
            self.assertEqual(resp.status_code, 200)
            payload = resp.get_json()
            self.assertTrue(payload["answer"])

        self.assertIn("SpeechRecognition", index_html)
        self.assertIn("speechSynthesis", index_html)
        self.assertIn('id="voice-btn"', index_html)
        self.assertIn('id="speak-general"', index_html)

    # --- Phase 7: SQLite History, 5 Dashboard Metrics, PDF Report & Complete E2E Workflow ---
    def test_phase7_sqlite_dashboard_pdf_and_e2e_workflow(self):
        # Insert 1 old record (> 7 days) directly to test weekly count accuracy
        with db_history._session(self.db_file) as db:
            db.execute(
                """INSERT INTO diagnoses
                   (farmer_name, created_at, image_filename, disease_name, confidence,
                    pesticide_recommended, language, class_index, crop_name, severity_level, recovery_guidance, sources_json)
                   VALUES (?, datetime('now', '-10 days'), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("OldFarmer", "old.jpg", "Potato : Late Blight", 88.0, "Ridomil", "hi", 22, "Potato", "High", "Sanitize", "[]"),
            )

        # End-to-end /submit using real sample test_image
        sample_img = self.test_images_dir / "tomato_early_blight.JPG"
        with open(sample_img, "rb") as fh:
            resp = self.client.post(
                "/submit",
                data={"farmer_name": "Ramesh", "language": "en", "image": (fh, "tomato_early_blight.JPG")},
                content_type="multipart/form-data",
            )
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("Severity Estimate", html)
        self.assertIn("Download PDF report", html)
        self.assertIn("SpeechRecognition", html)
        self.assertIn("speechSynthesis", html)

        # Add one more record so Tomato : Early Blight (or predicted class) is most common
        db_history.add_record(
            "Sita",
            "sita.jpg",
            "Tomato : Early Blight",
            91.2,
            "NATIVO FUNGICIDE",
            "te",
            class_index=30,
            crop_name="Tomato",
            severity_level="High",
            recovery_guidance="Remove lower blighted leaves and avoid overhead irrigation.",
            sources=[{"source": "Tomato_Disease_Management_Guide.pdf", "page": 1, "label": "Tomato_Disease_Management_Guide.pdf (Page 1)"}],
            db_path=self.db_file,
        )

        metrics = db_history.get_dashboard_metrics(language_names=LANGUAGES, db_path=self.db_file)
        self.assertEqual(metrics["total_diagnoses"], 3)
        self.assertEqual(metrics["diagnoses_this_week"], 2)
        self.assertGreaterEqual(metrics["languages_count"], 2)
        self.assertEqual(len(metrics["recent_predictions"]), 3)

        dash_resp = self.client.get("/dashboard")
        self.assertEqual(dash_resp.status_code, 200)
        dash_html = dash_resp.get_data(as_text=True)
        self.assertIn("TOTAL DIAGNOSES", dash_html)
        self.assertIn("MOST COMMON DISEASE", dash_html)
        self.assertIn("DIAGNOSES THIS WEEK", dash_html)
        self.assertIn("LANGUAGES USED", dash_html)
        self.assertIn("Recent Predictions", dash_html)

        hist_resp = self.client.get("/history")
        self.assertEqual(hist_resp.status_code, 200)
        self.assertIn("Ramesh", hist_resp.get_data(as_text=True))

        # Verify PDF report generation & content
        records = db_history.get_records(db_path=self.db_file)
        sita_rec = next(r for r in records if r["farmer_name"] == "Sita")
        pdf_resp = self.client.get(f"/download-report/{sita_rec['id']}")
        self.assertEqual(pdf_resp.status_code, 200)
        self.assertEqual(pdf_resp.mimetype, "application/pdf")
        self.assertTrue(pdf_resp.data.startswith(b"%PDF-"))

        reader = PdfReader(io.BytesIO(pdf_resp.data))
        pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        for expected_field in [
            "Farmer Name",
            "Sita",
            "Tomato",
            "Early Blight",
            "91.2%",
            "Severity Estimate",
            "Symptoms",
            "Causes & Prevention",
            "Pesticides",
            "Organic Alternatives",
            "Recovery Guidance",
            "Sources",
            "Tomato_Disease_Management_Guide.pdf (Page 1)",
        ]:
            self.assertIn(expected_field, pdf_text)

        # Also verify chat API endpoint works in session without API key
        old_key = os.environ.pop("OPENAI_API_KEY", None)
        try:
            chat_resp = self.client.post("/api/chat", json={"question": "How do I help the crop recover?"})
            self.assertEqual(chat_resp.status_code, 200)
            chat_json = chat_resp.get_json()
            self.assertEqual(chat_json["mode"], "safe_fallback")
            self.assertIn(UNAVAILABLE_NOTICE, chat_json["answer"])
        finally:
            if old_key is not None:
                os.environ["OPENAI_API_KEY"] = old_key


if __name__ == "__main__":
    unittest.main()
