import unittest
from services.rag_service import _chunks
from services.chatbot_service import answer_farmer


class RagSafetyTests(unittest.TestCase):
    def test_chunking_returns_content(self):
        chunks = _chunks("A sentence about crop health. " * 100)
        self.assertTrue(chunks)
        self.assertTrue(all(chunks))

    def test_missing_api_uses_safe_fallback(self):
        import os
        old = os.environ.pop("OPENAI_API_KEY", None)
        try:
            result = answer_farmer(
                "How often should I spray?", "Tomato___Early_blight", 87.4,
                {"product_name": "Example product", "organic": "Use crop hygiene."}, "en"
            )
            self.assertEqual(result["mode"], "safe_fallback")
            self.assertIn("verified", result["answer"].lower())
        finally:
            if old is not None:
                os.environ["OPENAI_API_KEY"] = old


if __name__ == "__main__":
    unittest.main()
