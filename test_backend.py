"""
Backend integration tests — exercises the Flask app (backend/app.py)
via its test client, without needing a running server or the frontend.

Run:
    python -m pytest tests/test_backend.py -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.app import app  # noqa: E402


class TestBackend(unittest.TestCase):
    def setUp(self):
        app.testing = True
        self.client = app.test_client()

    def test_health(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertIn(data["similarity_backend"], ("tfidf-fallback", "sentence-transformers"))

    def test_analyze_success(self):
        payload = {
            "responses": [
                {"model": "A", "answer": "The Earth revolves around the Sun."},
                {"model": "B", "answer": "Earth orbits the Sun."},
            ]
        }
        res = self.client.post("/analyze", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["result"]["agreements"], 1)
        self.assertEqual(data["result"]["contradictions"], 0)
        self.assertEqual(len(data["result"]["pairwise"]), 1)
        # Evidence card should be present and structured.
        ev = data["result"]["pairwise"][0]["evidence"]
        self.assertIn("structure", ev)
        self.assertIn("verdict", ev)

    def test_analyze_contradiction(self):
        payload = {
            "responses": [
                {"model": "A", "answer": "Alice manages Bob."},
                {"model": "B", "answer": "Bob manages Alice."},
            ]
        }
        res = self.client.post("/analyze", json=payload)
        data = res.get_json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["result"]["contradictions"], 1)
        self.assertEqual(data["result"]["confidence"], "LOW")

    def test_analyze_with_weights(self):
        payload = {
            "responses": [
                {"model": "A", "answer": "The Earth revolves around the Sun."},
                {"model": "B", "answer": "Earth orbits the Sun."},
            ],
            "weights": {"A": 0.9, "B": 0.9},
        }
        res = self.client.post("/analyze", json=payload)
        data = res.get_json()
        self.assertTrue(data["ok"])
        self.assertIsNotNone(data["result"]["reliability_weighted_score"])
        self.assertGreater(data["result"]["reliability_weighted_score"], 0.9)

    def test_analyze_missing_responses_returns_400(self):
        res = self.client.post("/analyze", json={"responses": []})
        self.assertEqual(res.status_code, 400)
        data = res.get_json()
        self.assertFalse(data["ok"])
        self.assertIn("error", data)

    def test_analyze_single_response_returns_400(self):
        payload = {"responses": [{"model": "A", "answer": "Only one response."}]}
        res = self.client.post("/analyze", json=payload)
        self.assertEqual(res.status_code, 400)

    def test_analyze_malformed_json_body(self):
        res = self.client.post("/analyze", data="not json", content_type="application/json")
        # Falls back to {} via silent=True -> empty responses -> 400, not a 500.
        self.assertEqual(res.status_code, 400)


if __name__ == "__main__":
    unittest.main()
