import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine.consistency import ClaimEngine
from engine.relation import RelationEngine
from engine.similarity import SimilarityEngine
from engine.analyzer import ConsensusAnalyzer, AGREE, CONTRADICT, RELATED, DIFFERENT
from engine.consensus import analyze_responses


class TestClaimEngine(unittest.TestCase):
    def setUp(self):
        self.engine = ClaimEngine()

    def test_extract_multiple_sentences(self):
        claims = self.engine.extract_claims("Python is a language. It is popular.")
        self.assertEqual(len(claims), 2)

    def test_negation_detection(self):
        claims = self.engine.extract_claims("This does not work.")
        self.assertTrue(claims[0].negated)

    def test_number_extraction(self):
        claims = self.engine.extract_claims("It achieved 90 percent accuracy.")
        self.assertIn(90.0, claims[0].numbers)

    def test_numeric_conflict_requires_shared_context(self):
        a = self.engine.extract_claims("Water boils at 100 degrees Celsius.")[0]
        b = self.engine.extract_claims("Water boils at 90 degrees Celsius.")[0]
        self.assertTrue(self.engine.compare_claims(a, b)["numbers_conflict"])

    def test_same_number_different_context_is_not_conflict(self):
        a = self.engine.extract_claims("The company was founded in 2005.")[0]
        b = self.engine.extract_claims("The company employs 2005 workers.")[0]
        signals = self.engine.compare_claims(a, b)
        self.assertFalse(signals["numbers_conflict"])
        self.assertTrue(signals["same_numbers_different_context"])


class TestRelationEngine(unittest.TestCase):
    def setUp(self):
        self.engine = RelationEngine()

    def test_same_relation(self):
        r1 = self.engine.extract("alice manages bob")
        r2 = self.engine.extract("alice manages bob")
        self.assertEqual(self.engine.compare(r1, r2), "SAME")

    def test_reversed_relation(self):
        r1 = self.engine.extract("alice manages bob")
        r2 = self.engine.extract("bob manages alice")
        self.assertEqual(self.engine.compare(r1, r2), "REVERSED")

    def test_same_entities_different_predicate(self):
        r1 = self.engine.extract("the company acquired the startup")
        r2 = self.engine.extract("the company invested in the startup")
        self.assertEqual(
            self.engine.compare(r1, r2), "SAME_ENTITIES_DIFF_PREDICATE"
        )


class TestSimilarityEngine(unittest.TestCase):
    def test_identical_text_is_max_similarity(self):
        engine = SimilarityEngine()
        self.assertAlmostEqual(engine.similarity("hello world", "hello world"), 1.0, places=2)

    def test_unrelated_text_is_low_similarity(self):
        engine = SimilarityEngine()
        sim = engine.similarity("the stock market rose today", "cats are popular pets")
        self.assertLess(sim, 0.4)


class TestConsensusAnalyzer(unittest.TestCase):
    def setUp(self):
        self.analyzer = ConsensusAnalyzer()

    def test_agree(self):
        result = self.analyzer.compare_texts(
            "The Earth revolves around the Sun.", "Earth orbits the Sun."
        )
        self.assertEqual(result.label, AGREE)

    def test_contradict_reversed(self):
        result = self.analyzer.compare_texts("Alice manages Bob.", "Bob manages Alice.")
        self.assertEqual(result.label, CONTRADICT)

    def test_related(self):
        result = self.analyzer.compare_texts(
            "The company acquired the startup.", "The company invested in the startup."
        )
        self.assertEqual(result.label, RELATED)

    def test_different(self):
        result = self.analyzer.compare_texts(
            "The stock market rose sharply today.", "Cats are popular pets in Japan."
        )
        self.assertEqual(result.label, DIFFERENT)

    def test_pairwise_count_for_n_responses(self):
        responses = [
            {"model": "A", "answer": "Water boils at 100 degrees Celsius."},
            {"model": "B", "answer": "Water boils at 100 degrees Celsius."},
            {"model": "C", "answer": "Water boils at 90 degrees Celsius."},
        ]
        result = self.analyzer.analyze(responses)
        # N(N-1)/2 = 3 for N=3
        self.assertEqual(len(result.pairwise_results), 3)
        self.assertGreaterEqual(result.contradictions, 1)

    def test_requires_at_least_two_responses(self):
        with self.assertRaises(ValueError):
            self.analyzer.analyze([{"model": "A", "answer": "hello"}])

    def test_rejects_empty_answer(self):
        with self.assertRaises(ValueError):
            self.analyzer.analyze([
                {"model": "A", "answer": "hello"},
                {"model": "B", "answer": "   "},
            ])


class TestConsensusAPI(unittest.TestCase):
    def test_analyze_responses_shape(self):
        data = analyze_responses([
            {"model": "A", "answer": "Water boils at 100 degrees Celsius."},
            {"model": "B", "answer": "Water boils at 90 degrees Celsius."},
        ])
        self.assertIn("confidence", data)
        self.assertIn("pairwise", data)
        self.assertEqual(data["contradictions"], 1)
        self.assertEqual(data["confidence"], "LOW")


if __name__ == "__main__":
    unittest.main()
