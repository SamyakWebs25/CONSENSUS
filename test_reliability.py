import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine.reliability import ReliabilityEngine


class TestReliabilityEngine(unittest.TestCase):
    def setUp(self):
        self.engine = ReliabilityEngine(default_weight=0.7)

    def test_default_weight(self):
        self.assertEqual(self.engine.get_weight("unknown-model"), 0.7)

    def test_set_and_get_weight(self):
        self.engine.set_weight("Model A", 0.95)
        self.assertEqual(self.engine.get_weight("Model A"), 0.95)

    def test_invalid_weight_raises(self):
        with self.assertRaises(ValueError):
            self.engine.set_weight("Model A", 1.5)

    def test_weighted_agreement_score(self):
        self.engine.set_weight("A", 0.9)
        self.engine.set_weight("B", 0.8)
        score = self.engine.weighted_agreement_score(["A", "B"])
        self.assertAlmostEqual(score, 1.7, places=2)


if __name__ == "__main__":
    unittest.main()
