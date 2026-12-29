"""
Adversarial benchmark (PRD section 15).

Intentionally exercises cases where naive embedding-similarity fails:
reversed relationships, negation, numeric contradictions, coincidental
number matches, temporal wording, etc.

Run:
    python -m tests.adversarial_benchmark
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine.analyzer import ConsensusAnalyzer, AGREE, CONTRADICT, RELATED, DIFFERENT  # noqa: E402

CASES = [
    ("Paraphrase agreement",
     "The Earth revolves around the Sun.",
     "Earth orbits the Sun.",
     AGREE),

    ("Direct negation",
     "Exercise improves physical health.",
     "Exercise does not improve physical health.",
     CONTRADICT),

    ("Numeric contradiction",
     "Water boils at 100 degrees Celsius at sea level.",
     "Water boils at 90 degrees Celsius at sea level.",
     CONTRADICT),

    ("Year contradiction",
     "The company was founded in 2005.",
     "The company was founded in 2010.",
     CONTRADICT),

    ("Related concepts",
     "The company acquired the startup.",
     "The company invested in the startup.",
     RELATED),

    ("Completely different subjects",
     "The stock market rose sharply today.",
     "Cats are popular pets in Japan.",
     DIFFERENT),

    ("Same topic, different property",
     "Python is a programming language.",
     "Python was created by Guido van Rossum.",
     RELATED),

    ("Same words with negation",
     "The bridge is structurally safe.",
     "The bridge is not structurally safe.",
     CONTRADICT),

    ("Different numerical value",
     "The model achieved 90 percent accuracy.",
     "The model achieved 60 percent accuracy.",
     CONTRADICT),

    ("Same number, different claim",
     "The company was founded in 2005.",
     "The company employs 2005 workers.",
     DIFFERENT),

    ("Negative paraphrase",
     "Water cannot exist as a liquid below its freezing point under these conditions.",
     "Under these conditions, water is unable to remain liquid below its freezing point.",
     AGREE),

    ("Same entities, reversed relationship",
     "Alice manages Bob.",
     "Bob manages Alice.",
     CONTRADICT),

    ("Temporal distinction",
     "The company is headquartered in Mumbai.",
     "The company was headquartered in Mumbai.",
     RELATED),

    ("Percentage contradiction",
     "The survey found that 70 percent of users were satisfied.",
     "The survey found that 40 percent of users were satisfied.",
     CONTRADICT),

    ("Same subject, different action",
     "The team launched the product.",
     "The team redesigned the product.",
     RELATED),
]


def run() -> float:
    analyzer = ConsensusAnalyzer()
    print(f"Similarity backend: {analyzer.similarity_engine.backend}\n")

    correct = 0
    for name, text_a, text_b, expected in CASES:
        result = analyzer.compare_texts(text_a, text_b)
        passed = result.label == expected
        correct += int(passed)

        print(f"Test: {name}")
        print(f"  A: {text_a}")
        print(f"  B: {text_b}")
        print(f"  Expected : {expected}")
        print(f"  Predicted: {result.label}")
        print(f"  Similarity: {result.similarity:.3f}")
        print(f"  Explanation: {result.explanation}")
        print(f"  {'PASS' if passed else 'FAIL'}")
        print()

    accuracy = correct / len(CASES) * 100
    print("-" * 40)
    print(f"Correct: {correct}/{len(CASES)}")
    print(f"Accuracy: {accuracy:.2f}%")
    return accuracy


if __name__ == "__main__":
    run()
