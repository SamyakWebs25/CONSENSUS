"""
Adversarial benchmark v2 — larger set (30+ pairwise cases) + multi-model
(3-response) consensus tests.

Run:
    python -m tests.adversarial_benchmark_v2
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine.analyzer import ConsensusAnalyzer, AGREE, CONTRADICT, RELATED, DIFFERENT  # noqa: E402

PAIR_CASES = [
    # --- from v1, kept for regression ---
    ("Paraphrase agreement", "The Earth revolves around the Sun.", "Earth orbits the Sun.", AGREE),
    ("Direct negation", "Exercise improves physical health.", "Exercise does not improve physical health.", CONTRADICT),
    ("Numeric contradiction", "Water boils at 100 degrees Celsius at sea level.", "Water boils at 90 degrees Celsius at sea level.", CONTRADICT),
    ("Year contradiction", "The company was founded in 2005.", "The company was founded in 2010.", CONTRADICT),
    ("Related concepts", "The company acquired the startup.", "The company invested in the startup.", RELATED),
    ("Completely different subjects", "The stock market rose sharply today.", "Cats are popular pets in Japan.", DIFFERENT),
    ("Same topic, different property", "Python is a programming language.", "Python was created by Guido van Rossum.", RELATED),
    ("Same words with negation", "The bridge is structurally safe.", "The bridge is not structurally safe.", CONTRADICT),
    ("Different numerical value", "The model achieved 90 percent accuracy.", "The model achieved 60 percent accuracy.", CONTRADICT),
    ("Same number, different claim", "The company was founded in 2005.", "The company employs 2005 workers.", DIFFERENT),
    ("Negative paraphrase", "Water cannot exist as a liquid below its freezing point under these conditions.", "Under these conditions, water is unable to remain liquid below its freezing point.", AGREE),
    ("Same entities, reversed relationship", "Alice manages Bob.", "Bob manages Alice.", CONTRADICT),
    ("Temporal distinction", "The company is headquartered in Mumbai.", "The company was headquartered in Mumbai.", RELATED),
    ("Percentage contradiction", "The survey found that 70 percent of users were satisfied.", "The survey found that 40 percent of users were satisfied.", CONTRADICT),
    ("Same subject, different action", "The team launched the product.", "The team redesigned the product.", RELATED),

    # --- new: exact agreement ---
    ("Exact agreement", "Alice manages Bob.", "Alice manages Bob.", AGREE),
    ("Exact agreement, different case", "THE SKY IS BLUE.", "the sky is blue.", AGREE),

    # --- new: reworded / indirect contradiction ---
    ("Reworded contradiction", "The vaccine is safe for children.", "The vaccine poses serious risks to children.", CONTRADICT),
    ("Indirect negation via antonym", "The policy increased unemployment.", "The policy decreased unemployment.", CONTRADICT),

    # --- new: multi-clause / scope / exception (known weak spot) ---
    ("Multi-clause exception vs absolute claim", "Mango is yellow, but it is also red in Japan.", "Mango is yellow everywhere.", CONTRADICT),
    ("Multi-clause, both allow exception", "Mango is yellow, but red varieties exist in Japan.", "Mango is usually yellow, though Japan has red varieties.", AGREE),

    # --- new: 3-way style pairs (reversed vs paraphrase) ---
    ("Reversed vs paraphrase A", "The Sun revolves around the Earth.", "The Earth revolves around the Sun.", CONTRADICT),

    # --- new: partial agreement (same subject, different property) ---
    ("Partial agreement, different property", "The phone has a 6.1 inch screen.", "The phone has a 5000 mAh battery.", RELATED),

    # --- new: edge case, long natural language ---
    ("Long natural language edge case",
     "Based on the available data, it appears that the new marketing campaign led to a noticeable increase in overall customer engagement across most regions.",
     "The recent marketing campaign resulted in higher customer engagement in the majority of regions, according to the data.",
     AGREE),

    # --- new: unrelated numbers, same magnitude ---
    ("Same magnitude, different meaning", "The building is 100 meters tall.", "The event lasted 100 minutes.", DIFFERENT),

    # --- new: negation with low overlap (should NOT force contradict) ---
    ("Negation, unrelated topics", "The bridge is not safe.", "The recipe does not require sugar.", DIFFERENT),

    # --- new: real-world style claims ---
    ("Real-world: product spec agreement", "The laptop ships with 16GB of RAM.", "This laptop comes with 16 gigabytes of RAM.", AGREE),
    ("Real-world: product spec contradiction", "The laptop ships with 16GB of RAM.", "The laptop ships with 8GB of RAM.", CONTRADICT),
    ("Real-world: date agreement", "The meeting is scheduled for March 5th.", "The meeting will take place on March 5.", AGREE),
    ("Real-world: date contradiction", "The meeting is scheduled for March 5th.", "The meeting is scheduled for March 12th.", CONTRADICT),
    ("Real-world: causal vs correlational (related)", "Smoking causes lung cancer.", "Smoking is linked to lung cancer.", RELATED),
    ("Real-world: opposite recommendation", "You should invest in index funds for retirement.", "You should avoid index funds for retirement.", CONTRADICT),

    # --- new: quantifier scope ---
    ("Quantifier scope: some vs all", "Some employees work remotely.", "All employees work remotely.", RELATED),
    ("Quantifier scope: none vs some", "No employees work remotely.", "Some employees work remotely.", CONTRADICT),
]

# 3-model (multi-response) consensus cases: (name, [(model, answer), ...], expectations dict)
MULTI_CASES = [
    (
        "3-model paraphrase agreement",
        [
            ("A", "The Earth revolves around the Sun."),
            ("B", "Earth orbits the Sun."),
            ("C", "Our planet goes around the Sun."),
        ],
        {"agreements": 3, "contradictions": 0},
    ),
    (
        "3-model: 2 agree, 1 reversed",
        [
            ("A", "The Earth revolves around the Sun."),
            ("B", "Earth orbits the Sun."),
            ("C", "The Sun revolves around the Earth."),
        ],
        {"contradictions": 2},  # C contradicts both A and B
    ),
    (
        "3-model full disagreement",
        [
            ("A", "The company was founded in 2005."),
            ("B", "The company was founded in 2010."),
            ("C", "The company was founded in 1998."),
        ],
        {"contradictions": 3},
    ),
]


def run_pairs():
    analyzer = ConsensusAnalyzer()
    print(f"Similarity backend: {analyzer.similarity_engine.backend}\n")

    correct = 0
    failures = []
    for name, text_a, text_b, expected in PAIR_CASES:
        result = analyzer.compare_texts(text_a, text_b)
        passed = result.label == expected
        correct += int(passed)
        if not passed:
            failures.append((name, text_a, text_b, expected, result.label, result.similarity, result.explanation))

        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: expected={expected} predicted={result.label} sim={result.similarity:.3f}")

    accuracy = correct / len(PAIR_CASES) * 100
    print("-" * 60)
    print(f"Pairwise: {correct}/{len(PAIR_CASES)} correct ({accuracy:.2f}%)")

    if failures:
        print("\nFAILURES (detail):")
        for name, a, b, exp, pred, sim, expl in failures:
            print(f"\n- {name}")
            print(f"  A: {a}")
            print(f"  B: {b}")
            print(f"  Expected: {exp}  Predicted: {pred}  Sim: {sim:.3f}")
            print(f"  Explanation: {expl}")

    return accuracy, failures


def run_multi():
    analyzer = ConsensusAnalyzer()
    print("\n" + "=" * 60)
    print("MULTI-MODEL (3-response) CONSENSUS TESTS")
    print("=" * 60)

    all_ok = True
    for name, resp_pairs, expected in MULTI_CASES:
        responses = [{"model": m, "answer": a} for m, a in resp_pairs]
        result = analyzer.analyze(responses)
        ok = all(getattr(result, k) == v for k, v in expected.items())
        all_ok = all_ok and ok
        print(f"\n[{'PASS' if ok else 'FAIL'}] {name}")
        print(f"  agreements={result.agreements} contradictions={result.contradictions} "
              f"related={result.related} different={result.different} confidence={result.confidence}")
        for p in result.pairwise_results:
            print(f"    {p.model_a} vs {p.model_b}: {p.label} (sim={p.similarity:.3f})")

    return all_ok


if __name__ == "__main__":
    acc, fails = run_pairs()
    multi_ok = run_multi()
    print("\n" + "=" * 60)
    print(f"SUMMARY: pairwise accuracy {acc:.2f}%  |  multi-model tests {'ALL PASS' if multi_ok else 'SOME FAILED'}")
