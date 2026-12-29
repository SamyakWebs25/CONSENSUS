"""
Real-world benchmark — unlike the adversarial benchmark (which uses
clean, single-sentence claims), these cases use multi-sentence,
paragraph-style answers of the kind actual LLMs return, run through the
full 3-model analyze() pipeline (not just compare_texts pairwise).

Run:
    python -m tests.real_world_benchmark
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine.analyzer import ConsensusAnalyzer  # noqa: E402
from engine.reliability import ReliabilityEngine  # noqa: E402

# Each case: (name, [(model, answer), ...], expected_min_agreements,
#             expected_min_contradictions)
CASES = [
    (
        "Capital city — 3 models agree, phrased differently",
        [
            ("GPT", "The capital of Australia is Canberra, not Sydney as many assume."),
            ("Claude", "Canberra serves as Australia's capital city, despite Sydney being larger and better known."),
            ("Gemini", "Australia's capital is Canberra. Sydney is the largest city, but it is not the capital."),
        ],
        3, 0,
    ),
    (
        "Historical date — one model wrong",
        [
            ("GPT", "World War II ended in 1945, following the surrender of Japan in September of that year."),
            ("Claude", "The Second World War concluded in 1945 after Japan's formal surrender."),
            ("Gemini", "World War II ended in 1943 when Germany surrendered."),
        ],
        1, 2,
    ),
    (
        "Product recommendation — subjective, related not contradictory",
        [
            ("GPT", "For a beginner learning to code, I'd recommend starting with Python due to its readable syntax."),
            ("Claude", "Python is a great first language for new programmers because of its simple, readable syntax."),
            ("Gemini", "JavaScript is a solid choice for beginners since it lets you build things you can see in a browser immediately."),
        ],
        1, 0,
    ),
    (
        "Medical-style claim — direct contradiction buried in a paragraph",
        [
            ("GPT", "Based on current research, moderate coffee consumption is generally considered safe for most healthy adults and may even offer some cardiovascular benefits."),
            ("Claude", "Most studies suggest that drinking coffee in moderation is safe for healthy adults and is not associated with increased heart disease risk."),
            ("Gemini", "Recent findings indicate that coffee consumption, even in moderate amounts, significantly increases the risk of heart disease in adults."),
        ],
        1, 2,
    ),
    (
        "Numeric spec, paraphrased across models",
        [
            ("GPT", "The new phone comes with a 5000mAh battery, which should comfortably last a full day of heavy use."),
            ("Claude", "This device ships with a 5000 mAh battery, easily good for all-day use."),
            ("Gemini", "The phone's battery capacity is 4000mAh, noticeably smaller than its predecessor."),
        ],
        1, 2,
    ),
]


def run():
    analyzer = ConsensusAnalyzer(reliability=ReliabilityEngine(default_weight=0.75))
    print(f"Similarity backend: {analyzer.similarity_engine.backend}\n")

    passed = 0
    for name, resp_pairs, min_agree, min_contra in CASES:
        responses = [{"model": m, "answer": a} for m, a in resp_pairs]
        result = analyzer.analyze(responses)
        ok = result.agreements >= min_agree and result.contradictions >= min_contra
        passed += int(ok)

        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        print(f"  agreements={result.agreements} (need >={min_agree})  "
              f"contradictions={result.contradictions} (need >={min_contra})  "
              f"confidence={result.confidence}")
        if result.reliability_weighted_score is not None:
            print(f"  reliability-weighted agreement={result.reliability_weighted_score * 100:.0f}% "
                  f"({result.reliability_confidence})")
        for p in result.pairwise_results:
            print(f"    {p.model_a} vs {p.model_b}: {p.label} (sim={p.similarity:.3f})")
            print(f"      why: {p.explanation}")
        print()

    print("-" * 60)
    print(f"Real-world benchmark: {passed}/{len(CASES)} scenarios behaved as expected")
    return passed, len(CASES)


if __name__ == "__main__":
    run()
