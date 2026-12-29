"""
General (non-adversarial) benchmark runner: measure analyzer behavior
over an arbitrary list of {question, responses[]} cases loaded from
data/*.json. Complements tests/adversarial_benchmark.py, which is
hand-crafted to stress-test known failure modes.

Run:
    python -m tests.benchmark path/to/cases.json

Each case in the JSON file should look like:
{
  "question": "What happens to water at 100C?",
  "responses": [{"model": "A", "answer": "..."}, {"model": "B", "answer": "..."}]
}
"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine.consensus import analyze_responses  # noqa: E402


def run(path: str):
    with open(path) as f:
        cases = json.load(f)

    for i, case in enumerate(cases, 1):
        print(f"Case {i}: {case.get('question', '(no question given)')}")
        result = analyze_responses(case["responses"])
        print(f"  agree={result['agreements']} contradict={result['contradictions']} "
              f"related={result['related']} different={result['different']} "
              f"confidence={result['confidence']}")
        print()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m tests.benchmark path/to/cases.json")
        sys.exit(1)
    run(sys.argv[1])
