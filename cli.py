"""
Quick CLI for CONSENSUS. Reads a JSON file of {"model", "answer"} objects
and prints the formatted report (mirrors the PRD's UI mockup).

Usage:
    python cli.py path/to/responses.json

responses.json (weights are optional):
{
  "responses": [
    {"model": "Model A", "answer": "Water boils at 100 degrees Celsius."},
    {"model": "Model B", "answer": "Water boils at 90 degrees Celsius."}
  ],
  "weights": {"Model A": 0.9, "Model B": 0.6}
}

A plain list (no "responses"/"weights" wrapper) also still works:
[
  {"model": "Model A", "answer": "..."},
  {"model": "Model B", "answer": "..."}
]
"""
import json
import sys

from engine.consensus import format_report


def main():
    if len(sys.argv) != 2:
        print("Usage: python cli.py path/to/responses.json")
        sys.exit(1)

    with open(sys.argv[1]) as f:
        payload = json.load(f)

    if isinstance(payload, dict):
        responses = payload.get("responses", [])
        weights = payload.get("weights")
    else:
        responses = payload
        weights = None

    print(format_report(responses, weights=weights))


if __name__ == "__main__":
    main()
