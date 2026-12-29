# CONSENSUS

**By Samyak Nitin Gugale** — student builder from Ahilyanagar, Maharashtra, India.

CONSENSUS is an AI reliability / consensus engine that checks whether multiple AI model answers agree with each other, measures consistency and evidence, and flags unreliable outputs instead of trusting a single confident answer.

🏆 **1st place among 195 projects at Techno Mutation.**

## What it does
- Runs the same question through multiple models / checks
- Measures agreement, consistency and reliability between answers
- Uses evidence and equation checks to catch contradictions
- Benchmarks: adversarial benchmark, real-world benchmark, 200-case benchmark

## Run it
```bash
pip install -r requirements.txt
python cli.py
```
Or open `index.html` for the web UI.

## Tests
```bash
pytest test_consensus.py test_equation.py test_reliability.py
```

## Author
Samyak Nitin Gugale
- Portfolio: https://samyakgugale.pages.dev/
- LinkedIn: https://www.linkedin.com/in/samyak-gugale-5b4487386/
- X: https://x.com/GugaleSamyak777

MIT License.
