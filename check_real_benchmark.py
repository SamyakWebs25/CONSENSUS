"""
Run the adversarial benchmark on whichever similarity backend is ACTUALLY
active on this machine (sentence-transformers if installed + reachable,
otherwise the TF-IDF fallback) and print both the backend name and the
real score plainly.

This exists because the development sandbox used to build this project
has no route to huggingface.co, so every number produced there was
measured on the crude TF-IDF fallback only. Run this on your own machine
(normal internet) to see the real production number.

Usage:
    pip install -r requirements.txt
    python -m tests.check_real_benchmark
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine.similarity import SimilarityEngine
from tests.adversarial_benchmark_v2 import run_pairs  # noqa: E402

if __name__ == "__main__":
    eng = SimilarityEngine()
    print(f"Similarity backend actually in use: {eng.backend}")
    if eng.backend != "sentence-transformers":
        print(
            "NOTE: this is still the fallback, not the real embedding model. "
            "Check your internet connection / that sentence-transformers "
            "installed correctly (see requirements.txt)."
        )
    print()
    run_pairs()
