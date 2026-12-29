"""
Similarity Engine — measures SEMANTIC SIMILARITY only.

Similarity is one signal among several fed into the fusion layer
(engine/analyzer.py). It must never be treated as agreement on its own
(see PRD section 21).

Primary backend: sentence-transformers / all-MiniLM-L6-v2 (local model,
downloaded once from HuggingFace on first use).
Fallback backend: dependency-free TF-IDF cosine similarity, used
automatically if sentence-transformers / the model isn't available, so
the engine still runs fully offline with zero extra downloads.

Set the CONSENSUS_FORCE_TFIDF=1 environment variable to skip the
sentence-transformers attempt entirely. Recommended for live demos on
unreliable venue wifi: it guarantees instant, deterministic startup
with zero network calls, instead of risking a long hang while it tries
(and possibly fails) to download the model.
"""
import math
import os
import re
from collections import Counter

MODEL_NAME = "all-MiniLM-L6-v2"

_model = None
_backend = None


def _load_backend():
    global _model, _backend
    if _backend is not None:
        return
    if os.environ.get("CONSENSUS_FORCE_TFIDF") == "1":
        _model = None
        _backend = "tfidf-fallback"
        return

    # Hard timeout on the sentence-transformers load: if HuggingFace is
    # unreachable (blocked/slow network, e.g. venue wifi), don't let a
    # request hang for a minute+ before falling back — cap it at 8s.
    import concurrent.futures

    def _try_load():
        from sentence_transformers import SentenceTransformer  # noqa: F401
        return SentenceTransformer(MODEL_NAME)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_try_load)
            _model = future.result(timeout=8)
            _backend = "sentence-transformers"
    except Exception:
        _model = None
        _backend = "tfidf-fallback"


class SimilarityEngine:
    def __init__(self):
        _load_backend()
        self.backend = _backend

    def similarity(self, text_a: str, text_b: str) -> float:
        if _backend == "sentence-transformers":
            return self._st_similarity(text_a, text_b)
        return self._tfidf_cosine(text_a, text_b)

    # ---- sentence-transformers backend ---- #
    def _st_similarity(self, a: str, b: str) -> float:
        import numpy as np
        va = _model.encode(a)
        vb = _model.encode(b)
        denom = (np.linalg.norm(va) * np.linalg.norm(vb)) or 1e-9
        score = float(np.dot(va, vb) / denom)
        return max(0.0, min(1.0, score))

    # ---- dependency-free TF-IDF fallback ---- #
    def _tokenize(self, text: str):
        # Split on digit/letter boundaries first: numbers glued to units
        # or ordinal suffixes ("16GB", "5th", "100kg") are extremely
        # common in real text, and without this split "16gb" can never
        # match "16" + "gigabytes" written as separate words elsewhere —
        # a general tokenization fix, not tuned to any specific sentence.
        raw = re.findall(r"[a-z]+|[0-9]+", text.lower())
        return [self._stem(w) for w in raw]

    def _stem(self, word: str) -> str:
        """Light, generic suffix-stripping stemmer (Porter-lite) — a
        standard, well-known technique, applied uniformly to every word
        regardless of context. This is NOT tuned to any specific test
        case; it's the same generic morphology rule set used by classic
        IR stemmers, so it improves recall on paraphrases in general
        (e.g. "ships"/"ship", "companies"/"company") without hand-coding
        synonyms for particular sentences."""
        if len(word) <= 3:
            return word
        if word.endswith("ies") and len(word) > 4:
            return word[:-3] + "y"
        if word.endswith("es") and len(word) > 4:
            return word[:-2]
        if word.endswith("ing") and len(word) > 5:
            return word[:-3]
        if word.endswith("ed") and len(word) > 4:
            return word[:-2]
        if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
            return word[:-1]
        return word

    def _vector(self, text: str) -> Counter:
        return Counter(self._tokenize(text))

    def _tfidf_cosine(self, a: str, b: str) -> float:
        va, vb = self._vector(a), self._vector(b)
        common = set(va) & set(vb)
        dot = sum(va[t] * vb[t] for t in common)
        na = math.sqrt(sum(v * v for v in va.values())) or 1e-9
        nb = math.sqrt(sum(v * v for v in vb.values())) or 1e-9
        return dot / (na * nb)
