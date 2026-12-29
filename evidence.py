"""
Evidence Engine.

Two distinct things live here, on purpose:

1. `EvidenceEngine.retrieve` — EXTERNAL evidence retrieval (web/DB lookups
   to support a claim). This remains a planned future extension and is
   NOT part of CONSENSUS's core local-first pipeline (PRD section 19),
   so it still raises NotImplementedError.

2. `build_evidence_card` — LOCAL "why" evidence: a structured breakdown
   of which internal signal (structure / negation / numeric / scope /
   antonym / similarity) actually drove a verdict. This uses nothing
   but data CONSENSUS already computed itself, so it's wired into the
   core pipeline (PRD section 5 / Phase 5, "Explainability").
"""
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Evidence:
    source: str
    snippet: str
    quality: Optional[float] = None


class EvidenceEngine:
    def retrieve(self, claim_text: str) -> List[Evidence]:
        raise NotImplementedError(
            "Evidence retrieval is a planned future extension and is not "
            "part of the core local-first CONSENSUS pipeline yet."
        )


def build_evidence_card(pair) -> dict:
    """pair: an engine.analyzer.PairResult. Returns a JSON-serializable
    'why' breakdown for the demo UI, e.g.:

        {
          "verdict": "CONTRADICT",
          "similarity_pct": 58,
          "structure": "REVERSED",
          "negation": "NONE",
          "numeric": "NONE",
          "scope": "NONE",
          "antonym": "NONE",
          "reason": "...",
        }
    """
    signals = pair.signals or {}
    return {
        "verdict": pair.label,
        "similarity_pct": round(signals.get("similarity", pair.similarity) * 100),
        "structure": signals.get("structure", "UNKNOWN"),
        "negation": signals.get("negation", "NONE"),
        "numeric": signals.get("numeric", "NONE"),
        "scope": signals.get("scope", "NONE"),
        "antonym": signals.get("antonym", "NONE"),
        "equation": signals.get("equation", "NONE"),
        "equation_detail": signals.get("equation_detail"),
        "reason": pair.explanation,
        "triple_a": signals.get("triple_a"),
        "triple_b": signals.get("triple_b"),
        "highlight": signals.get("highlight"),
    }
