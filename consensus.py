"""
Top-level CONSENSUS API. Thin wrapper around ConsensusAnalyzer that
formats results for the CLI / backend / frontend consumers.
"""
from typing import List, Optional, Dict
from engine.analyzer import ConsensusAnalyzer, AnalysisResult
from engine.reliability import ReliabilityEngine
from engine.evidence import build_evidence_card


def analyze_responses(responses: List[dict], weights: Optional[Dict[str, float]] = None) -> dict:
    """responses: [{"model": str, "answer": str}, ...] -> plain dict,
    JSON-serializable, ready for the frontend or an API response.

    weights: optional {"Model A": 0.9, ...} reliability weights (0-1).
    When given, the result also includes a reliability-weighted
    agreement score/confidence — a WEIGHTING of consensus strength only,
    never a truth judgement (see engine/reliability.py)."""
    reliability = None
    if weights:
        reliability = ReliabilityEngine()
        for model, w in weights.items():
            reliability.set_weight(model, w)

    analyzer = ConsensusAnalyzer(reliability=reliability)
    result: AnalysisResult = analyzer.analyze(responses)
    return {
        "total_responses": result.total_responses,
        "semantic_similarity": result.semantic_similarity,
        "agreements": result.agreements,
        "contradictions": result.contradictions,
        "related": result.related,
        "different": result.different,
        "confidence": result.confidence,
        "reliability_weighted_score": result.reliability_weighted_score,
        "reliability_confidence": result.reliability_confidence,
        "consensus_pattern": result.consensus_pattern,
        "pairwise": [
            {
                "pair": f"{p.model_a} + {p.model_b}",
                "label": p.label,
                "similarity": p.similarity,
                "claim_a": p.claim_a,
                "claim_b": p.claim_b,
                "explanation": p.explanation,
                "evidence": build_evidence_card(p),
            }
            for p in result.pairwise_results
        ],
    }


def format_report(responses: List[dict], weights: Optional[Dict[str, float]] = None) -> str:
    """Human-readable CLI report, mirroring the PRD's UI mockup."""
    data = analyze_responses(responses, weights=weights)
    lines = ["CONSENSUS", "-" * 40, ""]
    for r in responses:
        lines.append(r["model"])
        lines.append(r["answer"])
        lines.append("")
    lines.append("Consensus")
    lines.append("-" * 40)
    lines.append(f"AGREEMENT: {data['agreements']}")
    lines.append(f"CONTRADICTION: {data['contradictions']}")
    lines.append(f"RELATED: {data['related']}")
    lines.append(f"DIFFERENT: {data['different']}")
    lines.append("")
    lines.append(f"Semantic Similarity: {data['semantic_similarity'] * 100:.0f}%")
    lines.append(f"Confidence: {data['confidence']}")
    if data["reliability_weighted_score"] is not None:
        lines.append(
            f"Reliability-weighted agreement: {data['reliability_weighted_score'] * 100:.0f}% "
            f"({data['reliability_confidence']})"
        )
    if data["contradictions"] > 0:
        lines.append("")
        lines.append("\u26a0 Contradiction detected")
    lines.append("")
    for p in data["pairwise"]:
        lines.append(f"{p['pair']}:")
        lines.append(f"  {p['label']}  (similarity {p['similarity']:.2f})")
        lines.append(f"  {p['explanation']}")
        ev = p["evidence"]
        lines.append(
            f"  WHY -> structure={ev['structure']} negation={ev['negation']} "
            f"numeric={ev['numeric']} scope={ev['scope']} antonym={ev['antonym']}"
        )
        lines.append("")
    return "\n".join(lines)
