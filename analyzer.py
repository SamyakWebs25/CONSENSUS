"""
Integrated Analyzer — the fusion / reasoning layer.

Combines ClaimEngine + SimilarityEngine + RelationEngine into a single
multi-signal classification: AGREE / CONTRADICT / RELATED / DIFFERENT.

Explicitly NOT this:

    if similarity > 0.8: AGREE

See PRD section 21 for why. Structural + negation + numeric signals are
checked BEFORE falling back to similarity, and similarity is only ever
used to confirm/refine, never as the sole decision.
"""
from dataclasses import dataclass, field
from itertools import combinations
from typing import List, Optional
import re

from engine.consistency import ClaimEngine, Claim, NEGATION_WORDS
from engine.relation import RelationEngine
from engine.similarity import SimilarityEngine
from engine.reliability import ReliabilityEngine
from engine.equation import compare_equations

AGREE = "AGREE"
CONTRADICT = "CONTRADICT"
RELATED = "RELATED"
DIFFERENT = "DIFFERENT"


def _format_equation_value(value) -> str:
    """Single float for one-answer problems, LIST of floats for
    multi-root answers. The float spec ':g' raises TypeError on a list
    (verified: it crashed the whole request on a quadratic), so handle
    both shapes explicitly."""
    if isinstance(value, (list, tuple)):
        return "{" + ", ".join(f"{v:g}" for v in value) + "}"
    return f"{value:g}"

# Similarity thresholds — tiebreakers only, never the primary decision.
SIM_HIGH = 0.62
SIM_MODERATE = 0.42

# Scope / exception detection (Phase 2): catches cases like
# "Mango is yellow, but red in Japan" vs "Mango is yellow everywhere",
# where similarity and basic relation matching both miss the conflict.
ABSOLUTE_MARKERS = {
    "everywhere", "always", "entirely", "universally", "completely",
    "invariably", "without exception", "in all cases", "all the world",
    "all over the world", "worldwide", "globally", "the whole world",
    "everywhere in the world",
}
EXCEPTION_MARKERS = {
    "but", "however", "except", "excluding", "though", "although",
    "aside from", "apart from",
}
HEDGE_MARKERS = {"usually", "generally", "typically", "mostly", "often", "normally"}

# A claim naming a specific place ("in Japan", "in southasia") is itself
# implicitly scope-limiting, even with no "but"/"however" — found via
# testing "mango is red in southasia" vs "mango is yellow all the world",
# which the explicit exception-marker check alone missed.
LOCATION_WORDS = {
    "japan", "china", "india", "africa", "asia", "europe", "america",
    "australia", "southasia", "south asia", "usa", "uk", "canada",
    "brazil", "russia", "mexico", "france", "germany", "italy", "spain",
    "korea", "taiwan", "thailand", "vietnam", "indonesia", "pakistan",
    "bangladesh", "nepal", "sri lanka",
}
_LOCATION_PATTERN = re.compile(
    r"\bin\s+(" + "|".join(sorted(LOCATION_WORDS, key=len, reverse=True)) + r")\b"
)


def _has_location_scope(text: str) -> bool:
    return bool(_LOCATION_PATTERN.search(text.lower()))


def _scope_signal(text_a: str, text_b: str):
    """Returns (signal, detail) where signal is 'CONFLICT', 'COMPATIBLE',
    or None, and detail carries the specific matched phrases so the
    explanation can name them (e.g. "allows an exception (in Japan)")
    instead of just stating the verdict."""
    la, lb = text_a.lower(), text_b.lower()
    a_exc_marker = next((m for m in EXCEPTION_MARKERS if m in la), None)
    b_exc_marker = next((m for m in EXCEPTION_MARKERS if m in lb), None)
    a_loc = _LOCATION_PATTERN.search(la)
    b_loc = _LOCATION_PATTERN.search(lb)
    # A location only counts as an implicit exception ("red in Japan") when
    # it's NOT also just the shared setting both claims are about ("in
    # India" appearing in both) -- otherwise every pair of sentences that
    # merely mention the same country gets misread as a scope conflict.
    if a_loc and b_loc and a_loc.group(1) == b_loc.group(1):
        a_loc = None
        b_loc = None
    a_exc = bool(a_exc_marker) or bool(a_loc)
    b_exc = bool(b_exc_marker) or bool(b_loc)
    a_abs_marker = next((m for m in ABSOLUTE_MARKERS if m in la), None)
    b_abs_marker = next((m for m in ABSOLUTE_MARKERS if m in lb), None)
    a_abs, b_abs = bool(a_abs_marker), bool(b_abs_marker)
    a_hedge = any(m in la for m in HEDGE_MARKERS)
    b_hedge = any(m in lb for m in HEDGE_MARKERS)

    def phrase(marker, loc_match):
        if marker:
            return marker
        if loc_match:
            return f"in {loc_match.group(1)}"
        return "an exception"

    # One side makes an unqualified absolute claim; the other explicitly
    # carves out an exception the absolute claim doesn't allow for.
    if a_abs and not a_exc and b_exc and not b_abs:
        return "CONFLICT", {
            "exception_side": "B", "exception_phrase": phrase(b_exc_marker, b_loc),
            "absolute_side": "A", "absolute_phrase": a_abs_marker,
        }
    if b_abs and not b_exc and a_exc and not a_abs:
        return "CONFLICT", {
            "exception_side": "A", "exception_phrase": phrase(a_exc_marker, a_loc),
            "absolute_side": "B", "absolute_phrase": b_abs_marker,
        }

    # A strong carve-out ("except", "excluding") on one side only, with the
    # other side stating the claim without any qualification.
    strong = ("except", "excluding", "other than", "apart from", "barring")
    a_s = next((m for m in strong if re.search(r"\b" + m + r"\b", la)), None)
    b_s = next((m for m in strong if re.search(r"\b" + m + r"\b", lb)), None)
    if a_s and not b_exc and not b_hedge:
        return "CONFLICT", {"exception_side": "A", "exception_phrase": a_s,
                            "absolute_side": "B", "absolute_phrase": "no exception stated"}
    if b_s and not a_exc and not a_hedge:
        return "CONFLICT", {"exception_side": "B", "exception_phrase": b_s,
                            "absolute_side": "A", "absolute_phrase": "no exception stated"}

    # Both sides acknowledge an exception/hedge and neither claims
    # universality -> the scope is compatible, not a disagreement.
    if (a_exc or a_hedge) and (b_exc or b_hedge) and not a_abs and not b_abs:
        return "COMPATIBLE", {}

    return None, {}


@dataclass
class PairResult:
    model_a: str
    model_b: str
    claim_a: str
    claim_b: str
    label: str
    similarity: float
    explanation: str
    signals: dict = field(default_factory=dict)


@dataclass
class AnalysisResult:
    total_responses: int
    semantic_similarity: float
    agreements: int
    contradictions: int
    related: int
    different: int
    confidence: str
    pairwise_results: List[PairResult] = field(default_factory=list)
    reliability_weighted_score: Optional[float] = None
    reliability_confidence: Optional[str] = None
    consensus_pattern: Optional[str] = None


def _tokenize_display(text: str):
    """Splits text into display tokens (words keep their original casing/
    punctuation position, punctuation marks are separate tokens) so the
    highlighted output still reads naturally."""
    return re.findall(r"[A-Za-z][A-Za-z']*|\d[\dA-Za-z]*|[.,!?;:]", text)


def _clean_stem(tok: str, claims_engine: ClaimEngine):
    core = re.sub(r"[^a-z0-9]", "", tok.lower())
    if not core:
        return None
    return claims_engine._stem(core)


_HIGHLIGHT_STOPWORDS = {
    "the", "a", "an", "is", "was", "were", "are", "this", "that", "of",
    "to", "in", "on", "with", "and", "or", "but", "it", "its", "for",
}


def build_highlight_spans(text_a, text_b, claims_engine, rel_a, rel_b,
                           structure, claim_signals, scope_detail, antonym_words):
    """Returns {"a": [...], "b": [...]} -- per-token spans for the two
    displayed claim strings, each tagged 'match' (green, shared content
    word), 'conflict' (red, the specific word(s) that drove the verdict),
    or 'none'. Built entirely from signals already computed elsewhere --
    this never re-analyzes anything, just visualizes it."""
    tokens_a = _tokenize_display(text_a)
    tokens_b = _tokenize_display(text_b)

    stems_a = {_clean_stem(t, claims_engine) for t in tokens_a}
    stems_b = {_clean_stem(t, claims_engine) for t in tokens_b}
    stems_a.discard(None)
    stems_b.discard(None)
    shared = (stems_a & stems_b) - _HIGHLIGHT_STOPWORDS

    conflict_a, conflict_b = set(), set()

    def add_phrase(phrase, target):
        if not phrase:
            return
        for w in phrase.split():
            s = _clean_stem(w, claims_engine)
            if s:
                target.add(s)

    if structure == "REVERSED":
        add_phrase(rel_a.subject, conflict_a)
        add_phrase(rel_a.object, conflict_a)
        add_phrase(rel_b.subject, conflict_b)
        add_phrase(rel_b.object, conflict_b)

    if claim_signals.get("negation_mismatch"):
        for tok in tokens_a:
            if re.sub(r"[^a-z]", "", tok.lower()) in NEGATION_WORDS:
                s = _clean_stem(tok, claims_engine)
                if s:
                    conflict_a.add(s)
        for tok in tokens_b:
            if re.sub(r"[^a-z]", "", tok.lower()) in NEGATION_WORDS:
                s = _clean_stem(tok, claims_engine)
                if s:
                    conflict_b.add(s)

    if antonym_words and antonym_words != (None, None):
        wa, wb = antonym_words
        if wa:
            conflict_a.add(wa)
        if wb:
            conflict_b.add(wb)

    if scope_detail:
        side_map = {"A": conflict_a, "B": conflict_b}
        exc_side = side_map.get(scope_detail.get("exception_side"))
        abs_side = side_map.get(scope_detail.get("absolute_side"))
        if exc_side is not None:
            add_phrase(scope_detail.get("exception_phrase"), exc_side)
        if abs_side is not None:
            add_phrase(scope_detail.get("absolute_phrase"), abs_side)

    if claim_signals.get("numbers_conflict"):
        for tok in tokens_a:
            if re.search(r"\d", tok):
                s = _clean_stem(tok, claims_engine)
                if s:
                    conflict_a.add(s)
        for tok in tokens_b:
            if re.search(r"\d", tok):
                s = _clean_stem(tok, claims_engine)
                if s:
                    conflict_b.add(s)

    def build_side(tokens, conflict_set):
        spans = []
        for tok in tokens:
            s = _clean_stem(tok, claims_engine)
            if s and s in conflict_set:
                cls = "conflict"
            elif s and s in shared:
                cls = "match"
            else:
                cls = "none"
            spans.append({"text": tok, "cls": cls})
        return spans

    return {"a": build_side(tokens_a, conflict_a), "b": build_side(tokens_b, conflict_b)}


class ConsensusAnalyzer:
    def __init__(self, reliability: Optional[ReliabilityEngine] = None):
        self.claims_engine = ClaimEngine()
        self.relation_engine = RelationEngine()
        self.similarity_engine = SimilarityEngine()
        self.reliability = reliability

    # ------------------------------------------------------------------ #
    def analyze(self, responses: List[dict]) -> AnalysisResult:
        self._validate(responses)

        pairwise: List[PairResult] = []
        for ra, rb in combinations(responses, 2):
            pairwise.append(self._compare_responses(ra, rb))

        labels = [p.label for p in pairwise]
        agreements = labels.count(AGREE)
        contradictions = labels.count(CONTRADICT)
        related = labels.count(RELATED)
        different = labels.count(DIFFERENT)

        avg_sim = sum(p.similarity for p in pairwise) / len(pairwise) if pairwise else 0.0
        confidence = self._confidence(len(responses), agreements, contradictions, related, different)

        reliability_score = None
        reliability_confidence = None
        if self.reliability is not None and pairwise:
            reliability_score, reliability_confidence = self._reliability_weighted(pairwise)

        return AnalysisResult(
            total_responses=len(responses),
            semantic_similarity=round(avg_sim, 4),
            agreements=agreements,
            contradictions=contradictions,
            related=related,
            different=different,
            confidence=confidence,
            pairwise_results=pairwise,
            reliability_weighted_score=reliability_score,
            reliability_confidence=reliability_confidence,
            consensus_pattern=self._consensus_pattern(responses, pairwise),
        )

    # ------------------------------------------------------------------ #
    def _consensus_pattern(self, responses: List[dict], pairwise: List[PairResult]) -> Optional[str]:
        """A one-line, judge-readable summary of the AGREE/CONTRADICT
        clustering across 3+ responses — the 'Phase 4' killer-demo line,
        e.g. '2 models agree; 1 model contradicts them (reversed relationship).'
        Only meaningful for 3+ responses; returns None for a single pair."""
        n = len(responses)
        if n < 3 or not pairwise:
            return None

        names = [r["model"] for r in responses]
        agree_pairs = {frozenset((p.model_a, p.model_b)) for p in pairwise if p.label == AGREE}

        # Union-find over "agree" edges to find the largest agreeing cluster.
        parent = {name: name for name in names}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry

        for pair in agree_pairs:
            x, y = tuple(pair)
            union(x, y)

        clusters = {}
        for name in names:
            clusters.setdefault(find(name), []).append(name)
        largest = max(clusters.values(), key=len)
        outliers = [m for m in names if m not in largest]

        if len(largest) == n:
            return f"All {n} models agree — HIGH confidence."

        contradiction_reason = None
        if outliers:
            for p in pairwise:
                if (p.model_a in largest and p.model_b in outliers) or (p.model_b in largest and p.model_a in outliers):
                    if p.label == CONTRADICT:
                        structure = p.signals.get("structure")
                        if structure == "REVERSED":
                            contradiction_reason = "reversed relationship"
                        elif p.signals.get("scope") == "CONFLICT":
                            contradiction_reason = "scope/exception conflict"
                        elif p.signals.get("numeric") in ("CONFLICT", "COINCIDENTAL"):
                            contradiction_reason = "numeric conflict"
                        else:
                            contradiction_reason = "contradicts the majority"
                        break

        outlier_txt = ", ".join(outliers)
        if contradiction_reason:
            return (
                f"{len(largest)} model(s) agree on the same claim; "
                f"{len(outliers)} ({outlier_txt}) diverge — {contradiction_reason}."
            )
        return (
            f"{len(largest)} model(s) agree on the same claim; "
            f"{len(outliers)} ({outlier_txt}) diverge."
        )

    # ------------------------------------------------------------------ #
    def _reliability_weighted(self, pairwise: List[PairResult]):
        """Weight each pairwise verdict by the product of the two models'
        reliability weights, then express agreement as a fraction of the
        total weight in play. This is a WEIGHTING of consensus strength
        only — it never declares any claim true (PRD section 22)."""
        total_weight = 0.0
        agree_weight = 0.0
        contradict_weight = 0.0
        for p in pairwise:
            w = self.reliability.get_weight(p.model_a) * self.reliability.get_weight(p.model_b)
            total_weight += w
            if p.label == AGREE:
                agree_weight += w
            elif p.label == CONTRADICT:
                contradict_weight += w

        if total_weight == 0:
            return 0.0, "LOW"

        score = round(agree_weight / total_weight, 4)
        if contradict_weight > 0:
            conf = "LOW"
        elif score >= 0.99:
            conf = "HIGH"
        elif score >= 0.5:
            conf = "MODERATE"
        else:
            conf = "LOW"
        return score, conf

    # ------------------------------------------------------------------ #
    def compare_texts(self, text_a: str, text_b: str) -> PairResult:
        """Convenience entry point for two raw strings (used heavily by
        the adversarial benchmark)."""
        return self._compare_responses(
            {"model": "A", "answer": text_a}, {"model": "B", "answer": text_b}
        )

    # ------------------------------------------------------------------ #
    def _compare_responses(self, resp_a: dict, resp_b: dict) -> PairResult:
        claims_a = self.claims_engine.extract_claims(resp_a["answer"])
        claims_b = self.claims_engine.extract_claims(resp_b["answer"])

        if not claims_a or not claims_b:
            return PairResult(
                resp_a["model"], resp_b["model"], resp_a["answer"], resp_b["answer"],
                DIFFERENT, 0.0, "One or both responses contained no extractable claims.",
            )

        # Find the claim pair with highest similarity -> the "matched"
        # dominant claim comparison between the two responses.
        best = None
        for ca in claims_a:
            for cb in claims_b:
                sim = self.similarity_engine.similarity(ca.normalized, cb.normalized)
                if best is None or sim > best[0]:
                    best = (sim, ca, cb)

        sim, claim_a, claim_b = best
        label, explanation, signals = self._classify(claim_a, claim_b, sim)

        return PairResult(
            model_a=resp_a["model"],
            model_b=resp_b["model"],
            claim_a=claim_a.text,
            claim_b=claim_b.text,
            label=label,
            similarity=round(sim, 4),
            explanation=explanation,
            signals=signals,
        )

    # ------------------------------------------------------------------ #
    def _classify(self, a: Claim, b: Claim, sim: float):
        claim_signals = self.claims_engine.compare_claims(a, b)
        # Pass the RAW text (not .normalized) to relation extraction.
        # .normalized lowercases and strips all apostrophes for the
        # similarity/negation engines' benefit, but that actively harms
        # spaCy's dependency parser -- e.g. stripping "'s" turns "Corp's"
        # into "Corps", changing how it tags possessives and downstream
        # object roles (verified: this alone silently broke reversed-
        # transaction detection on ditransitive sentences like "pay X a
        # settlement"). The heuristic fallback already does its own
        # lowercasing/punctuation-stripping internally, so it behaves
        # identically either way -- only spaCy actually needs the raw text.
        rel_a = self.relation_engine.extract(a.text)
        rel_b = self.relation_engine.extract(b.text)
        rel_cmp = self.relation_engine.compare(rel_a, rel_b)
        scope, scope_detail = _scope_signal(a.text, b.text)
        antonym_words = self.claims_engine._antonym_conflict_words(a, b)
        equation_label, equation_detail = compare_equations(a.text, b.text)

        # Evidence-layer signal snapshot, independent of which branch below
        # ends up deciding the verdict — this is what the frontend "WHY"
        # breakdown and evidence.py's local evidence card render.
        signals = {
            "similarity": round(sim, 4),
            "structure": rel_cmp,
            "negation": "CONFLICT" if claim_signals["negation_mismatch"] else "NONE",
            "numeric": (
                "CONFLICT" if claim_signals["numbers_conflict"]
                else "COINCIDENTAL" if claim_signals["same_numbers_different_context"]
                else "NONE"
            ),
            "scope": scope or "NONE",
            "antonym": "CONFLICT" if claim_signals["antonym_conflict"] else "NONE",
            "equation": equation_label,
            "equation_detail": equation_detail,
            "triple_a": {"subject": rel_a.subject, "predicate": rel_a.predicate, "object": rel_a.object, "negated": rel_a.negated},
            "triple_b": {"subject": rel_b.subject, "predicate": rel_b.predicate, "object": rel_b.object, "negated": rel_b.negated},
            "highlight": build_highlight_spans(
                a.text, b.text, self.claims_engine, rel_a, rel_b,
                rel_cmp, claim_signals, scope_detail, antonym_words,
            ),
        }

        def done(label, explanation):
            return label, explanation, signals

        # 0. A mismatched final numeric answer to what's evidently the
        #    same equation is as unambiguous as a contradiction gets --
        #    arithmetic doesn't care about phrasing, so this outranks
        #    every text-based signal, including structural reversal.
        if equation_label == "CONFLICT":
            return done(CONTRADICT, (
                f"A's final answer: {equation_detail['a_equation']} "
                f"(evaluates to {_format_equation_value(equation_detail['a_value'])}). "
                f"B's final answer: {equation_detail['b_equation']} "
                f"(evaluates to {_format_equation_value(equation_detail['b_value'])}). "
                "These are different numeric results, regardless of how "
                "similar the surrounding wording is."
            ))

        # 0b. Symmetric case: the same final numeric answer to the same
        #     equation is genuine agreement, even if the reasoning text
        #     around it reads very differently -- for a math problem, the
        #     answer matching IS the agreement that matters, not prose
        #     similarity. (Mirrors the CONFLICT case above; this is the
        #     "does it work with math" capability a hackathon judge asked
        #     about directly -- verified end-to-end via sympy, see
        #     engine/equation.py for the two-gate security design.)
        if equation_label == "MATCH":
            return done(AGREE, (
                f"Both arrive at the same final answer "
                f"({_format_equation_value(equation_detail['a_value'])}), regardless of "
                f"differences in the surrounding wording."
            ))

        # 1. Structural reversal is an unambiguous contradiction.
        if rel_cmp == "REVERSED":
            return done(CONTRADICT, (
                f"A: {rel_a.subject} → {rel_a.predicate} → {rel_a.object}. "
                f"B: {rel_b.subject} → {rel_b.predicate} → {rel_b.object}. "
                "The subject and object are swapped between the two claims, "
                "so despite describing the same relationship, they contradict "
                "each other."
            ))

        # 1b. Scope / exception conflict — an absolute ("everywhere",
        # "always") claim against one that explicitly carves out an
        # exception, or two claims that both acknowledge the same
        # exception and neither over-generalizes.
        if scope == "CONFLICT":
            return done(CONTRADICT, (
                f"Response {scope_detail['exception_side']} allows an exception "
                f"({scope_detail['exception_phrase']}). Response {scope_detail['absolute_side']} "
                f"makes an absolute claim (\"{scope_detail['absolute_phrase']}\"). "
                "Therefore the responses are inconsistent."
            ))
        if scope == "COMPATIBLE":
            return done(AGREE, (
                "Both claims acknowledge the same exception or scope, and "
                "neither asserts an absolute claim that would conflict with it."
            ))

        # 1c. Antonym / opposite-direction conflict — catches contradictions
        # phrased without an explicit negation word (e.g. "safe" vs
        # "poses risks", "increased" vs "decreased").
        if claim_signals["antonym_conflict"] and sim >= SIM_MODERATE:
            return done(CONTRADICT, (
                "The claims share substantial topical overlap but assert "
                "opposite outcomes or directions."
            ))

        # 2. Same number(s), different underlying property -> coincidental,
        #    not agreement and not a numeric contradiction.
        if claim_signals["same_numbers_different_context"]:
            return done(DIFFERENT, (
                "The same number appears in both claims, but it refers to "
                "a different property in each — this is coincidental, not agreement."
            ))

        # 3. Genuine numeric conflict (same context, different values).
        if claim_signals["numbers_conflict"]:
            return done(CONTRADICT, (
                "The claims concern the same property but report different numeric values."
            ))

        # 4. Negation mismatch with substantial lexical/semantic overlap.
        if claim_signals["negation_mismatch"] and sim >= SIM_MODERATE:
            return done(CONTRADICT, (
                "The claims are about the same subject, but one is negated "
                "and the other is not."
            ))

        # 5. Structural agreement (same/synonymous predicate, same entities)
        #    -> AGREE. Checked before any pure-similarity shortcut.
        if rel_cmp == "SAME":
            return done(AGREE, "Both claims express essentially the same proposition.")

        # 6. Same entities, different predicate/property -> RELATED. This
        #    takes priority over raw similarity: two claims about the same
        #    entities but different actions (e.g. "acquired" vs "invested")
        #    can be lexically very similar without agreeing.
        #    Only SAME_ENTITIES_DIFF_PREDICATE gets this priority -- it
        #    requires the FULL entity set (subject AND object) to match
        #    exactly, so it's a confident signal. PARTIAL_OVERLAP requires
        #    only ONE shared entity, which is too weak to block a genuine
        #    high-similarity paraphrase: e.g. "water cannot exist as a
        #    liquid..." vs "...unable to remain liquid..." only share the
        #    "water" subject after an imperfect object extraction, but are
        #    a true paraphrase that should still win via similarity below.
        if rel_cmp == "SAME_ENTITIES_DIFF_PREDICATE":
            return done(RELATED, (
                "The claims concern the same entities/topic but describe "
                "different relationships or properties."
            ))

        # 7. Structure was inconclusive (UNKNOWN, DIFFERENT from a
        #    failed/partial extraction, or only weakly PARTIAL_OVERLAP)
        #    but the texts are highly similar -> treat as a paraphrase ->
        #    AGREE.
        #    Exception: if relation extraction actually SUCCEEDED on
        #    both sides (both got a real subject) and still confidently
        #    says DIFFERENT, that's a real negative signal, not a parse
        #    failure — don't let raw text similarity overrule it. E.g.
        #    "Some employees work remotely." vs "All employees work
        #    remotely." are ~75% textually similar but assert different
        #    quantifier scope; relation extraction correctly tells them
        #    apart, so it should win over the similarity shortcut here.
        # Only trust a "confident DIFFERENT" override when spaCy's real
        # dependency parse produced the subjects — the regex heuristic
        # fallback's subject extraction is crude enough (e.g. "water
        # exist", "under" as a subject) that a non-empty result there
        # isn't a meaningful confidence signal, and blocking the AGREE
        # fallback on it breaks genuine paraphrases like double-negative
        # equivalents ("cannot X" == "is unable to X").
        confident_different = (
            rel_cmp == "DIFFERENT"
            and rel_a.subject and rel_b.subject
            and self.relation_engine.backend == "spacy"
        )
        if sim >= SIM_HIGH and not claim_signals["negation_mismatch"] and not confident_different:
            return done(AGREE, "Both claims express essentially the same proposition.")

        # 7b. PARTIAL_OVERLAP that didn't clear the high-similarity bar
        #     above falls back to RELATED -- same outcome as before for
        #     genuinely different-but-related claims, just checked after
        #     giving a true paraphrase a chance to win on similarity first.
        if rel_cmp == "PARTIAL_OVERLAP":
            return done(RELATED, (
                "The claims concern the same entities/topic but describe "
                "different relationships or properties."
            ))

        # 8. Moderate similarity fallback -> RELATED.
        if sim >= SIM_MODERATE:
            return done(RELATED, "The claims share some topical overlap but express different information.")

        # 9. Otherwise -> unrelated.
        return done(DIFFERENT, "The claims discuss substantially different subjects.")

    # ------------------------------------------------------------------ #
    def _confidence(self, n_responses, agreements, contradictions, related, different) -> str:
        total = agreements + contradictions + related + different
        if total == 0:
            return "LOW"
        if contradictions > 0:
            return "LOW"
        if agreements == total:
            return "HIGH"
        if agreements / total >= 0.5:
            return "MODERATE"
        return "LOW"

    def _validate(self, responses: List[dict]):
        if not responses or len(responses) < 2:
            raise ValueError("At least two responses are required for consensus analysis.")
        for r in responses:
            if "model" not in r or "answer" not in r:
                raise ValueError("Each response must have 'model' and 'answer' keys.")
            if not isinstance(r["answer"], str) or not r["answer"].strip():
                raise ValueError(f"Response from '{r.get('model')}' has empty answer.")
