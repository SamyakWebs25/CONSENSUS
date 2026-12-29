"""
Claim Engine — normalizes text into Claims and computes low-level
claim-vs-claim signals (negation mismatch, numeric conflicts).

This module does NOT decide AGREE/CONTRADICT/RELATED/DIFFERENT — that
fusion happens in engine/analyzer.py. This module only produces signals.
"""
import re
from dataclasses import dataclass, field
from typing import List

NEGATION_WORDS = {
    "not", "no", "never", "cannot", "cant", "wont", "doesnt", "dont",
    "didnt", "isnt", "arent", "wasnt", "werent", "unable", "without",
    "none", "neither", "nor", "hardly", "barely", "fails", "failed",
}

EDGE_STOPWORDS = {
    "the", "a", "an", "around", "in", "at", "to", "of", "by", "on",
    "under", "over", "with", "its", "this", "these", "those",
}

# Stem-level antonym/opposite-direction pairs. Catches contradictions that
# use no negation word at all (e.g. "safe" vs "poses risks", "increased"
# vs "decreased", "invest" vs "avoid").
ANTONYM_STEM_PAIRS = [
    frozenset({"increas", "decreas"}),
    frozenset({"safe", "risk"}),
    frozenset({"safe", "danger"}),
    frozenset({"invest", "avoid"}),
    frozenset({"improve", "worsen"}),
    frozenset({"improve", "harm"}),
    frozenset({"support", "oppos"}),
    frozenset({"approve", "reject"}),
    frozenset({"benefit", "harm"}),
    frozenset({"gain", "loss"}),
    frozenset({"legal", "illegal"}),
    frozenset({"rise", "fall"}),
    frozenset({"grow", "shrink"}),
    frozenset({"expand", "reduc"}),
    frozenset({"prohibit", "permit"}),
    frozenset({"prohibit", "allow"}),
    frozenset({"forbid", "allow"}),
    frozenset({"forbid", "permit"}),
    frozenset({"authoriz", "deni"}),
    frozenset({"accept", "reject"}),
    frozenset({"accept", "refus"}),
    frozenset({"approv", "den"}),
    frozenset({"confirm", "disprov"}),
    frozenset({"confirm", "refut"}),
    frozenset({"improv", "wors"}),
    frozenset({"improv", "deteriorat"}),
    frozenset({"grew", "shr"}),
    frozenset({"grow", "declin"}),
    frozenset({"gain", "lose"}),
    frozenset({"lock", "unlock"}),
    frozenset({"correct", "incorrect"}),
    frozenset({"valid", "invalid"}),
    frozenset({"rais", "lower"}),
    frozenset({"higher", "lower"}),
    frozenset({"inflat", "deflat"}),
    frozenset({"enabl", "disabl"}),
    frozenset({"includ", "exclud"}),
    frozenset({"guilty", "innocent"}),
    frozenset({"effective", "ineffective"}),
    frozenset({"liable", "immune"}),
    frozenset({"profit", "loss"}),
    frozenset({"strong", "weak"}),
    frozenset({"fast", "slow"}),
    frozenset({"cheap", "expensive"}),
    frozenset({"success", "failure"}),
    frozenset({"success", "fail"}),
    frozenset({"alive", "dead"}),
    frozenset({"present", "absent"}),
    frozenset({"possible", "impossible"}),
    frozenset({"cause", "prevent"}),
    frozenset({"hir$", "fir$"}),
    frozenset({"hire$", "fire$"}),
    frozenset({"hir$", "fire$"}),
    frozenset({"hire$", "fir$"}),
    frozenset({"won$", "lost$"}),
    frozenset({"win$", "lose$"}),
    frozenset({"win$", "defeat"}),
    frozenset({"gain", "lost$"}),
    frozenset({"rose$", "fell$"}),
    frozenset({"rose$", "fall"}),
    frozenset({"ris$", "fall"}),
    frozenset({"ris$", "fell$"}),
    frozenset({"open$", "clos"}),
    frozenset({"pass$", "fail"}),
    frozenset({"pass$", "reject"}),
    frozenset({"true$", "false$"}),
    frozenset({"above$", "below$"}),
    frozenset({"before$", "after$"}),
    frozenset({"start$", "stop$"}),
    frozenset({"buy$", "sell$"}),
    frozenset({"bought$", "sold$"}),
    frozenset({"early$", "late$"}),
    frozenset({"hot$", "cold$"}),
    frozenset({"up$", "down$"}),
]

def _stem_match(tok: str, pat: str) -> bool:
    if pat.endswith("$"):
        return tok == pat[:-1]
    return tok.startswith(pat)


MONTH_NAMES = {
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
}

# Common LLM-style hedging/attribution lead-ins. Stripped before
# similarity/structure comparison so paragraph-style answers ("Based on
# current research, coffee is safe...") aren't penalized for boilerplate
# that carries no claim content of its own (found via real-world
# benchmark testing on multi-sentence, realistically-worded answers).
FILLER_PREFIXES = [
    r"^based on [^,]{0,40},\s*",
    r"^according to [^,]{0,40},\s*",
    r"^(recent |the )?(findings|research|studies)[^,]{0,20}(indicate|suggest|show)s? that\s*",
    r"^(most|many)? ?(studies|researchers|experts)[^,]{0,20}(suggest|indicate|show)s? that\s*",
    r"^(it is |it's )?(proven|shown|confirmed) that\s*",
    r"^(i'?d|i would) recommend\s*",
    r"^in my opinion,?\s*",
    r"^generally speaking,?\s*",
]


@dataclass
class Claim:
    text: str
    normalized: str
    negated: bool
    numbers: List[float] = field(default_factory=list)


class ClaimEngine:
    """Extracts claims (roughly: sentences) from a response and exposes
    claim-level comparison signals."""

    def extract_claims(self, text: str) -> List[Claim]:
        sentences = self._split_sentences(text)
        return [self._build_claim(s) for s in sentences if s.strip()]

    def compare_claims(self, a: Claim, b: Claim) -> dict:
        """Return raw signals for a claim pair. Fusion happens upstream."""
        return {
            "negation_mismatch": a.negated != b.negated,
            "numbers_a": a.numbers,
            "numbers_b": b.numbers,
            "numbers_conflict": self._numbers_conflict(a, b),
            "same_numbers_different_context": self._same_numbers_diff_context(a, b),
            "antonym_conflict": self._antonym_conflict(a, b),
        }

    # ---------------------------------------------------------------- #
    def _split_sentences(self, text: str) -> List[str]:
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        return [p.strip() for p in parts if p.strip()]

    def _build_claim(self, sentence: str) -> Claim:
        normalized = self._normalize(sentence)
        negated = self._detect_negation(normalized)
        numbers = self._extract_numbers(sentence)
        return Claim(text=sentence, normalized=normalized, negated=negated, numbers=numbers)

    def _normalize(self, text: str) -> str:
        text = text.lower().strip()
        for pattern in FILLER_PREFIXES:
            text = re.sub(pattern, "", text)
        text = re.sub(r"'", "", text)
        # Ordinal dates ("5th" -> "5") so they behave like plain numbers.
        text = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", text)
        # Common unit abbreviations attached to a number -> full word, so
        # "16gb" and "16 gigabytes" normalize to the same content token.
        # Plural, since that's how these are almost always spelled out in
        # natural language ("16 gigabytes", not "16 gigabyte") — using the
        # singular here was a real bug: it made "16GB" normalize to
        # "16 gigabyte" while a genuinely-matching spelled-out claim like
        # "16 gigabytes" stayed plural, so the two never shared a token.
        text = re.sub(r"(\d+)\s?gb\b", r"\1 gigabytes", text)
        text = re.sub(r"(\d+)\s?mb\b", r"\1 megabytes", text)
        text = re.sub(r"(\d+)\s?kg\b", r"\1 kilograms", text)
        text = re.sub(r"(\d+)\s?mah\b", r"\1 milliamps", text)
        text = re.sub(r"[^\w\s%.]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def _detect_negation(self, normalized: str) -> bool:
        tokens = set(normalized.replace(".", "").split())
        return bool(tokens & NEGATION_WORDS)

    def _extract_numbers(self, text: str) -> List[float]:
        found = re.findall(r"\d+\.?\d*", text)
        return [float(f) for f in found]

    def _numbers_conflict(self, a: Claim, b: Claim) -> bool:
        """Numbers differ AND both claims are about the same underlying
        property (contextual check) -> true numeric contradiction."""
        if not a.numbers or not b.numbers:
            return False
        if set(a.numbers) == set(b.numbers):
            return False
        return self._same_context(a, b)

    def _same_numbers_diff_context(self, a: Claim, b: Claim) -> bool:
        """Same number(s) appear in both, but the claims are about
        different properties -> coincidental match, NOT agreement."""
        if not a.numbers or not b.numbers:
            return False
        if set(a.numbers) != set(b.numbers):
            return False
        return not self._same_context(a, b)

    def _same_context(self, a: Claim, b: Claim) -> bool:
        """Crude contextual-overlap heuristic: do the non-numeric,
        non-stopword tokens around the number overlap meaningfully?
        Tokens are lightly stemmed so e.g. 'boils'/'boiling' still match."""
        mask = lambda c: re.sub(r"\d+(?:\.\d+)?", "#", c.normalized).strip()
        if mask(a) == mask(b):
            return True
        ta, tb = self._content_stems(a), self._content_stems(b)
        if not ta or not tb:
            return False

        # Date anchor override: if both claims name the same month, treat
        # that as a strong contextual match regardless of general overlap
        # (avoids "March 5th" vs "March 5" being flagged as coincidental).
        months_a, months_b = ta & MONTH_NAMES, tb & MONTH_NAMES
        if months_a and months_a == months_b:
            return True

        overlap = ta & tb
        return len(overlap) / max(1, min(len(ta), len(tb))) > 0.5

    def _content_stems(self, claim: Claim):
        stop = EDGE_STOPWORDS | {"is", "was", "were", "are", "percent", "degrees", "celsius"}
        words = (
            w for w in claim.normalized.replace(".", "").split()
            if not w.replace(".", "", 1).isdigit() and w not in stop
        )
        return {self._stem(w) for w in words}

    def _antonym_conflict(self, a: Claim, b: Claim) -> bool:
        """True if the two claims contain stems from an opposite-direction
        pair (e.g. 'safe'/'risk', 'increased'/'decreased') -- catches
        contradictions that don't use an explicit negation word."""
        return self._antonym_conflict_words(a, b) != (None, None)

    def _antonym_conflict_words(self, a: Claim, b: Claim):
        """Same check as _antonym_conflict, but returns the specific
        (stem_in_a, stem_in_b) pair that matched -- used to highlight the
        exact conflicting words in the UI instead of just flagging a bool."""
        ta, tb = self._content_stems(a), self._content_stems(b)
        if not ta or not tb:
            return None, None
        for pair in ANTONYM_STEM_PAIRS:
            word, partner = tuple(pair)
            for t in ta:
                if _stem_match(t, word):
                    for u in tb:
                        if _stem_match(u, partner):
                            return t, u
            for t in ta:
                if _stem_match(t, partner):
                    for u in tb:
                        if _stem_match(u, word):
                            return t, u
        return None, None

    def _stem(self, word: str) -> str:
        # NOTE: "es" is intentionally not stripped as its own suffix —
        # stripping just the trailing "s" already turns "gigabytes" ->
        # "gigabyte" and "comes" -> "come" correctly; treating "es" as a
        # unit instead over-strips to "gigabyt"/"com".
        for suffix in ("ing", "ed", "s"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                return word[: -len(suffix)]
        return word
