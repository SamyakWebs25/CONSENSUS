"""
Relation Engine — extracts a lightweight Subject -> Predicate -> Object
structure from a sentence, and compares two such structures to detect
same / reversed / same-entities-different-predicate / different.

Primary backend: spaCy (en_core_web_sm) real dependency parsing —
correctly finds subject/object via nsubj/dobj/pobj labels and handles
passive voice ("Bob is managed by Alice" == "Alice manages Bob"),
which the regex heuristic below cannot.

Fallback backend: the original dependency-free regex/POS-guess
extractor, used automatically if spaCy or its model isn't installed,
so the engine still runs with zero setup and zero network calls.

Set CONSENSUS_FORCE_HEURISTIC=1 to skip the spaCy attempt entirely —
useful for demos on unreliable venue wifi where you don't want to risk
a model-load hang.
"""
import os
import re
from dataclasses import dataclass
from typing import Optional

# Same unit/ordinal normalization ClaimEngine applies (engine/consistency.py)
# — kept here too because RelationEngine extracts structure from the raw
# sentence independently, before ClaimEngine's normalized text exists. A
# real bug this fixes: without it, "16GB" and "16 gigabytes" produce
# different OBJECT strings ("16 gigabytes" vs "16gb"), so the structural
# comparison calls them PARTIAL_OVERLAP instead of the same entity —
# which (by design, see analyzer.py) overrides even a high similarity
# score. Normalizing both to the same surface form before parsing fixes
# the actual cause instead of papering over it downstream.
_UNIT_PATTERNS = [
    (re.compile(r"(\d+)(st|nd|rd|th)\b"), r"\1"),
    (re.compile(r"(\d+)\s?gb\b", re.IGNORECASE), r"\1 gigabytes"),
    (re.compile(r"(\d+)\s?mb\b", re.IGNORECASE), r"\1 megabytes"),
    (re.compile(r"(\d+)\s?kg\b", re.IGNORECASE), r"\1 kilograms"),
    (re.compile(r"(\d+)\s?mah\b", re.IGNORECASE), r"\1 milliamps"),
]


def _normalize_units(text: str) -> str:
    for pattern, repl in _UNIT_PATTERNS:
        text = pattern.sub(repl, text)
    return text

_nlp = None
_backend = None


def _load_backend():
    global _nlp, _backend
    if _backend is not None:
        return
    if os.environ.get("CONSENSUS_FORCE_HEURISTIC") == "1":
        _nlp = None
        _backend = "heuristic-fallback"
        return

    import concurrent.futures

    def _try_load():
        import spacy  # noqa: F401
        return spacy.load("en_core_web_sm")

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_try_load)
            _nlp = future.result(timeout=8)
            _backend = "spacy"
    except Exception:
        _nlp = None
        _backend = "heuristic-fallback"

AUX_VERBS = {
    "is", "was", "were", "are", "be", "been", "being",
    "did", "does", "do", "has", "have", "had",
}

NEG_TOKENS = {
    "not", "no", "never", "cannot", "cant", "wont", "doesnt", "dont",
    "didnt", "isnt", "arent", "wasnt", "werent", "unable",
}

EDGE_STOPWORDS = {
    "the", "a", "an", "around", "in", "at", "to", "of", "by", "on", "with",
    "this", "that", "these", "those",
}

# Small canonicalization map so near-synonym predicates (paraphrases) are
# recognized as the "same" predicate structurally, while genuinely
# different actions (acquired vs invested) are still kept distinct.
PREDICATE_SYNONYMS = {
    # Raw inflected forms (used by the heuristic backend, which does no
    # lemmatization) AND lemma forms (used by the spaCy backend, which
    # hands back "revolves" -> "revolve" etc.) both map to one canonical
    # bucket, so synonym matching works identically on either backend.
    "revolves": "orbit", "revolve": "orbit",
    "orbits": "orbit", "orbit": "orbit",
    "circles": "orbit", "circle": "orbit",
    "manages": "manage", "manage": "manage",
    "supervises": "manage", "supervise": "manage",
    "oversees": "manage", "oversee": "manage",
    "founded": "establish", "found": "establish",
    "created": "establish", "create": "establish",
    "established": "establish", "establish": "establish",
    "improves": "improve", "improve": "improve",
    "boosts": "improve", "boost": "improve",
    "enhances": "improve", "enhance": "improve",
    "increases": "improve", "increase": "improve",
    "raises": "improve", "raise": "improve",
}


@dataclass
class Relation:
    subject: Optional[str]
    predicate: Optional[str]
    object: Optional[str]
    negated: bool


class RelationEngine:
    def __init__(self):
        _load_backend()
        self.backend = _backend

    def extract(self, sentence: str) -> Relation:
        sentence = _normalize_units(sentence)
        if _backend == "spacy":
            rel = self._spacy_extract(sentence)
            # A missing subject is a legitimate result for agentless
            # passive voice ("The company was founded in 2005." — no
            # "by X" clause) — compare() already treats a missing
            # subject as UNKNOWN, so trust it. Only fall back to the
            # heuristic if spaCy found no predicate at all (parse
            # genuinely failed, e.g. on a sentence fragment).
            if rel.predicate:
                return rel
        return self._heuristic_extract(sentence)

    # ---- spaCy backend: real dependency parsing ---- #
    def _spacy_extract(self, sentence: str) -> Relation:
        doc = _nlp(sentence)
        negated = any(t.dep_ == "neg" for t in doc)

        root = next((t for t in doc if t.dep_ == "ROOT"), None)
        if root is None:
            return Relation(subject=None, predicate=None, object=None, negated=negated)

        # Negative-polarity adjective + complement clause ("is unable to
        # remain liquid", "is unlikely to succeed", "is impossible to
        # fix") is semantic negation with no literal "not"/"n't" anywhere,
        # so the plain `neg`-dependency scan above misses it entirely.
        # General pattern (verified against several such sentences, not
        # tuned to one): copula ROOT -> acomp adjective -> xcomp verb.
        # When it matches, mark negated and redirect predicate/object
        # extraction to the real verb in the xcomp clause -- but keep the
        # ORIGINAL clause's subject, since a control verb like "remain"
        # has no subject of its own (it's inherited from "Water").
        NEGATIVE_POLARITY_ADJ = {"unable", "incapable", "unlikely", "impossible", "improbable"}
        subject_root = root
        acomp_child = next((c for c in root.children if c.dep_ == "acomp"), None)
        if root.lemma_ == "be" and acomp_child is not None and acomp_child.text.lower() in NEGATIVE_POLARITY_ADJ:
            xcomp_child = next((c for c in acomp_child.children if c.dep_ == "xcomp"), None)
            if xcomp_child is not None:
                negated = True
                root = xcomp_child

        subj_tok = next((c for c in subject_root.children if c.dep_ in ("nsubj", "nsubjpass")), None)
        # Ditransitive verbs ("pay X a settlement") have two object-like
        # children. spaCy's small model inconsistently tags the recipient
        # as "dative" in one phrasing and "dobj" in a reordered paraphrase
        # of the exact same sentence (verified: "pay Beta Corp's
        # subsidiary a settlement" tags the subsidiary as dobj, but "pay
        # Alpha Corp a settlement" tags Alpha Corp as dative instead) --
        # so dative must be checked first, or the recipient (the entity
        # that actually reverses between paraphrases) gets silently
        # replaced by the amount, masking a real reversed-transaction case.
        obj_tok = next((c for c in root.children if c.dep_ == "dative"), None)
        if obj_tok is None:
            obj_tok = next((c for c in root.children if c.dep_ in ("dobj", "attr", "oprd", "acomp", "npadvmod")), None)
        if obj_tok is None:
            prep = next((c for c in root.children if c.dep_ == "prep"), None)
            if prep is not None:
                obj_tok = next((c for c in prep.children if c.dep_ == "pobj"), None)

        is_passive = subj_tok is not None and subj_tok.dep_ == "nsubjpass"
        is_verbal = root.pos_ in ("VERB", "AUX")

        if is_passive:
            agent_prep = next((c for c in root.children if c.dep_ == "agent"), None)
            agent_tok = next((c for c in agent_prep.children if c.dep_ == "pobj"), None) if agent_prep else None

            if agent_tok is not None:
                # True reversible passive with an explicit "by X" agent:
                # normalize back to active order so "Bob is managed by
                # Alice" compares equal to "Alice manages Bob".
                logical_subject = self._span_text(agent_tok)
                logical_object = self._span_text(subj_tok)
                predicate = root.lemma_.lower() if is_verbal else None
            else:
                # Agentless passive ("The company was founded in
                # 2005.") — there's no stated agent to swap in, so keep
                # the surface subject rather than discarding it to
                # None. Critically, preserve TENSE via the raw
                # auxiliary text: lemmatizing "is"/"was" both collapse
                # to "be", which would silently erase a real temporal
                # distinction ("is headquartered" vs "was headquartered").
                logical_subject = self._span_text(subj_tok)
                logical_object = self._span_text(obj_tok) if obj_tok else None
                aux_tok = next((c for c in root.children if c.dep_ == "auxpass"), None)
                aux_marker = f"{aux_tok.text.lower()}_" if aux_tok is not None else ""
                predicate = f"{aux_marker}{root.lemma_.lower()}" if is_verbal else None
        else:
            logical_subject = self._span_text(subj_tok) if subj_tok else None
            logical_object = self._span_text(obj_tok) if obj_tok else None
            predicate = root.lemma_.lower() if is_verbal else None

        return Relation(subject=logical_subject, predicate=predicate, object=logical_object, negated=negated)

    def _span_text(self, token) -> Optional[str]:
        if token is None:
            return None
        # Pull in the token's subtree (e.g. "the marketing team") but
        # drop leading/trailing stopwords for a clean comparable phrase.
        words = [t.text.lower() for t in token.subtree if not t.is_punct]
        return self._strip_edges(" ".join(words)) or None

    # ---- original dependency-free heuristic (fallback) ---- #
    def _heuristic_extract(self, sentence: str) -> Relation:
        clean = re.sub(r"[^\w\s]", " ", sentence.lower())
        clean = re.sub(r"\s+", " ", clean).strip()
        tokens = clean.split()

        negated = any(t in NEG_TOKENS for t in tokens)
        tokens = [t for t in tokens if t not in NEG_TOKENS]

        verb_idx = self._find_verb_index(tokens)
        if verb_idx is None or verb_idx == 0:
            return Relation(subject=None, predicate=None, object=None, negated=negated)

        subject = self._strip_edges(" ".join(tokens[:verb_idx]))
        predicate = tokens[verb_idx]
        rest = tokens[verb_idx + 1:]
        obj = self._strip_edges(" ".join(rest)) if rest else None
        return Relation(subject=subject or None, predicate=predicate, object=obj, negated=negated)

    def compare(self, rel_a: Relation, rel_b: Relation) -> str:
        """Returns: SAME | REVERSED | SAME_ENTITIES_DIFF_PREDICATE |
        PARTIAL_OVERLAP | DIFFERENT | UNKNOWN"""
        if not rel_a.subject or not rel_b.subject:
            return "UNKNOWN"

        same_predicate = self._predicate_match(rel_a.predicate, rel_b.predicate)

        if same_predicate and rel_a.subject == rel_b.subject and rel_a.object == rel_b.object:
            return "SAME"

        if (
            same_predicate
            and rel_a.object
            and rel_a.subject == rel_b.object
            and rel_a.object == rel_b.subject
        ):
            return "REVERSED"

        entities_a = {e for e in (rel_a.subject, rel_a.object) if e}
        entities_b = {e for e in (rel_b.subject, rel_b.object) if e}

        if entities_a and entities_a == entities_b:
            return "SAME_ENTITIES_DIFF_PREDICATE"

        if entities_a & entities_b:
            return "PARTIAL_OVERLAP"

        return "DIFFERENT"

    # ---------------------------------------------------------------- #
    def _find_verb_index(self, tokens):
        for i, t in enumerate(tokens):
            if i == 0:
                continue
            if t in AUX_VERBS or t.endswith("ed") or t.endswith("es") or (
                t.endswith("s") and not t.endswith("ss")
            ):
                return i
        return None

    def _predicate_match(self, a, b) -> bool:
        if not a or not b:
            return False
        # Look synonyms up on the raw predicate first (dict keys are
        # unstemmed, e.g. "revolves" -> "orbit"), then compare stems.
        canon_a = PREDICATE_SYNONYMS.get(a, a).rstrip("s")
        canon_b = PREDICATE_SYNONYMS.get(b, b).rstrip("s")
        return canon_a == canon_b

    def _strip_edges(self, phrase: str) -> str:
        words = phrase.split()
        while words and words[0] in EDGE_STOPWORDS:
            words.pop(0)
        while words and words[-1] in EDGE_STOPWORDS:
            words.pop()
        return " ".join(words)
