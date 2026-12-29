# CONSENSUS: An Explainable, Offline Checker for Consistency Between AI Answers

**Samyak Gugale** · Independent student project (Class 12) · Not peer-reviewed
Code: *github link here* · All numbers reproduce with `python -m benchmark.run_all`

## 1. Summary
When several AI tools answer the same question, users cannot easily see where the answers conflict. CONSENSUS compares answers and labels each pair AGREE, CONTRADICT, RELATED or DIFFERENT, and shows which of five rule-based signals decided. It runs offline, uses no API keys and no training data. It is **not** a truth detector: if every tool repeats the same falsehood, it reports agreement.

This report describes the design, evaluates it against a similarity baseline, and documents failures. It claims no state-of-the-art result.

## 2. Motivation
Confident but wrong AI output has had real consequences, for example sanctions on lawyers who filed AI-generated fake citations (*Mata v. Avianca*) and a tribunal holding an airline liable for its chatbot's wrong advice (Air Canada). Disagreement between independent tools is a cheap signal that a human should check.

## 3. Why similarity is not agreement
"Alice manages Bob" and "Bob manages Alice" share every word but mean opposite things. "Founded in 2005" and "employs 2005 workers" share a number but not a fact. A single similarity score cannot separate these cases.

## 4. Method
Five signals, fused in priority order (equation, structure, scope, antonym, numeric, negation, then similarity as confirmation):
1. **Structure.** A dependency parse (spaCy) extracts subject-predicate-object. Swapped roles give CONTRADICT. Passive voice is resolved.
2. **Negation.** Explicit and semantic ("unable to").
3. **Numeric context.** Different numbers in the same context conflict; the same number in different contexts does not.
4. **Scope.** An absolute claim against an explicit exception ("everyone" vs "except minors").
5. **Antonym.** Curated opposite pairs (increase/decrease, approve/reject).

**Mathematics.** Final answers are compared as values with sympy, with multi-root answers compared as sets ({2,3} = {3,2}). Equations are typeset with LaTeX. Untrusted text passes two independent character whitelists before sympy; an injection test must return nothing. Working steps are not checked.

**Design choice.** Rules were chosen over a learned model for explainability, determinism and zero training data. The cost is coverage limited to the rules written.

## 5. Evaluation
| Test | Result | Notes |
|---|---|---|
| 34-case adversarial set | 91.18% (88.24% without spaCy) | Development set |
| 191-case stress set, first run | 83.25% | Labels fixed before running; 20 false-AGREEs |
| 191-case stress set, after fixes | 95.29% (94.76% without spaCy) | **Partly in-sample**: rules were fixed using this set |
| 5 multi-sentence real-world scenarios | 0/5 | Too small to be a benchmark; a known weakness |
| 47 unit tests | passing | |

**Public NLI test (SNLI/MNLI, 500 stratified pairs).** *Fill in only from `python -m benchmark.nli_eval` output:*

| System | Accuracy (95% CI) | Macro-F1 | Contradictions called AGREE |
|---|---|---|---|
| Similarity baseline (thresholds tuned on a disjoint dev set) | _pending_ | _pending_ | _pending_ |
| CONSENSUS (not tuned) | _pending_ | _pending_ | _pending_ |

## 6. Failure analysis
- *"Aspirin reduces fever" vs "Paracetamol reduces fever"* returns AGREE: different subjects, same predicate.
- *"starts" vs "begins"* returns RELATED with TF-IDF similarity; real embeddings should fix this (untested).
- Antonyms outside the curated list fall through to RELATED or AGREE.
- Long answers are matched by their most similar claim pair, so other claims are not compared.

## 7. Limitations
Rule coverage is finite; English only; no sarcasm or implication; math checks final answers only; OCR (browser Tesseract) can misread screenshots; rules can be gamed by crafted phrasing; the main benchmark is small and partly in-sample; agreement between tools with shared training data can be correlated.

## 8. Reproducibility
```
pip install -r requirements.txt && python -m spacy download en_core_web_sm
python -m pytest tests && python -m benchmark.run_all
python -m benchmark.nli_eval --hf snli
```

## 9. Status
Complete: engine, equation module, tests, web interface, evaluation scripts. Planned, not done: public-NLI results table, real embedding backend, user study.
