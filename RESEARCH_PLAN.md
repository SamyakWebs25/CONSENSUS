# Research plan: can a small learned student complement a rule-based consistency checker?

Status: PLAN. Nothing in section 4 has been run. Fill results only from scripts.

## 1. Question
Rule-based Consensus is explainable but misses paraphrases and unseen opposites. Can a small
learned NLI model, combined with the rules, improve accuracy on paraphrase-heavy pairs
without losing the explanation panel?

## 2. Systems compared (same test set for all)
1. TF-IDF similarity baseline (thresholds fitted on a dev split)
2. Consensus rules only (current engine)
3. Open pretrained NLI model, zero-shot (teacher; an open checkpoint, no Claude outputs)
4. Small student (MiniLM / DeBERTa-small) fine-tuned on NLI data
5. Hybrid: rules decide when a strong rule fires; otherwise the student decides

## 3. Protocol (fixed before running)
- Labels: AGREE, CONTRADICT, RELATED, DIFFERENT. Entailment->AGREE, contradiction->CONTRADICT,
  neutral->RELATED or DIFFERENT (3-class scoring) plus a hand-labelled 4-class hard set.
- Data: SNLI/MNLI for training and testing; PAWS for word-swap pairs; own 191-case suite kept
  as a regression set only (it is partly in-sample).
- Test: 500+ held-out pairs, never used for tuning. Fixed seed. Report accuracy, macro-F1,
  95% bootstrap CI, confusion matrix, false-AGREE rate, model size, latency, 10+ failure cases.
- Report negative results. If the hybrid does not beat the best single system, say so.

## 4. Results
Not yet run. (Run `python -m benchmark.nli_eval --hf snli` for systems 1-2 first.)

## 5. Threats to validity (write these in the report)
- Rules were developed while looking at the 191-case suite.
- SNLI neutral does not map cleanly onto RELATED vs DIFFERENT.
- One person labelled the hard set.
- Small test sets: differences under ~4 points are within noise.

## 6. Deliverables
README table with reproducible numbers, 4-6 page report (PDF), public repo with LICENSE and CI,
Colab notebook that reproduces training, short demo video.
