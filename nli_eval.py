"""
Public-NLI benchmark for Consensus vs a plain-similarity baseline.

Usage (run from the project root):
    python -m benchmark.nli_eval --data path/to/snli_1.0_test.jsonl
    python -m benchmark.nli_eval --data path/to/multinli_1.0_dev_matched.jsonl --name MNLI
    python -m benchmark.nli_eval --hf snli            # needs: pip install datasets, internet

Protocol (fixed before looking at any results):
  * Drop pairs with no gold label ("-" / -1).
  * Stratified sample, seed 42: N test pairs (default 500) + a disjoint dev
    pool (default 300) used ONLY to fit the baseline's two thresholds.
  * Consensus is rule-based and is NOT tuned on this data in any way.
  * Label mapping:  entailment -> AGREE, contradiction -> CONTRADICT,
                    neutral -> RELATED or DIFFERENT (either counts as neutral).
  * Baseline: same similarity engine Consensus uses, thresholds t1 < t2 fitted
    on the dev pool:  sim < t1 -> neutral, t1..t2 -> contradiction-or-neutral
    is not separable by similarity, so the baseline is the 3-way rule
        sim >= t2 -> entailment, sim < t1 -> neutral, else -> contradiction
    (the best a similarity score alone can do for 3 classes; grid-searched).
Outputs go to benchmark/results/.
"""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine.analyzer import ConsensusAnalyzer, AGREE, CONTRADICT, RELATED, DIFFERENT  # noqa: E402
from engine.similarity import SimilarityEngine  # noqa: E402

CLASSES = ["entailment", "neutral", "contradiction"]
HF_INT = {0: "entailment", 1: "neutral", 2: "contradiction"}


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            lab = d.get("gold_label", d.get("label"))
            if isinstance(lab, int):
                lab = HF_INT.get(lab)
            a, b = d.get("sentence1", d.get("premise")), d.get("sentence2", d.get("hypothesis"))
            if lab in CLASSES and a and b:
                rows.append((a.strip(), b.strip(), lab))
    return rows


def load_hf(name):
    from datasets import load_dataset  # optional dependency
    ds = {"snli": ("stanfordnlp/snli", None, "test"),
          "mnli": ("nyu-mll/multi_nli", None, "validation_matched")}[name]
    d = load_dataset(ds[0], ds[1], split=ds[2])
    return [(r["premise"].strip(), r["hypothesis"].strip(), HF_INT[r["label"]])
            for r in d if r["label"] in HF_INT]


def stratified(rows, n_test, n_dev, seed=42):
    rng = random.Random(seed)
    by = defaultdict(list)
    for r in rows:
        by[r[2]].append(r)
    for k in by:
        rng.shuffle(by[k])
    test, dev = [], []
    for i, c in enumerate(CLASSES):
        nt = n_test // 3 + (1 if i < n_test % 3 else 0)
        nd = n_dev // 3 + (1 if i < n_dev % 3 else 0)
        test += by[c][:nt]
        dev += by[c][nt:nt + nd]
    rng.shuffle(test)
    rng.shuffle(dev)
    return test, dev


def consensus_pred(an, a, b):
    lab = an.compare_texts(a, b).label
    return {AGREE: "entailment", CONTRADICT: "contradiction",
            RELATED: "neutral", DIFFERENT: "neutral"}[lab]


def fit_baseline(sims, golds):
    grid = [i / 100 for i in range(0, 101, 2)]
    best = (-1, 0.2, 0.6)
    for t1 in grid:
        for t2 in grid:
            if t2 < t1:
                continue
            acc = sum(base_rule(s, t1, t2) == g for s, g in zip(sims, golds)) / len(golds)
            if acc > best[0]:
                best = (acc, t1, t2)
    return best[1], best[2]


def base_rule(s, t1, t2):
    if s >= t2:
        return "entailment"
    if s < t1:
        return "neutral"
    return "contradiction"


def confusion(golds, preds):
    m = {g: Counter() for g in CLASSES}
    for g, p in zip(golds, preds):
        m[g][p] += 1
    return m


def prf(m, c):
    tp = m[c][c]
    fp = sum(m[g][c] for g in CLASSES if g != c)
    fn = sum(m[c][p] for p in CLASSES if p != c)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def bootstrap_ci(correct, iters=2000, seed=7):
    rng = random.Random(seed)
    n = len(correct)
    accs = sorted(sum(correct[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return accs[int(0.025 * iters)], accs[int(0.975 * iters)]


def fmt_matrix(m):
    head = "gold \\ pred".ljust(15) + "".join(c.rjust(15) for c in CLASSES)
    lines = [head]
    for g in CLASSES:
        lines.append(g.ljust(15) + "".join(str(m[g][p]).rjust(15) for p in CLASSES))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--hf", choices=["snli", "mnli"])
    ap.add_argument("--name", default=None)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--dev", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results"))
    args = ap.parse_args()
    if not args.data and not args.hf:
        ap.error("give --data FILE.jsonl or --hf snli|mnli")

    name = args.name or (args.hf.upper() if args.hf else os.path.basename(args.data))
    rows = load_hf(args.hf) if args.hf else load_jsonl(args.data)
    test, dev = stratified(rows, args.n, args.dev, args.seed)
    print(f"{name}: {len(rows)} labelled pairs -> test {len(test)}, dev {len(dev)}")

    an = ConsensusAnalyzer()
    sim = SimilarityEngine()
    print(f"similarity backend: {sim.backend}")

    dev_sims = [sim.similarity(a, b) for a, b, _ in dev]
    t1, t2 = fit_baseline(dev_sims, [g for _, _, g in dev])

    golds, cp, bp, sims = [], [], [], []
    for a, b, g in test:
        s = sim.similarity(a, b)
        golds.append(g)
        sims.append(s)
        cp.append(consensus_pred(an, a, b))
        bp.append(base_rule(s, t1, t2))

    n = len(test)
    res = {}
    for key, preds in (("consensus", cp), ("baseline", bp)):
        correct = [int(p == g) for p, g in zip(preds, golds)]
        m = confusion(golds, preds)
        lo, hi = bootstrap_ci(correct)
        res[key] = {"acc": sum(correct) / n, "ci": (lo, hi), "matrix": m,
                    "prf": {c: prf(m, c) for c in CLASSES}}
        res[key]["macro_f1"] = sum(v[2] for v in res[key]["prf"].values()) / 3
    # Dangerous error: a contradiction pair labelled entailment (false AGREE).
    n_con = sum(g == "contradiction" for g in golds)
    res["consensus"]["false_agree_on_contradictions"] = sum(
        g == "contradiction" and p == "entailment" for g, p in zip(golds, cp)) / max(1, n_con)
    res["baseline"]["false_agree_on_contradictions"] = sum(
        g == "contradiction" and p == "entailment" for g, p in zip(golds, bp)) / max(1, n_con)
    res["majority_baseline"] = 1 / 3

    fails = [(a, b, g, p) for (a, b, g), p in zip(test, cp) if p != g]
    rng = random.Random(1)
    # 10 failures: prioritise the dangerous ones (false AGREE), then spread the rest.
    danger = [f for f in fails if f[3] == "entailment" and f[2] == "contradiction"]
    others = [f for f in fails if f not in danger]
    rng.shuffle(danger)
    rng.shuffle(others)
    shown = danger[:4] + others[:10 - len(danger[:4])]

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "nli_results.json"), "w") as f:
        json.dump({"dataset": name, "n_test": n, "n_dev": len(dev), "seed": args.seed,
                   "similarity_backend": sim.backend, "baseline_thresholds": [t1, t2],
                   "consensus": {k: v for k, v in res["consensus"].items() if k != "matrix"},
                   "baseline": {k: v for k, v in res["baseline"].items() if k != "matrix"},
                   "consensus_matrix": {g: dict(res["consensus"]["matrix"][g]) for g in CLASSES},
                   "baseline_matrix": {g: dict(res["baseline"]["matrix"][g]) for g in CLASSES},
                   "failures_shown": shown}, f, indent=1)

    out = []
    out.append(f"# Consensus vs similarity baseline on {name}\n")
    out.append(f"- Test pairs: {n} (stratified, seed {args.seed}); dev pool for baseline thresholds: {len(dev)} (disjoint)")
    out.append(f"- Similarity backend: {sim.backend}")
    out.append(f"- Baseline thresholds fitted on dev: t1={t1:.2f}, t2={t2:.2f}")
    out.append(f"- Chance (3 balanced classes): 33.3%\n")
    out.append("| System | Accuracy | 95% CI | Macro-F1 | False-AGREE on contradictions |")
    out.append("|---|---|---|---|---|")
    for key, label in (("consensus", "Consensus (no tuning)"), ("baseline", "Similarity baseline (tuned on dev)")):
        r = res[key]
        out.append(f"| {label} | {100*r['acc']:.1f}% | {100*r['ci'][0]:.1f}-{100*r['ci'][1]:.1f}% | "
                   f"{r['macro_f1']:.3f} | {100*r['false_agree_on_contradictions']:.1f}% |")
    for key, label in (("consensus", "Consensus"), ("baseline", "Baseline")):
        out.append(f"\n## Confusion matrix: {label}\n```\n{fmt_matrix(res[key]['matrix'])}\n```")
        out.append("\n| Class | Precision | Recall | F1 |\n|---|---|---|---|")
        for c in CLASSES:
            p, r_, f = res[key]["prf"][c]
            out.append(f"| {c} | {p:.3f} | {r_:.3f} | {f:.3f} |")
    out.append("\n## 10 Consensus failure cases (dangerous false-AGREEs first)\n")
    for i, (a, b, g, p) in enumerate(shown, 1):
        out.append(f"{i}. gold **{g}**, Consensus said **{p}**\n   - Premise: {a}\n   - Hypothesis: {b}")
    text = "\n".join(out)
    with open(os.path.join(args.out, "nli_report.md"), "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
