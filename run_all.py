"""Reproduce every number in the README and save it with the environment.
Run: python -m benchmark.run_all"""
import io, json, os, sys, platform, contextlib, re
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from engine.relation import RelationEngine
from engine.similarity import SimilarityEngine

def grab(mod):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        __import__(mod, fromlist=["x"]).run() if hasattr(__import__(mod, fromlist=["x"]), "run") else None
    return buf.getvalue()

def main():
    out = {"python": platform.python_version(),
           "relation_backend": RelationEngine().backend,
           "similarity_backend": SimilarityEngine().backend}
    t = grab("tests.benchmark_200")
    m = re.search(r"OVERALL (\d+)/(\d+) = ([\d.]+)%", t)
    out["benchmark_200"] = {"correct": int(m[1]), "total": int(m[2]), "pct": float(m[3])}
    out["benchmark_200_false_agree"] = int(re.search(r"False AGREE \(dangerous\): (\d+)", t)[1])
    import tests.adversarial_benchmark_v2 as adv
    with contextlib.redirect_stdout(io.StringIO()):
        acc, _ = adv.run_pairs()
    out["adversarial_v2_pairwise_pct"] = round(acc, 2)
    p = os.path.join(os.path.dirname(__file__), "results", "reproduced.json")
    json.dump(out, open(p, "w"), indent=1)
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
