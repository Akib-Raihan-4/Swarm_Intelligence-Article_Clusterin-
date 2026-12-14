"""PSO, GWO and their K-Means-seeded variants on Bangla news, with lexical and neural representations.

Runs the eight methods of doc_clustering.py (same budget, same paired seeds, same statistics) on the
Prothom Alo and Potrika samples built by prepare_bangla.py, for each of the four representations,
with K = 8 (the number of categories).

Usage: python bangla_clustering.py --data data/bn --runs 20 --out results_bn   (GPU recommended)
"""
import argparse, base64, gzip, json, time
from pathlib import Path

import numpy as np
import torch

from doc_clustering import DEV, METHODS, Problem, evaluate, run_method, summarise

CORPORA = ["prothomalo", "potrika"]
REPS = ["tfidf", "labse", "me5", "bnsb"]
K = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bn")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--out", default="results_bn")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(exist_ok=True)
    rows, curves = [], {}
    for corpus in CORPORA:
        y = np.load(data / f"{corpus}_labels.npy")
        for rep in REPS:
            X = np.load(data / f"{corpus}_{rep}.npy").astype(np.float32)
            prob, name = Problem(X), f"{corpus}|{rep}"
            print(f"{name}: {X.shape[0]} docs x {X.shape[1]} dims", flush=True)
            for seed in range(a.runs):
                for m in METHODS:
                    prob.evals = 0
                    if DEV.type == "cuda": torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    C, fit, hist = run_method(prob, K, m, seed)
                    if DEV.type == "cuda": torch.cuda.synchronize()
                    r, _, _ = evaluate(prob, C, y, K)
                    rows.append({"data": name, "K": K, "method": m, "seed": seed, "sse": fit,
                                 "time": time.perf_counter() - t0, "evals": prob.evals, **r})
                    if hist:
                        curves.setdefault(f"{name}|{K}|{m}", []).append(hist)
            done = [r for r in rows if r["data"] == name]
            for m in METHODS:
                print(f"  {m:9s} SSE {np.mean([r['sse'] for r in done if r['method'] == m]):9.2f}"
                      f"  NMI {np.mean([r['nmi'] for r in done if r['method'] == m]):.3f}", flush=True)
            del prob; torch.cuda.empty_cache() if DEV.type == "cuda" else None
            json.dump(rows, open(out / "partial.json", "w"))
    summary = summarise(rows, curves)
    for corpus in CORPORA:
        summary[f"{corpus}_meta"] = json.load(open(data / f"{corpus}_meta.json"))
    json.dump(rows, open(out / "runs.json", "w"))
    json.dump(summary, open(out / "summary.json", "w"), ensure_ascii=False)
    print("@@SUMMARY@@" + json.dumps(summary, separators=(",", ":"), ensure_ascii=False) + "@@END@@")
    print("@@RUNS@@" + base64.b64encode(gzip.compress(json.dumps(rows).encode())).decode() + "@@END@@")


if __name__ == "__main__":
    main()
