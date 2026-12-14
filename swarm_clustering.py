"""PSO vs GWO for document clustering (Wikipedia, 500 articles, K=10).

Rewrite of the 2023 notebook. Fixes: the matrix is term x document, so it is
transposed to cluster articles (not words); fitness is the true SSE; GWO follows
Mirjalili et al. (2014) with alpha/beta/delta re-ranked every iteration.
Run:  python swarm_clustering.py  [--runs 20] [--iters 100 500 1000]
"""
import argparse, csv, json, time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

DATA = Path(__file__).parent / "data"
K = 10


def load():
    X = np.loadtxt(DATA / "wikipedia_td.txt").T  # (500 docs, 4423 words)
    words = [r[0] for r in csv.reader(open(DATA / "dictionary.csv", encoding="utf-8"))]
    titles = [r[0].replace("_", " ") for r in csv.reader(open(DATA / "titles.csv", encoding="utf-8"))]
    assert X.shape == (len(titles), len(words))
    return X, words, titles


def sse(X, x2, C):
    """SSE of each candidate. C: (pop, K, d) -> (pop,). Vectorised via ||x||^2 - 2x.c + ||c||^2."""
    P, k, d = C.shape
    Cf = C.reshape(P * k, d)
    D = x2[:, None] - 2 * X @ Cf.T + (Cf ** 2).sum(1)[None]          # (n, P*k)
    return np.maximum(D.reshape(len(X), P, k).min(2), 0).sum(0)


def init_pop(X, pop, rng):
    # Each agent starts from K distinct random documents (standard for centroid-encoded clustering).
    return np.stack([X[rng.choice(len(X), K, replace=False)] for _ in range(pop)])


def pso(X, iters, rng, pop=30, w=(0.9, 0.4), c1=1.5, c2=1.5):
    x2 = (X ** 2).sum(1)
    lo, hi = X.min(0), X.max(0)
    vmax = 0.2 * (hi - lo)
    pos = init_pop(X, pop, rng)
    vel = np.zeros_like(pos)
    f = sse(X, x2, pos)
    pbest, pfit = pos.copy(), f.copy()
    g = pfit.argmin(); gbest, gfit = pbest[g].copy(), pfit[g]
    hist = []
    for t in range(iters):
        wt = w[0] - (w[0] - w[1]) * t / max(iters - 1, 1)          # linearly decreasing inertia
        r1, r2 = rng.random(pos.shape), rng.random(pos.shape)
        vel = np.clip(wt * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos), -vmax, vmax)
        pos = np.clip(pos + vel, lo, hi)
        f = sse(X, x2, pos)
        better = f < pfit
        pbest[better], pfit[better] = pos[better], f[better]
        if pfit.min() < gfit:
            g = pfit.argmin(); gbest, gfit = pbest[g].copy(), pfit[g]
        hist.append(gfit)
    return gbest, gfit, np.array(hist)


def gwo(X, iters, rng, pop=30):
    x2 = (X ** 2).sum(1)
    lo, hi = X.min(0), X.max(0)
    pos = init_pop(X, pop, rng)
    f = sse(X, x2, pos)
    order = f.argsort()
    leaders, lfit = pos[order[:3]].copy(), f[order[:3]].copy()     # alpha, beta, delta
    hist = []
    for t in range(iters):
        a = 2 - 2 * t / max(iters - 1, 1)                           # 2 -> 0
        new = np.zeros_like(pos)
        for L in leaders:
            A = 2 * a * rng.random(pos.shape) - a
            C = 2 * rng.random(pos.shape)
            new += L - A * np.abs(C * L - pos)
        pos = np.clip(new / 3, lo, hi)
        f = sse(X, x2, pos)
        # re-rank leaders over current pack + previous leaders (elitist)
        allp, allf = np.concatenate([leaders, pos]), np.concatenate([lfit, f])
        o = allf.argsort()[:3]
        leaders, lfit = allp[o].copy(), allf[o].copy()
        hist.append(lfit[0])
    return leaders[0], lfit[0], np.array(hist)


def kmeans(X, rng):
    km = KMeans(K, n_init=10, random_state=int(rng.integers(1 << 31))).fit(X)
    return km.cluster_centers_, km.inertia_


def evaluate(X, C):
    labels = (((X[:, None] - C[None]) ** 2).sum(2)).argmin(1)
    ok = len(set(labels)) > 1
    return labels, {
        "silhouette_cos": float(silhouette_score(X, labels, metric="cosine")) if ok else float("nan"),
        "davies_bouldin": float(davies_bouldin_score(X, labels)) if ok else float("nan"),
        "non_empty": int(len(set(labels))),
    }


def describe(X, C, labels, words, titles, top=10):
    out = []
    for j, c in enumerate(C):
        idx = np.where(labels == j)[0]
        near = idx[np.argsort(((X[idx] - c) ** 2).sum(1))][:top]
        out.append({"cluster": j + 1, "size": int(len(idx)),
                    "top_words": [words[i] for i in np.argsort(-c)[:top]],
                    "top_titles": [titles[i] for i in near]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--iters", type=int, nargs="+", default=[100, 500, 1000])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    X, words, titles = load()

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    summary, best_models = {}, {}
    for T in a.iters:
        rec = {"PSO": [], "GWO": [], "KMeans": []}
        curves = {"PSO": [], "GWO": []}
        for r in range(a.runs):
            for name, fn in (("PSO", pso), ("GWO", gwo)):
                t0 = time.perf_counter()
                C, fit, h = fn(X, T, np.random.default_rng(1000 * T + r))
                rec[name].append({"sse": float(fit), "time": time.perf_counter() - t0, **evaluate(X, C)[1]})
                curves[name].append(h)
                if T == max(a.iters) and (name not in best_models or fit < best_models[name][1]):
                    best_models[name] = (C, fit)
            if T == a.iters[0]:
                t0 = time.perf_counter()
                C, fit = kmeans(X, np.random.default_rng(r))
                rec["KMeans"].append({"sse": float(fit), "time": time.perf_counter() - t0, **evaluate(X, C)[1]})
                if "KMeans" not in best_models or fit < best_models["KMeans"][1]:
                    best_models["KMeans"] = (C, fit)
        s = {}
        for name, rows in rec.items():
            if not rows: continue
            arr = {k: np.array([row[k] for row in rows]) for k in rows[0]}
            s[name] = {k: {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v)), "best": float(np.nanmin(v))} for k, v in arr.items()}
        p = wilcoxon([x["sse"] for x in rec["PSO"]], [x["sse"] for x in rec["GWO"]]).pvalue
        s["wilcoxon_p_PSO_vs_GWO"] = float(p)
        for name in curves:  # mean/std convergence curve, every 10th iteration, for plotting (pgfplots)
            H = np.array(curves[name]); idx = np.unique(np.r_[0:T:10, T - 1])
            s[name]["curve"] = {"iter": (idx + 1).tolist(), "mean": H.mean(0)[idx].tolist(), "std": H.std(0)[idx].tolist()}
        summary[T] = s
        print(f"T={T}: PSO {s['PSO']['sse']['mean']:.3f}±{s['PSO']['sse']['std']:.3f} | "
              f"GWO {s['GWO']['sse']['mean']:.3f}±{s['GWO']['sse']['std']:.3f} | p={p:.2e}", flush=True)

        plt.figure(figsize=(4.2, 3))
        for name, col in (("PSO", "tab:blue"), ("GWO", "tab:orange")):
            H = np.array(curves[name]); m, sd = H.mean(0), H.std(0)
            plt.plot(np.arange(1, T + 1), m, color=col, label=name)
            plt.fill_between(np.arange(1, T + 1), m - sd, m + sd, color=col, alpha=0.2)
        if "KMeans" in summary[a.iters[0]]:
            plt.axhline(summary[a.iters[0]]["KMeans"]["sse"]["mean"], color="k", ls="--", lw=1, label="K-Means")
        plt.xlabel("Iteration"); plt.ylabel("Best SSE"); plt.legend(); plt.tight_layout()
        plt.savefig(out / f"convergence_{T}.pdf"); plt.savefig(out / f"convergence_{T}.png", dpi=200); plt.close()

    clusters = {n: describe(X, C, evaluate(X, C)[0], words, titles) for n, (C, _) in best_models.items()}
    json.dump({"summary": summary, "clusters": clusters}, open(out / "results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
