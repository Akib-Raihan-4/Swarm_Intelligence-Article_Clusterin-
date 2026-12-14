"""K-Means-seeded PSO and GWO for document clustering: every experiment in the paper.

Methods (30 agents x 1,000 iterations = 30,000 fitness evaluations for every swarm variant):
  KM++(10)    K-Means++ with 10 restarts (the usual default)
  KM++(B)     K-Means++ restarted until the same 30,000-evaluation budget is spent
  PSO, GWO    agents start from K random documents
  PSO++, GWO++  agents start from K-Means++ seeds (isolates the effect of initialisation)
  PSO-KM, GWO-KM  hybrids: K-Means++ seeds, one agent replaced by a K-Means solution,
                  and two Lloyd steps on the global best every 50 iterations
Run i of every method uses seed i, so all swarm variants of the same family start from the
same initial population and the Wilcoxon tests are genuinely paired.

Usage: python doc_clustering.py --runs 20 --sweep-runs 10 --out results   (GPU recommended)
"""
import argparse, base64, csv, gzip, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, normalized_mutual_info_score

DATA = Path(__file__).parent / "data"
POP, ITERS, REFINE_EVERY, REFINE_STEPS = 30, 1000, 50, 2
NG_CATS = ["comp.graphics", "rec.sport.hockey", "sci.med", "sci.space", "talk.politics.guns"]
METHODS = ["KM++(10)", "KM++(B)", "PSO", "GWO", "PSO++", "GWO++", "PSO-KM", "GWO-KM"]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def l2(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def load(name):
    """Returns X (docs x terms, float32), labels or None, vocabulary, titles or None."""
    if name.startswith("wiki"):
        R = np.loadtxt(DATA / "wikipedia_td.txt").T  # stored as terms x documents
        words = [r[0] for r in csv.reader(open(DATA / "dictionary.csv", encoding="utf-8"))]
        titles = [r[0].replace("_", " ") for r in csv.reader(open(DATA / "titles.csv", encoding="utf-8"))]
        if name == "wiki_relfreq":
            X = R
        else:  # TF-IDF from the relative term frequencies, smooth idf, L2-normalised rows
            n = len(R)
            idf = np.log((1 + n) / (1 + (R > 0).sum(0))) + 1
            X = l2(R * idf)
        return X.astype(np.float32), None, words, titles
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.feature_extraction.text import TfidfVectorizer
    d = fetch_20newsgroups(subset="all", categories=NG_CATS, remove=("headers", "footers", "quotes"), random_state=0)
    vec = TfidfVectorizer(stop_words="english", max_df=0.5, min_df=5, max_features=5000)
    X = vec.fit_transform(d.data).toarray().astype(np.float32)
    keep = X.sum(1) > 0
    return X[keep], np.asarray(d.target)[keep], list(vec.get_feature_names_out()), None


class Problem:
    def __init__(self, X):
        self.X = torch.tensor(X, device=DEV)
        self.n = len(X)
        self.x2 = (self.X ** 2).sum(1)
        self.lo, self.hi = self.X.min(0).values, self.X.max(0).values
        Xn = F.normalize(self.X, dim=1)
        self.cosdist = (1 - Xn @ Xn.T).clamp_min(0)  # for the cosine silhouette
        self.evals = 0

    def dists(self, C):  # C: (P, K, D) -> squared distances (N, P, K)
        P, K, D = C.shape
        Cf = C.reshape(P * K, D)
        d = self.x2[:, None] - 2 * self.X @ Cf.T + (Cf ** 2).sum(1)[None]
        return d.clamp_min(0).reshape(self.n, P, K)

    def sse(self, C):
        self.evals += C.shape[0]
        return self.dists(C).min(2).values.sum(0)

    def lloyd(self, C, steps):
        for _ in range(steps):
            self.evals += C.shape[0]
            oh = F.one_hot(self.dists(C).argmin(2), C.shape[1]).to(C.dtype)  # (N, P, K)
            cnt = oh.sum(0)
            S = torch.einsum("npk,nd->pkd", oh, self.X)
            C = torch.where(cnt[..., None] > 0, S / cnt.clamp_min(1)[..., None], C)  # empty cluster keeps its centroid
        return C

    def kmpp(self, P, K, g):
        """K-Means++ seeding (Arthur & Vassilvitskii) for P independent solutions at once."""
        C = self.X[torch.randint(self.n, (P,), generator=g, device=DEV)][:, None]
        for _ in range(1, K):
            d = self.dists(C).min(2).values.T + 1e-12  # (P, N)
            C = torch.cat([C, self.X[torch.multinomial(d, 1, generator=g).squeeze(1)][:, None]], 1)
        return C

    def random_init(self, P, K, g):
        return self.X[torch.rand(P, self.n, generator=g, device=DEV).argsort(1)[:, :K]]


def kmeans_restarts(prob, K, g, restarts, steps, batch=100):
    best, bf = None, float("inf")
    for s in range(0, restarts, batch):
        C = prob.lloyd(prob.kmpp(min(batch, restarts - s), K, g), steps)
        f = prob.sse(C)
        i = int(f.argmin())
        if f[i] < bf:
            best, bf = C[i].clone(), float(f[i])
    return best, bf, []


def start(prob, K, init, g):
    pos = prob.random_init(POP, K, g) if init == "random" else prob.kmpp(POP, K, g)
    if init == "hybrid":
        pos[0:1] = prob.lloyd(pos[0:1], 100)  # one agent becomes a converged K-Means solution
    return pos


def pso(prob, K, init, g, w=(0.9, 0.4), c=1.5):
    pos = start(prob, K, init, g)
    vmax = 0.2 * (prob.hi - prob.lo)
    vel = torch.zeros_like(pos)
    f = prob.sse(pos)
    pbest, pfit = pos.clone(), f.clone()
    i = int(pfit.argmin()); gbest, gfit = pbest[i].clone(), pfit[i].clone()
    hist = []
    for t in range(ITERS):
        wt = w[0] - (w[0] - w[1]) * t / (ITERS - 1)
        r1 = torch.rand(pos.shape, generator=g, device=DEV)
        r2 = torch.rand(pos.shape, generator=g, device=DEV)
        vel = torch.maximum(torch.minimum(wt * vel + c * r1 * (pbest - pos) + c * r2 * (gbest - pos), vmax), -vmax)
        pos = torch.maximum(torch.minimum(pos + vel, prob.hi), prob.lo)
        f = prob.sse(pos)
        better = f < pfit
        pbest[better], pfit[better] = pos[better], f[better]
        i = int(pfit.argmin())
        if pfit[i] < gfit:
            gbest, gfit = pbest[i].clone(), pfit[i].clone()
        if init == "hybrid" and (t + 1) % REFINE_EVERY == 0:
            gr = prob.lloyd(gbest[None], REFINE_STEPS); fr = prob.sse(gr)[0]
            if fr < gfit:  # keep the refined solution in the swarm memory (replaces the worst personal best)
                gbest, gfit = gr[0].clone(), fr
                j = int(pfit.argmax()); pbest[j], pfit[j] = gr[0], fr
        if (t + 1) % 10 == 0:
            hist.append(float(gfit))
    return gbest, float(gfit), hist


def gwo(prob, K, init, g):
    pos = start(prob, K, init, g)
    f = prob.sse(pos)
    o = f.argsort()[:3]
    leaders, lfit = pos[o].clone(), f[o].clone()  # alpha, beta, delta (elitist)
    hist = []
    for t in range(ITERS):
        a = 2 - 2 * t / (ITERS - 1)
        new = torch.zeros_like(pos)
        for L in leaders:
            A = 2 * a * torch.rand(pos.shape, generator=g, device=DEV) - a
            Cc = 2 * torch.rand(pos.shape, generator=g, device=DEV)
            new += L - A * (Cc * L - pos).abs()
        pos = torch.maximum(torch.minimum(new / 3, prob.hi), prob.lo)
        f = prob.sse(pos)
        pool, pf = torch.cat([leaders, pos]), torch.cat([lfit, f])
        if init == "hybrid" and (t + 1) % REFINE_EVERY == 0:
            gr = prob.lloyd(leaders[0:1], REFINE_STEPS)
            pool, pf = torch.cat([pool, gr]), torch.cat([pf, prob.sse(gr)])
        o = pf.argsort()[:3]
        leaders, lfit = pool[o].clone(), pf[o].clone()
        if (t + 1) % 10 == 0:
            hist.append(float(lfit[0]))
    return leaders[0], float(lfit[0]), hist


def run_method(prob, K, method, seed):
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    if method == "KM++(10)":
        return kmeans_restarts(prob, K, g, 10, 100)
    if method == "KM++(B)":
        return kmeans_restarts(prob, K, g, POP * ITERS // 30, 30)  # 1,000 restarts x 30 Lloyd steps
    algo = pso if method.startswith("PSO") else gwo
    init = {"": "random", "++": "kmpp", "-KM": "hybrid"}[method[3:]]
    return algo(prob, K, init, g)


def silhouette(prob, lab, K):
    oh = F.one_hot(lab, K).float()
    S, cnt = prob.cosdist @ oh, oh.sum(0)
    idx = torch.arange(prob.n, device=DEV)
    own = cnt[lab]
    a = S[idx, lab] / (own - 1).clamp_min(1)
    mean_other = S / cnt.clamp_min(1)
    mean_other[idx, lab] = float("inf")
    mean_other[:, cnt == 0] = float("inf")
    b = mean_other.min(1).values
    s = torch.where(own > 1, (b - a) / torch.maximum(a, b).clamp_min(1e-12), torch.zeros_like(a))
    return float(s.mean()) if int((cnt > 0).sum()) > 1 else float("nan")


def evaluate(prob, C, y, K):
    lab = prob.dists(C[None])[:, 0].argmin(1)
    sizes = torch.bincount(lab, minlength=K).cpu().numpy()
    l = lab.cpu().numpy()
    r = {"sil": silhouette(prob, lab, K), "nonempty": int((sizes > 0).sum()), "tiny": int((sizes <= 2).sum()),
         "largest": float(sizes.max() / prob.n)}
    r["db"] = float(davies_bouldin_score(prob.X.cpu().numpy(), l)) if r["nonempty"] > 1 else float("nan")
    if y is not None:
        r["nmi"], r["ari"] = float(normalized_mutual_info_score(y, l)), float(adjusted_rand_score(y, l))
    return r, sizes, l


def describe(prob, C, sizes, lab, words, titles, top=6):
    X, out = prob.X.cpu().numpy(), []
    Cn = C.cpu().numpy()
    for j in np.argsort(-sizes):
        if sizes[j] == 0:
            continue
        idx = np.where(lab == j)[0]
        near = idx[np.argsort(((X[idx] - Cn[j]) ** 2).sum(1))][0]
        out.append({"size": int(sizes[j]), "words": [words[i] for i in np.argsort(-Cn[j])[:top]], "title": titles[near]})
    return out


def experiment(dataset, Ks, seeds, rows, curves=None, clusters=None):
    X, y, words, titles = load(dataset)
    prob = Problem(X)
    print(f"{dataset}: {X.shape[0]} docs x {X.shape[1]} terms", flush=True)
    for K in Ks:
        best = {}
        for seed in seeds:
            for m in METHODS:
                prob.evals = 0
                if DEV.type == "cuda": torch.cuda.synchronize()
                t0 = time.perf_counter()
                C, fit, hist = run_method(prob, K, m, seed)
                if DEV.type == "cuda": torch.cuda.synchronize()
                r, sizes, lab = evaluate(prob, C, y, K)
                rows.append({"data": dataset, "K": K, "method": m, "seed": seed, "sse": fit,
                             "time": time.perf_counter() - t0, "evals": prob.evals, **r})
                if curves is not None and hist:
                    curves.setdefault(f"{dataset}|{K}|{m}", []).append(hist)
                if clusters is not None and (m not in best or fit < best[m][0]):
                    best[m] = (fit, C.clone(), sizes, lab)
            print(f"  K={K} seed {seed} done", flush=True)
        if clusters is not None and titles is not None:
            for m in ("KM++(10)", "GWO", "GWO-KM"):
                clusters[m] = describe(prob, best[m][1], best[m][2], best[m][3], words, titles)


def holm(pvals):
    order = np.argsort(pvals); adj = np.empty(len(pvals)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(pvals) - r) * pvals[i]); adj[i] = min(1.0, run)
    return adj


def summarise(rows, curves):
    out = {}
    for key in sorted({(r["data"], r["K"]) for r in rows}):
        sub = [r for r in rows if (r["data"], r["K"]) == key]
        seeds = sorted({r["seed"] for r in sub})
        S = {m: np.array([next(r["sse"] for r in sub if r["method"] == m and r["seed"] == s) for s in seeds]) for m in METHODS}
        stats = {}
        for m in METHODS:
            rs = [r for r in sub if r["method"] == m]
            stats[m] = {k: [float(np.nanmean([r[k] for r in rs])), float(np.nanstd([r[k] for r in rs], ddof=1))]
                        for k in rs[0] if k not in ("data", "K", "method", "seed")}
        M = np.stack([S[m] for m in METHODS], 1)
        ranks = np.argsort(np.argsort(M, 1), 1) + 1
        res = {"n": len(seeds), "stats": stats, "avg_rank": dict(zip(METHODS, ranks.mean(0).round(2).tolist()))}
        if len(seeds) >= 5:
            res["friedman_p"] = float(friedmanchisquare(*[S[m] for m in METHODS]).pvalue)
            ctrl = METHODS[int(ranks.mean(0).argmin())]
            others = [m for m in METHODS if m != ctrl]
            raw = [float(wilcoxon(S[ctrl], S[m]).pvalue) if np.any(S[ctrl] != S[m]) else 1.0 for m in others]
            res["control"], res["holm_vs_control"] = ctrl, dict(zip(others, holm(np.array(raw)).tolist()))
            pairs = [("PSO", "GWO"), ("PSO++", "GWO++"), ("PSO-KM", "GWO-KM"), ("PSO-KM", "KM++(10)"),
                     ("GWO-KM", "KM++(10)"), ("PSO-KM", "KM++(B)"), ("GWO-KM", "KM++(B)"), ("GWO", "GWO++")]
            praw = [float(wilcoxon(S[a], S[b]).pvalue) if np.any(S[a] != S[b]) else 1.0 for a, b in pairs]
            res["pairs_holm"] = {f"{a} vs {b}": [p, float(np.mean(S[a] < S[b]))]
                                 for (a, b), p in zip(pairs, holm(np.array(praw)).tolist())}
        out[f"{key[0]}|K={key[1]}"] = res
    out["curves"] = {k: np.mean(v, 0)[4::5].round(4).tolist() for k, v in curves.items()}  # every 50 iterations
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--sweep-runs", type=int, default=10)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    rows, curves, clusters = [], {}, {}
    main_seeds, sweep_seeds = range(a.runs), range(a.sweep_runs)
    experiment("wiki_tfidf", [10], main_seeds, rows, curves, clusters)
    experiment("ng5", [5], main_seeds, rows, curves)
    experiment("wiki_relfreq", [10], main_seeds, rows)               # ablation: original features
    experiment("wiki_tfidf", [5, 15, 20], sweep_seeds, rows)         # K sweep (K=10 comes from the main run)
    experiment("ng5", [10, 15, 20], sweep_seeds, rows)
    summary = summarise(rows, curves)
    summary["clusters"] = clusters
    json.dump(rows, open(out / "runs.json", "w"))
    json.dump(summary, open(out / "summary.json", "w"))
    print("@@SUMMARY@@" + json.dumps(summary, separators=(",", ":")) + "@@END@@")
    print("@@RUNS@@" + base64.b64encode(gzip.compress(json.dumps(rows).encode())).decode() + "@@END@@")


if __name__ == "__main__":
    main()
