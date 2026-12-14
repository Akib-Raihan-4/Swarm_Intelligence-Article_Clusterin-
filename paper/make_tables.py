"""Build the tables and figures of the IEEE clustering paper from summary.json.
Usage (from paper/): python text.py && python make_tables.py ../results/summary_paper.json template.tex text.json PSO_GWO_clustering.tex
text.json holds the hand-written ABSTRACT/RESULTS/DISCUSSION/CONCLUSION, which may use the
__TAB_MAIN__, __TAB_STATS__, __FIG_CONV__, __FIG_K__, __TAB_CLUST__ placeholders."""
import json, sys

S = json.load(open(sys.argv[1]))
tpl = open(sys.argv[2]).read()
text = json.load(open(sys.argv[3]))
M = ["KM++(10)", "KM++(B)", "PSO", "GWO", "PSO++", "GWO++", "PSO-KM", "GWO-KM"]
NAME = {"KM++(10)": "K-Means++(10)", "KM++(B)": "K-Means++(B)"}
W, N = S["wiki_tfidf|K=10"], S["ng5|K=5"]


def ms(st, k, p=2, scale=1):
    m, s = st[k]
    return f"{m*scale:.{p}f}$\\pm${s*scale:.{p}f}"


def best(D, k, low=True):
    vals = {m: D["stats"][m][k][0] for m in M}
    return (min if low else max)(vals, key=vals.get)


rows = []
bw = {k: best(W, k, k != "sil") for k in ("sse", "sil")}
bn = {k: best(N, k, k == "sse") for k in ("sse", "nmi", "ari")}
for m in M:
    w, n = W["stats"][m], N["stats"][m]
    def b(txt, cond): return f"\\textbf{{{txt}}}" if cond else txt
    rows.append(" & ".join([
        NAME.get(m, m),
        b(ms(w, "sse"), bw["sse"] == m), b(f"{w['sil'][0]:.3f}", bw["sil"] == m),
        f"{w['tiny'][0]:.1f}", f"{100*w['largest'][0]:.0f}",
        b(ms(n, "sse", 1), bn["sse"] == m), b(f"{n['nmi'][0]:.3f}", bn["nmi"] == m),
        b(f"{n['ari'][0]:.3f}", bn["ari"] == m), f"{n['tiny'][0]:.1f}",
        f"{W['avg_rank'][m]:.2f}/{N['avg_rank'][m]:.2f}",
        f"{w['time'][0]:.1f}/{n['time'][0]:.1f}"]) + " \\\\")
    if m in ("KM++(B)", "GWO++"):
        rows[-1] += "\n\\midrule"
TAB_MAIN = r"""\begin{table*}[t]
\centering
\caption{Main results over %d paired runs (mean$\pm$std; best in bold). $\le$2: clusters with at most two documents; Lar.: share of documents in the largest cluster; Rank: mean Friedman rank of SSE (Wikipedia/20NG); Time: seconds per run on a T4 GPU.}
\label{tab:main}
\small
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}l cccc cccc cc@{}}
\toprule
 & \multicolumn{4}{c}{Wikipedia-500, TF-IDF, $K=10$} & \multicolumn{4}{c}{20NG-5, TF-IDF, $K=5$} & & \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
Method & SSE & Sil.\ (cos) & $\le$2 & Lar.\ (\%%) & SSE & NMI & ARI & $\le$2 & Rank & Time (s)\\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}""" % (W["n"], "\n".join(rows))


def p_fmt(p):
    if p < 1e-4:
        return "$<10^{-4}$"
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}".replace("e-0", "e-")


srows = []
for pair in W["pairs_holm"]:
    a, b_ = pair.split(" vs ")
    pw, ww = W["pairs_holm"][pair]; pn, wn = N["pairs_holm"][pair]
    srows.append(f"{NAME.get(a, a)} vs {NAME.get(b_, b_)} & {p_fmt(pw)} & {100*ww:.0f} & {p_fmt(pn)} & {100*wn:.0f} \\\\")
TAB_STATS = r"""\begin{table}[t]
\centering
\caption{Statistical tests on SSE. Friedman $p$: Wikipedia %s, 20NG %s. Pairwise: two-sided Wilcoxon signed-rank tests, Holm-adjusted; Win: \%% of paired runs in which the first method has lower SSE.}
\label{tab:stats}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
 & \multicolumn{2}{c}{Wikipedia-500} & \multicolumn{2}{c}{20NG-5}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Comparison & $p_{\mathrm{Holm}}$ & Win & $p_{\mathrm{Holm}}$ & Win\\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}""" % (p_fmt(W["friedman_p"]), p_fmt(N["friedman_p"]), "\n".join(srows))

STYLE = {"PSO": "dashed, mark=o", "GWO": "dashed, mark=square", "PSO++": "dotted, mark=o", "GWO++": "dotted, mark=square",
         "PSO-KM": "solid, mark=*", "GWO-KM": "solid, mark=square*"}


def conv(ds, K):
    out = []
    for m, st in STYLE.items():
        c = S["curves"][f"{ds}|{K}|{m}"]
        out.append(f"\\addplot[black, thick, {st}, mark size=1.2pt, mark repeat=4] coordinates {{"
                   + " ".join(f"({50*(i+1)},{v:.3f})" for i, v in enumerate(c)) + f"}};\n\\addlegendentry{{{m}}}")
    km = S[f"{ds}|K={K}"]["stats"]
    out.append(f"\\addplot[gray, thick, dashdotted] coordinates {{(50,{km['KM++(10)']['sse'][0]:.3f}) (1000,{km['KM++(10)']['sse'][0]:.3f})}};\n\\addlegendentry{{K-Means++(10)}}")
    out.append(f"\\addplot[gray, very thick] coordinates {{(50,{km['KM++(B)']['sse'][0]:.3f}) (1000,{km['KM++(B)']['sse'][0]:.3f})}};\n\\addlegendentry{{K-Means++(B)}}")
    return "\n".join(out)


FIG_CONV = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[width=0.97\linewidth, height=5.6cm, xlabel={Iteration}, ylabel={Best SSE (mean)}, xmin=0, xmax=1000,
  legend columns=3, legend style={font=\scriptsize, at={(0.5,-0.3)}, anchor=north, cells={anchor=west}, /tikz/every even column/.append style={column sep=3pt}},
  tick label style={font=\footnotesize}, label style={font=\footnotesize}, grid=major, grid style={gray!20}]
%s
\end{axis}
\end{tikzpicture}
\caption{Mean best-so-far SSE on Wikipedia-500 ($K=10$, %d runs). The two horizontal lines are the K-Means++ baselines.}
\label{fig:conv}
\end{figure}""" % (conv("wiki_tfidf", 10), W["n"])

SWEEP_M = ["KM++(10)", "PSO", "GWO", "PSO++", "GWO++", "PSO-KM", "GWO-KM"]
KST = {"KM++(10)": "gray, dashdotted, mark=triangle", **STYLE}


def sweep(ds, metric, ref=None):
    out = []
    for m in SWEEP_M:
        pts = []
        for K in (5, 10, 15, 20):
            st = S[f"{ds}|K={K}"]["stats"]
            v = st[m][metric][0]
            if ref:
                v = 100 * (v - st[ref][metric][0]) / st[ref][metric][0]
            pts.append(f"({K},{v:.3f})")
        out.append(f"\\addplot[black, thick, {KST[m]}, mark size=1.5pt] coordinates {{{' '.join(pts)}}};\n\\addlegendentry{{{NAME.get(m, m)}}}")
    return "\n".join(out)


FIG_K = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[width=\linewidth, height=4.4cm, ylabel={SSE gap to K-Means++(B) (\%%)}, xtick={5,10,15,20},
  title={(a) Wikipedia-500}, title style={font=\footnotesize, yshift=-1ex},
  legend columns=3, legend style={font=\scriptsize, at={(0.5,1.18)}, anchor=south},
  tick label style={font=\footnotesize}, label style={font=\footnotesize}, grid=major, grid style={gray!20}]
%s
\end{axis}
\end{tikzpicture}\\[1mm]
\begin{tikzpicture}
\begin{axis}[width=\linewidth, height=4.0cm, xlabel={Number of clusters $K$}, ylabel={NMI}, xtick={5,10,15,20},
  title={(b) 20NG-5}, title style={font=\footnotesize, yshift=-1ex},
  tick label style={font=\footnotesize}, label style={font=\footnotesize}, grid=major, grid style={gray!20}]
%s
\end{axis}
\end{tikzpicture}
\caption{Effect of $K$ (%d runs per point). (a) Relative SSE gap to K-Means++(B); (b) NMI with the five 20NG topics.}
\label{fig:k}
\end{figure}""" % (sweep("wiki_tfidf", "sse", "KM++(B)"), sweep("ng5", "nmi"), S["wiki_tfidf|K=5"]["n"])
# The legend is drawn once, above panel (a); remove it from panel (b).
FIG_K = FIG_K.split("\\begin{tikzpicture}\n\\begin{axis}[width=\\linewidth, height=4.0cm")
FIG_K[1] = "\n".join(l for l in FIG_K[1].split("\n") if not l.startswith("\\addlegendentry"))
FIG_K = "\\begin{tikzpicture}\n\\begin{axis}[width=\\linewidth, height=4.0cm".join(FIG_K)


def esc(s):
    return s.replace("&", "\\&").replace("_", "\\_").replace("#", "\\#").replace("%", "\\%")


def clust_rows(m, n):
    cl = S["clusters"][m]
    sizes = ", ".join(str(c["size"]) for c in cl)
    rows = [f"\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{{NAME.get(m, m)}}} (sizes: {sizes})}}\\\\"]
    for c in cl[:n]:
        rows.append(f"{c['size']} & {esc(', '.join(c['words'][:5]))} & {esc(c['title'])} \\\\")
    return "\n".join(rows)


TAB_CLUST = r"""\begin{table}[t]
\centering
\caption{Largest clusters of the lowest-SSE run on Wikipedia-500: size, top centroid terms, and the article closest to the centroid.}
\label{tab:clusters}
\footnotesize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{@{}rp{0.50\linewidth}p{0.37\linewidth}@{}}
\toprule
$|C|$ & Top terms & Closest article\\
\midrule
%s
\midrule
%s
\bottomrule
\end{tabular}
\end{table}""" % (clust_rows("KM++(10)", 5), clust_rows("GWO", 3))

ng = S.get("ng_shape", [0, 0])
out = tpl
for k, v in text.items():
    out = out.replace(f"__{k}__", v)
for k, v in {"TAB_MAIN": TAB_MAIN, "TAB_STATS": TAB_STATS, "FIG_CONV": FIG_CONV, "FIG_K": FIG_K, "TAB_CLUST": TAB_CLUST,
             "RUNS": str(W["n"]), "RUNSM1": str(W["n"] - 1), "SWEEP": str(S["wiki_tfidf|K=5"]["n"]),
             "NGDOCS": f"{ng[0]:,}", "NGTERMS": f"{ng[1]:,}"}.items():
    out = out.replace(f"__{k}__", v)
assert "__" not in out.replace("\\_\\_", ""), [l for l in out.split("\n") if "__" in l][:3]
open(sys.argv[4], "w").write(out)
print("ok", len(out))
