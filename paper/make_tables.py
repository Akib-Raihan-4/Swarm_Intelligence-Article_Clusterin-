"""Build the tables and figures of the Bangla clustering paper from bangla_clustering.py's summary.json.
Usage (from paper/): python text.py && python make_tables.py ../results/summary_bangla.json template.tex text.json bangla_swarm_clustering.tex
text.json holds the written ABSTRACT/RESULTS/DISCUSSION/CONCLUSION, which may use the
__TAB_NMI__, __TAB_STATS__, __TAB_BAL__, __FIG_NMI__ and __FIG_CONV__ placeholders."""
import json, sys

S = json.load(open(sys.argv[1]))
tpl = open(sys.argv[2]).read()
text = json.load(open(sys.argv[3]))
M = ["KM++(10)", "KM++(B)", "PSO", "GWO", "PSO++", "GWO++", "PSO-KM", "GWO-KM"]
NAME = {"KM++(10)": "K-Means++(10)", "KM++(B)": "K-Means++(B)"}
CORP = [("prothomalo", "Prothom Alo"), ("potrika", "Potrika")]
REPS = [("tfidf", "TF-IDF"), ("labse", "LaBSE"), ("me5", "mE5"), ("bnsb", "BnSB")]
CFG = [(c, r) for c, _ in CORP for r, _ in REPS]
R = {cr: S[f"{cr[0]}|{cr[1]}|K=8"] for cr in CFG}
N_RUNS = R[CFG[0]]["n"]


def st(cr, m, k):
    return R[cr]["stats"][m][k][0]


def p_fmt(p):
    if p < 1e-4:
        return "$<$1e-4"
    return f"{p:.3f}" if p >= 0.001 else f"{p:.0e}".replace("e-0", "e-")


# Table: NMI and relative SSE gap for every method and configuration
head = " & ".join(n for _, n in REPS) + " & " + " & ".join(n for _, n in REPS)
nmi_rows, gap_rows = [], []
best_nmi = {cr: max(M, key=lambda m: st(cr, m, "nmi")) for cr in CFG}
for m in M:
    cells = []
    for cr in CFG:
        v = f"{st(cr, m, 'nmi'):.3f}"
        cells.append(f"\\textbf{{{v}}}" if best_nmi[cr] == m else v)
    nmi_rows.append(f"{NAME.get(m, m)} & " + " & ".join(cells) + " \\\\")
    if m != "KM++(B)":
        gaps = [100 * (st(cr, m, "sse") - st(cr, "KM++(B)", "sse")) / st(cr, "KM++(B)", "sse") for cr in CFG]
        gap_rows.append(f"{NAME.get(m, m)} & " + " & ".join(f"{g:.1f}" for g in gaps) + " \\\\")
    if m in ("KM++(B)", "GWO++"):
        nmi_rows[-1] += "\n\\midrule"
    if m == "GWO++":
        gap_rows[-1] += "\n\\midrule"
TAB_NMI = r"""\begin{table*}[t]
\centering
\caption{Topic recovery and objective value over %d paired runs ($K=8$). Top: mean NMI with the category labels (best per column in bold). Bottom: mean SSE gap to K-Means++(B) in percent (lower is better; K-Means++(B) has the lowest SSE in every column). BnSB: Bangla SBERT.}
\label{tab:nmi}
\small
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}l cccc cccc@{}}
\toprule
 & \multicolumn{4}{c}{Prothom Alo} & \multicolumn{4}{c}{Potrika}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
Method & %s\\
\midrule
\multicolumn{9}{@{}l}{\emph{NMI}}\\
%s
\midrule
\multicolumn{9}{@{}l}{\emph{SSE gap to K-Means++(B) (\%%)}}\\
%s
\bottomrule
\end{tabular}
\end{table*}""" % (N_RUNS, head, "\n".join(nmi_rows), "\n".join(gap_rows))

# Table: statistics per configuration
srows = []
for c, cn in CORP:
    srows.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{cn}}}}}\\\\")
    for r, rn in REPS:
        cr = (c, r)
        ph = R[cr]["pairs_holm"]
        def pw(pair, flip=False):
            p, w = ph[pair]
            return f"{p_fmt(p)} & {100*(1-w if flip else w):.0f}"
        srows.append(f"{rn} & {p_fmt(R[cr]['friedman_p'])} & {pw('PSO vs GWO', True)} & {pw('GWO-KM vs KM++(10)')} \\\\")
TAB_STATS = r"""\begin{table}[t]
\centering
\caption{Statistical tests on SSE (%d paired runs). Friedman: all eight methods. Pairs: two-sided Wilcoxon signed-rank tests, Holm-adjusted over eight planned pairs; W: \%% of runs in which the first-named method has the lower SSE.}
\label{tab:stats}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}l c cc cc@{}}
\toprule
 & & \multicolumn{2}{c}{GWO vs PSO} & \multicolumn{2}{c}{GWO-KM vs KM++(10)}\\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Rep. & Friedman $p$ & $p_{\mathrm{Holm}}$ & W & $p_{\mathrm{Holm}}$ & W\\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}""" % (N_RUNS, "\n".join(srows))

# Table: balance of the plain swarms
BAL_M = ["KM++(10)", "PSO", "GWO", "GWO-KM"]
brows = []
for c, cn in CORP:
    brows.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{cn}}}}}\\\\")
    for r, rn in REPS:
        cr = (c, r)
        cells = [f"{100*st(cr, m, 'largest'):.0f} / {st(cr, m, 'nonempty'):.1f}" for m in BAL_M]
        brows.append(f"{rn} & " + " & ".join(cells) + " \\\\")
TAB_BAL = r"""\begin{table}[t]
\centering
\caption{Cluster balance: share of articles in the largest cluster (\%%) / number of non-empty clusters out of 8 (means over %d runs). In a balanced partition of these samples each cluster holds 12.5\%%.}
\label{tab:bal}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}l cccc@{}}
\toprule
Rep. & KM++(10) & PSO & GWO & GWO-KM\\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}""" % (N_RUNS, "\n".join(brows))

# Figure: NMI by representation
BAR_M = [("KM++(10)", "fill=black"), ("GWO-KM", "fill=gray!60"), ("PSO", "fill=white"), ("GWO", "pattern=north east lines")]


def bars(c):
    out = []
    for m, style in BAR_M:
        pts = " ".join(f"({rn},{st((c, r), m, 'nmi'):.3f})" for r, rn in REPS)
        out.append(f"\\addplot[draw=black, {style}] coordinates {{{pts}}};")
    return "\n".join(out)


AX = (r"width=\linewidth, height=3.9cm, ybar, bar width=4pt, ymin=0, ymax=0.75, ylabel={NMI}, symbolic x coords={TF-IDF,LaBSE,mE5,BnSB}, xtick=data, "
      r"enlarge x limits=0.15, tick label style={font=\footnotesize}, label style={font=\footnotesize}, title style={font=\footnotesize, yshift=-1ex}, ymajorgrids, grid style={gray!20}")
FIG_NMI = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[%s, title={(a) Prothom Alo}, legend columns=4, legend style={font=\scriptsize, at={(0.5,1.3)}, anchor=south, /tikz/every even column/.append style={column sep=4pt}}]
%s
\legend{K-Means++(10), GWO-KM, PSO, GWO}
\end{axis}
\end{tikzpicture}\\[1mm]
\begin{tikzpicture}
\begin{axis}[%s, title={(b) Potrika}]
%s
\end{axis}
\end{tikzpicture}
\caption{Mean NMI by representation (%d runs). The representation changes NMI far more than the choice among K-Means and the hybrid; the plain swarms trail on every representation.}
\label{fig:nmi}
\end{figure}""" % (AX, bars("prothomalo"), AX, bars("potrika"), N_RUNS)

# Figure: convergence on one embedding configuration
STYLE = {"PSO": "dashed, mark=o", "GWO": "dashed, mark=square", "PSO++": "dotted, mark=o", "GWO++": "dotted, mark=square",
         "PSO-KM": "solid, mark=*", "GWO-KM": "solid, mark=square*"}
CONV = ("prothomalo", "me5")


def conv():
    out, key = [], f"{CONV[0]}|{CONV[1]}"
    for m, sty in STYLE.items():
        c = S["curves"][f"{key}|8|{m}"]
        out.append(f"\\addplot[black, thick, {sty}, mark size=1.2pt, mark repeat=4] coordinates {{"
                   + " ".join(f"({50*(i+1)},{v:.2f})" for i, v in enumerate(c)) + f"}};\n\\addlegendentry{{{m}}}")
    for m, sty in (("KM++(10)", "gray, thick, dashdotted"), ("KM++(B)", "gray, very thick")):
        v = st(CONV, m, "sse")
        out.append(f"\\addplot[{sty}] coordinates {{(50,{v:.2f}) (1000,{v:.2f})}};\n\\addlegendentry{{{NAME[m]}}}")
    return "\n".join(out)


FIG_CONV = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[width=0.93\linewidth, height=5.2cm, xlabel={Iteration}, ylabel={Best SSE (mean)}, xmin=0, xmax=1000,
  legend columns=3, legend style={font=\scriptsize, at={(0.5,-0.3)}, anchor=north, cells={anchor=west}, /tikz/every even column/.append style={column sep=3pt}},
  tick label style={font=\footnotesize}, label style={font=\footnotesize}, grid=major, grid style={gray!20}]
%s
\end{axis}
\end{tikzpicture}
\caption{Mean best-so-far SSE on Prothom Alo with mE5 embeddings (%d runs). The horizontal lines are the two K-Means++ baselines.}
\label{fig:conv}
\end{figure}""" % (conv(), N_RUNS)

out = tpl
for k, v in text.items():
    out = out.replace(f"__{k}__", v)
for k, v in {"TAB_NMI": TAB_NMI, "TAB_STATS": TAB_STATS, "TAB_BAL": TAB_BAL, "FIG_NMI": FIG_NMI, "FIG_CONV": FIG_CONV,
             "PA_CHARS": f"{S['prothomalo_meta']['chars_median']:,}", "PO_CHARS": f"{S['potrika_meta']['chars_median']:,}"}.items():
    out = out.replace(f"__{k}__", v)
assert "__" not in out.replace("\\_\\_", ""), [l for l in out.split("\n") if "__" in l][:3]
open(sys.argv[4], "w").write(out)
print("ok", len(out))
