# K-Means-Seeded PSO and GWO for Document Clustering

Code, data and paper for *K-Means-Seeded PSO and GWO for Document Clustering: A Comparative Study* (A. Raihan, R. M. Bapi, I. Ahmed).

Eight methods are compared on two corpora under paired runs and an equal budget of 30,000 fitness evaluations:

| Method | Description |
|---|---|
| K-Means++(10) | 10 K-Means++ starts, best kept |
| K-Means++(B) | K-Means++ restarted until the swarm budget is spent |
| PSO, GWO | agents start from K random documents |
| PSO++, GWO++ | agents start from K-Means++ seeds |
| PSO-KM, GWO-KM | K-Means++ seeds, one converged K-Means agent, 2 Lloyd steps on the best solution every 50 iterations |

Corpora: **Wikipedia-500** (500 popular articles, 4,423 terms, K = 10) and **20NG-5** (4,712 posts from five 20 Newsgroups topics, 5,000 terms, K = 5), both as L2-normalised TF-IDF.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Akib-Raihan-4/Swarm_Intelligence-Article_Clusterin-/blob/main/PSO_GWO_Clustering.ipynb)

## Run

```bash
pip install -r requirements.txt
python doc_clustering.py --runs 20 --sweep-runs 10 --out results
```

The full protocol (main comparison, K sweep over 5/10/15/20 and the relative-frequency ablation) takes 1.5–2 hours on a T4 GPU; use `--runs 5 --sweep-runs 3` for a quick check. It writes `results/runs.json` (every run) and `results/summary.json` (statistics, Friedman and Holm-corrected Wilcoxon tests, convergence curves and clusters).

`paper/make_tables.py` builds every table and figure of the paper from `results/summary_paper.json`.

## Results (20 paired runs, mean SSE)

| Method | Wikipedia-500 SSE | 20NG-5 SSE | 20NG-5 NMI |
|---|---|---|---|
| K-Means++(10) | 406.3 | 4557.0 | 0.467 |
| K-Means++(B) | **402.3** | **4557.0** | 0.471 |
| PSO | 491.6 | 4711.0 | 0.003 |
| GWO | 477.5 | 4685.0 | 0.048 |
| PSO-KM / GWO-KM | 411.5 | 4575.0 | **0.474** |

K-Means++ with restarts wins every setting. Plain PSO and GWO collapse most documents into one or two clusters. The hybrids recover the topics only because they inherit a K-Means solution, which the swarm never improves.

## Data

`data/wikipedia_td.txt` holds the term-document matrix, `data/dictionary.csv` the 4,423 terms and `data/titles.csv` the 500 article titles. 20 Newsgroups is downloaded by scikit-learn on first use.
