# PSO vs. Grey Wolf Optimizer for Wikipedia Article Clustering

Code for *Particle Swarm Optimization vs. Grey Wolf Optimizer for Document Clustering: A Statistically Validated Comparison on Wikipedia Articles* (A. Raihan, R. M. Bapi, I. Ahmed).

500 popular Wikipedia articles (4,423-term relative-frequency vectors) are clustered into K = 10 groups by minimising the within-cluster sum of squared errors. PSO and GWO use a centroid encoding and are compared with each other and with K-Means++ over 20 seeded runs, using a Wilcoxon signed-rank test.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Akib-Raihan-4/Swarm_Intelligence-Article_Clusterin-/blob/main/PSO_GWO_Clustering_2026.ipynb)

## Run

```bash
pip install -r requirements.txt
python swarm_clustering.py --runs 20 --iters 100 500 1000 --out results
```

The full protocol takes about 45 minutes on one CPU core. Use `--runs 3 --iters 100` for a quick check. The outputs are `results/results.json` (statistics, convergence curves and the clusters of the best run of each method) and `results/convergence_*.png|pdf`.

## Results (20 runs, mean ± std of SSE)

| Iterations | PSO | GWO | Wilcoxon p |
|---|---|---|---|
| 100 | 4.292 ± 0.034 | 4.264 ± 0.050 | 0.04 |
| 500 | 4.220 ± 0.033 | 4.108 ± 0.064 | 1.9e-6 |
| 1000 | 4.185 ± 0.038 | 4.074 ± 0.047 | 3.8e-6 |
| K-Means++ | 3.449 ± 0.019 | | |

GWO beats PSO, but neither comes close to K-Means++, which is also about 180× faster.

## 2026 revision: what changed

The original 2023 notebooks are in [`legacy_2023/`](legacy_2023/). They contained errors that invalidated their results:

- `wikipedia_td.txt` is a **term × document** (4423 × 500) matrix. It was not transposed, so the code clustered words, not articles. This is also why every cluster listed the same ten titles.
- The GWO update used `A` where `C` belongs and never re-selected alpha/beta/delta, so the pack collapsed towards zero. That produced the misleadingly low GWO fitness of about 102.
- The fitness was a sum of distances, not of squared distances.

`swarm_clustering.py` fixes all three. It is also fully vectorised, so a whole swarm is scored with one matrix product per iteration.

## Data

`data/wikipedia_td.txt` holds the term-document matrix, `data/dictionary.csv` the 4,423 words and `data/titles.csv` the 500 article titles.
