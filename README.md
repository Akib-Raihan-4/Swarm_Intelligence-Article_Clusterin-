# Swarm Optimizers for Bangla News Clustering

Code and paper for *Swarm Optimizers for Bangla News Clustering: Does the Text Representation Change the Verdict?* (A. Raihan, R. M. Bapi, I. Ahmed) ([PDF](paper/bangla_swarm_clustering.pdf)).

We cluster Bangla news with K-Means++, Particle Swarm Optimization (PSO) and the Grey Wolf Optimizer (GWO), on TF-IDF and on three sentence encoders, under paired runs and an equal budget of 30,000 fitness evaluations.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Akib-Raihan-4/Swarm_Intelligence-Article_Clusterin-/blob/main/PSO_GWO_Clustering.ipynb)

## Setup

**Corpora.** Two balanced samples of 4,000 articles each (8 categories × 500), with duplicates and articles under 300 characters removed:

- **Prothom Alo**: [zabir-nabil/bangla_newspaper_dataset](https://huggingface.co/datasets/zabir-nabil/bangla_newspaper_dataset) (Hugging Face, MIT), validation split.
- **Potrika**: [Ahmad et al.](https://data.mendeley.com/datasets/v362rp78dc/4) (Mendeley Data, CC BY 4.0), raw part.

**Representations.** All rows are L2-normalised.

- TF-IDF: 5,000 Bengali-script terms.
- [LaBSE](https://huggingface.co/sentence-transformers/LaBSE).
- [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base).
- [L3Cube Bangla SBERT](https://huggingface.co/l3cube-pune/bengali-sentence-similarity-sbert).

**Methods.**

| Method | Description |
|---|---|
| K-Means++(10) | 10 K-Means++ starts, best kept |
| K-Means++(B) | K-Means++ restarted until the swarm budget is spent |
| PSO, GWO | agents start from K random articles |
| PSO++, GWO++ | agents start from K-Means++ seeds |
| PSO-KM, GWO-KM | K-Means++ seeds, one converged K-Means agent, 2 Lloyd steps on the best solution every 50 iterations |

## Results (K = 8, 20 paired runs, mean NMI with the category labels)

| Method | Prothom Alo TF-IDF | Prothom Alo mE5 | Potrika TF-IDF | Potrika mE5 |
|---|---|---|---|---|
| K-Means++(10) | 0.457 | **0.643** | 0.459 | **0.630** |
| K-Means++(B) | **0.502** | 0.610 | 0.458 | 0.627 |
| PSO | 0.002 | 0.258 | 0.000 | 0.223 |
| GWO | 0.047 | 0.002 | 0.026 | 0.016 |
| PSO-KM / GWO-KM | 0.447 | 0.617 | **0.467** | 0.611 |

- **Objective.** K-Means++ reaches the lowest SSE in all eight corpus–representation settings (Friedman p < 1e-24).
- **TF-IDF.** Plain PSO and GWO collapse most articles into one or two clusters.
- **Embeddings.** GWO puts more than 93% of the articles into a single cluster. PSO stays balanced but recovers only part of the topic structure.
- **Hybrids.** They never improve on the K-Means solution they start from.
- **Representation.** Changing it matters far more than changing the optimizer: multilingual E5 raises NMI by about 0.18 over TF-IDF.

All numbers are in [`results/summary_bangla.json`](results/summary_bangla.json). `paper/make_tables.py` builds every table and figure of the paper from that file.

## Run

```bash
pip install -r requirements.txt
mkdir -p raw
wget -O raw/prothomalo_valid.parquet https://huggingface.co/datasets/zabir-nabil/bangla_newspaper_dataset/resolve/main/data/valid-00000-of-00001.parquet
wget -O raw/potrika.zip https://data.mendeley.com/public-api/zip/v362rp78dc/download/4
python prepare_bangla.py --prothomalo raw/prothomalo_valid.parquet --potrika raw/potrika.zip --out data/bn
python bangla_clustering.py --data data/bn --runs 20 --out results_bn
```

The whole run takes about one hour on a T4 GPU, most of it for the TF-IDF settings.

**Files.**

- `prepare_bangla.py` builds the samples and the four representations.
- `bangla_clustering.py` runs the eight methods and the statistics (Friedman and Holm-corrected Wilcoxon tests).
- `doc_clustering.py` holds the shared GPU implementation of the methods, which also runs on the English corpora in `data/`.
