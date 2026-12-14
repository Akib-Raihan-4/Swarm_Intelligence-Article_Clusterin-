"""Builds the two Bangla news samples and their four representations for bangla_clustering.py.

Prothom Alo: zabir-nabil/bangla_newspaper_dataset on Hugging Face (MIT), validation split.
Potrika:     Ahmad et al., Mendeley Data, doi:10.17632/v362rp78dc.4 (CC BY 4.0), raw (not augmented) part.
From each corpus, 500 articles are drawn at random from each of eight categories after dropping
duplicates and articles shorter than 300 characters.

Representations, all with L2-normalised rows:
  tfidf  word TF-IDF on the full article (Bengali-script tokens, min_df=5, max_df=0.5, 5,000 terms)
  labse  sentence-transformers/LaBSE
  me5    intfloat/multilingual-e5-base ("passage: " prefix)
  bnsb   l3cube-pune/bengali-sentence-similarity-sbert (monolingual Bangla SBERT)
The encoders read the headline and the start of the article, truncated to 256 tokens.

Usage: python prepare_bangla.py --prothomalo valid.parquet --potrika potrika.zip --out data/bn
"""
import argparse, json, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

PER_CLASS, MIN_CHARS, SEED = 500, 300, 0
PA_CATS = ["bangladesh", "sports", "international", "entertainment", "economy", "technology", "life-style", "education"]
ENCODERS = {"labse": ("sentence-transformers/LaBSE", ""),
            "me5": ("intfloat/multilingual-e5-base", "passage: "),
            "bnsb": ("l3cube-pune/bengali-sentence-similarity-sbert", "")}
TOKEN = r"[ঀ-৥ৰ-৿‌‍]{2,}"  # Bengali script without Bengali digits


def sample(df, cat_col):
    df = df.dropna(subset=["text"])
    df = df[df.body.str.len() >= MIN_CHARS].drop_duplicates("body")
    parts = [g.sample(PER_CLASS, random_state=SEED) for _, g in df.groupby(cat_col) if len(g) >= PER_CLASS]
    out = pd.concat(parts).reset_index(drop=True)
    assert out[cat_col].nunique() == 8, out[cat_col].value_counts()
    return out


def prothomalo(path):
    d = pd.read_parquet(path, columns=["category", "title", "content"])
    d = d[d.category.isin(PA_CATS)].rename(columns={"content": "body"})
    d["text"] = d.title.fillna("") + "। " + d.body
    return sample(d, "category").rename(columns={"category": "label"})


def potrika(path):
    z, frames = zipfile.ZipFile(path), []
    for n in z.namelist():
        if "/RawDataset/" in n and n.endswith(".csv"):
            d = pd.read_csv(z.open(n), usecols=["News", "Heading"])
            d["label"] = n.split("/")[-2]
            frames.append(d)
    d = pd.concat(frames).rename(columns={"News": "body"})
    d["body"] = d.body.astype(str)
    d["text"] = d.Heading.fillna("").astype(str) + "। " + d.body
    return sample(d, "label")


def represent(d, out, name):
    from sentence_transformers import SentenceTransformer
    y = pd.Categorical(d.label)
    np.save(out / f"{name}_labels.npy", y.codes.astype(np.int64))
    vec = TfidfVectorizer(token_pattern=TOKEN, min_df=5, max_df=0.5, max_features=5000)
    X = vec.fit_transform(d.text).toarray().astype(np.float32)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    np.save(out / f"{name}_tfidf.npy", X)
    meta = {"n": len(d), "classes": list(y.categories), "tfidf_terms": X.shape[1],
            "chars_median": int(d.body.str.len().median()), "empty_tfidf": int((X.sum(1) == 0).sum())}
    texts = d.text.str.slice(0, 2000).tolist()
    for key, (model, prefix) in ENCODERS.items():
        m = SentenceTransformer(model, device="cuda")
        m.max_seq_length = 256
        E = m.encode([prefix + t for t in texts], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        np.save(out / f"{name}_{key}.npy", E.astype(np.float32))
        meta[f"{key}_dim"] = E.shape[1]
    json.dump(meta, open(out / f"{name}_meta.json", "w"), ensure_ascii=False)
    print(name, json.dumps(meta, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prothomalo", required=True)
    ap.add_argument("--potrika", required=True)
    ap.add_argument("--out", default="data/bn")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    represent(prothomalo(a.prothomalo), out, "prothomalo")
    represent(potrika(a.potrika), out, "potrika")


if __name__ == "__main__":
    main()
