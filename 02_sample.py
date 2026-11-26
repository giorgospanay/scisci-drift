"""
Step 2 — Sample authors of one discipline (DISC) per cohort and collect their papers.

For each cohort (first year) among authors whose home discipline is DISC, draw
N_PER_COHORT * OVERSAMPLE authors in a fixed random order (`rank`). Step 4 keeps
the first N_PER_COHORT that pass the true-first-year check.

Outputs (OUT_DIR = OUT_ROOT/DISC):
  sample.parquet         author, first_year, n_papers, home_share, rank
  author_papers.parquet  author, paper, year, fields   (all their papers in papers.tsv)
"""
import sys

import numpy as np
import pandas as pd

import config as C
from common import log, read_papers, explode_authors


def main():
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    car = pd.read_parquet(C.CAREERS)
    car = car[car.home == C.DISC]
    log(f"{len(car):,} {C.DISC}-home authors in cohorts {C.COHORT_MIN}-{C.COHORT_MAX}")
    rng = np.random.default_rng(C.SEED)
    want = int(np.ceil(C.N_PER_COHORT * C.OVERSAMPLE))
    parts = []
    for fy, g in car.groupby("first_year"):
        g = g.iloc[rng.permutation(len(g))[:want]].copy()
        g["rank"] = np.arange(len(g), dtype=np.int32)
        parts.append(g)
        if len(g) < want:
            log(f"  cohort {fy}: only {len(g):,} authors available (wanted {want:,})")
    samp = pd.concat(parts, ignore_index=True).drop(columns="home")
    samp.to_parquet(C.OUT_DIR / "sample.parquet", index=False)
    log(f"saved sample.parquet ({len(samp):,} authors, {samp.first_year.nunique()} cohorts)")

    log("collecting their papers from papers.tsv")
    keep = set(samp.author.tolist())
    rows = []
    for i, ch in enumerate(read_papers()):
        a = explode_authors(ch)
        a = a[a.author.isin(keep)]
        rows.append(a[["author", "paper", "year", "fields"]])
        if (i + 1) % 5 == 0:
            log(f"  chunk {i + 1}: {sum(map(len, rows)):,} author-paper rows")
    ap = pd.concat(rows, ignore_index=True)
    ap["year"] = ap.year.astype(np.int16)
    ap.to_parquet(C.OUT_DIR / "author_papers.parquet", index=False)
    log(f"saved author_papers.parquet ({len(ap):,} rows, {ap.paper.nunique():,} papers)")


if __name__ == "__main__":
    sys.exit(main())
