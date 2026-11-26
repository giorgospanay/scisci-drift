"""
Step 1 — Careers for every author in papers.tsv (all disciplines, computed once).

Pass 1: first year and number of papers per author.
Pass 2: home discipline = field with the largest fractional share among the
        author's papers in their first HOME_YEARS career years.
Only authors with a first year in [COHORT_MIN, COHORT_MAX] and at least
MIN_PAPERS_TOTAL papers are kept in the output.

Output: CAREERS  (author, first_year, n_papers, home, home_share)
"""
import sys

import numpy as np
import pandas as pd

import config as C
from common import log, read_papers, explode_authors, field_fractions


def merge(acc, part, how):
    if acc is None:
        return part
    both = pd.concat([acc, part])
    return both.groupby(level=0).agg(how)


def main():
    if C.CAREERS.exists():
        log(f"{C.CAREERS} exists — delete it to recompute")
        return
    C.OUT_ROOT.mkdir(parents=True, exist_ok=True)

    log("pass 1: first year and paper counts")
    acc = None
    for i, ch in enumerate(read_papers([C.COL_PAPER, C.COL_YEAR_T, C.COL_AUTHORS_T])):
        a = explode_authors(ch)
        part = a.groupby("author").agg(first_year=("year", "min"), n_papers=("paper", "size"))
        acc = merge(acc, part, {"first_year": "min", "n_papers": "sum"})
        log(f"  chunk {i + 1}: {len(acc):,} authors so far")
    acc["first_year"] = acc.first_year.astype(np.int16)
    acc["n_papers"] = acc.n_papers.astype(np.int32)
    keep = acc[(acc.first_year >= C.COHORT_MIN) & (acc.first_year <= C.COHORT_MAX)
               & (acc.n_papers >= C.MIN_PAPERS_TOTAL)]
    log(f"  {len(acc):,} authors in total; {len(keep):,} in cohorts "
        f"{C.COHORT_MIN}-{C.COHORT_MAX} with >= {C.MIN_PAPERS_TOTAL} papers")
    first = keep.first_year
    del acc

    log("pass 2: home discipline from early-career papers")
    hacc = None
    for i, ch in enumerate(read_papers()):
        ch = ch.dropna(subset=["fields"])
        a = explode_authors(ch)
        fy = first.reindex(a.author.values).values
        a = a[(~np.isnan(fy)) & (a.year.values < np.nan_to_num(fy, nan=0) + C.HOME_YEARS)]
        if a.empty:
            continue
        ff = field_fractions(a.fields)
        ff["author"] = a.author.values
        part = ff.groupby("author").sum()
        hacc = merge(hacc, part, "sum")
        log(f"  chunk {i + 1}: {len(hacc):,} authors with early papers")

    tot = hacc.sum(axis=1)
    out = keep.join(pd.DataFrame({
        "home": hacc.idxmax(axis=1),
        "home_share": (hacc.max(axis=1) / tot).astype("float32"),
    }), how="inner").reset_index().rename(columns={"index": "author"})
    out.to_parquet(C.CAREERS, index=False)
    log(f"saved {C.CAREERS} ({len(out):,} authors)")
    log("authors per home discipline:\n" + out.home.value_counts().to_string())


if __name__ == "__main__":
    sys.exit(main())
