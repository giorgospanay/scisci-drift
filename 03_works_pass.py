"""
Step 3 — One pass over the raw OpenAlex works TSV for the sampled authors (optional
but recommended; slow, roughly as long as one pass of scisci-temporal step 0).

  * true first year: earliest work of each sampled author anywhere in OpenAlex
    (any type, field or year). papers.tsv only starts in 1990 and only holds the
    seven disciplines, so its first year can be too late.
  * citations by year: for every paper of the sampled authors, the number of
    citations received in each year YEAR_MIN..YEAR_MAX (citing year = year of the
    citing work). Lets step 4 count only citations received up to t.

Outputs (OUT_DIR):
  true_first.parquet   author, true_first_year
  cites_by_year.npz    papers (sorted int64), counts [n_papers, n_years] int32, years
"""
import sys

import numpy as np
import pandas as pd

import config as C
from common import log

LOG_EVERY = 10_000_000


def inner(cell):
    cell = cell.strip()
    return cell[1:-1] if len(cell) > 2 else ""


def main():
    samp = pd.read_parquet(C.OUT_DIR / "sample.parquet", columns=["author"])
    ap = pd.read_parquet(C.OUT_DIR / "author_papers.parquet", columns=["paper"])
    authors = {str(a): 10_000 for a in samp.author.tolist()}        # str id -> min year
    papers = np.unique(ap.paper.values)
    row_of = {str(p): i for i, p in enumerate(papers.tolist())}
    ny = C.YEAR_MAX - C.YEAR_MIN + 1
    cnt = np.zeros((len(papers), ny), dtype=np.int32)
    log(f"{len(authors):,} sampled authors, {len(papers):,} of their papers")

    need = max(C.COL_ID, C.COL_YEAR, C.COL_AUTHORS, C.COL_REFS)
    n = n_cit = 0
    with open(C.WORKS_FILE) as fin:
        next(fin)
        for line in fin:
            n += 1
            if n % LOG_EVERY == 0:
                log(f"  {n / 1e6:.0f}M lines, {n_cit:,} citations to sampled papers")
            p = line.rstrip("\n").split("\t")
            if len(p) <= need:
                continue
            try:
                year = int(p[C.COL_YEAR])
            except ValueError:
                continue
            for a in inner(p[C.COL_AUTHORS]).split(","):
                a = a.strip()
                if a in authors and year < authors[a]:
                    authors[a] = year
            if year > C.YEAR_MAX:
                continue
            yi = max(year - C.YEAR_MIN, 0)
            for r in inner(p[C.COL_REFS]).split(","):
                i = row_of.get(r.strip())
                if i is not None:
                    cnt[i, yi] += 1
                    n_cit += 1
    log(f"read {n:,} lines; {n_cit:,} citations to sampled papers")

    tf = pd.DataFrame({"author": np.array(list(authors.keys()), dtype=np.int64),
                       "true_first_year": np.array(list(authors.values()), dtype=np.int32)})
    tf.loc[tf.true_first_year == 10_000, "true_first_year"] = -1     # not found in works TSV
    tf.to_parquet(C.OUT_DIR / "true_first.parquet", index=False)
    np.savez(C.OUT_DIR / "cites_by_year.npz", papers=papers, counts=cnt,
             years=np.arange(C.YEAR_MIN, C.YEAR_MAX + 1))
    log(f"saved true_first.parquet and cites_by_year.npz")


if __name__ == "__main__":
    sys.exit(main())
