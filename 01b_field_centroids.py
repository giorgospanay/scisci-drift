"""
Step 1b — Yearly centroid of every discipline (computed once, all disciplines).

For each discipline d and year y: sum and count of the normalised SPECTER2 vectors
of all papers tagged d in year y. Used for two things in step 4:
  * field drift baseline: how far the discipline itself moved between the windows
  * destination label: which discipline's centroid the author's "after" centroid is closest to

Output: FIELD_CENTROIDS  (sums [n_disc, n_years, dim], counts [n_disc, n_years], years, disciplines)
"""
import sys

import numpy as np
from scipy import sparse

import config as C
from common import log, read_papers, Embeddings


def main():
    if C.FIELD_CENTROIDS.exists():
        log(f"{C.FIELD_CENTROIDS} exists — delete it to recompute")
        return
    C.OUT_ROOT.mkdir(parents=True, exist_ok=True)
    E = Embeddings()
    years = np.arange(C.YEAR_MIN, C.YEAR_MAX + 1)
    nd, ny, dim = len(C.DISCIPLINES), len(years), E.X.shape[1]
    S = np.zeros((nd, ny, dim))
    N = np.zeros((nd, ny), dtype=np.int64)
    bad = 0
    for i, ch in enumerate(read_papers([C.COL_PAPER, C.COL_YEAR_T, C.COL_FIELDS_T])):
        ch = ch.dropna(subset=["fields"])
        ch = ch[(ch.year >= C.YEAR_MIN) & (ch.year <= C.YEAR_MAX)]
        r = E.rows(ch.paper.values)
        ok = r >= 0
        ch, r = ch[ok], r[ok]
        V, okv = E.get(r)
        bad += int((~okv).sum())
        ch, V = ch[okv], V[okv]
        yi = (ch.year.values - C.YEAR_MIN).astype(np.int64)
        for d, name in enumerate(C.DISCIPLINES):
            m = ch.fields.str.contains(rf"(?:^|{C.LIST_SEP}){name}(?:{C.LIST_SEP}|$)", regex=True).values
            if not m.any():
                continue
            M = sparse.csr_matrix((np.ones(m.sum()), (yi[m], np.arange(m.sum()))), shape=(ny, m.sum()))
            S[d] += M @ V[m]
            N[d] += np.bincount(yi[m], minlength=ny)
        log(f"  chunk {i + 1}: {N.sum():,} paper-field rows")
    log(f"skipped {bad:,} papers with broken (NaN/inf/zero) embeddings")
    np.savez(C.FIELD_CENTROIDS, sums=S, counts=N, years=years, disciplines=np.array(C.DISCIPLINES))
    log(f"saved {C.FIELD_CENTROIDS}")
    log("papers per discipline: " + ", ".join(f"{d}={n:,}" for d, n in zip(C.DISCIPLINES, N.sum(1))))


if __name__ == "__main__":
    sys.exit(main())
