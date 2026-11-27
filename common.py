"""Shared helpers: logging, papers.tsv reader, embedding lookup."""
import time

import numpy as np
import pandas as pd

import config as C

_T0 = time.time()


def log(msg):
    print(f"[{time.time() - _T0:8.1f}s] {msg}", flush=True)


def read_papers(cols=None):
    """Yield chunks of papers.tsv with integer paper ids and years."""
    usecols = cols or [C.COL_PAPER, C.COL_YEAR_T, C.COL_AUTHORS_T, C.COL_FIELDS_T]
    for ch in pd.read_csv(C.PAPERS_TSV, sep="\t", usecols=usecols, chunksize=C.CHUNKSIZE,
                          dtype={C.COL_AUTHORS_T: str, C.COL_FIELDS_T: str}):
        ch = ch.rename(columns={C.COL_PAPER: "paper", C.COL_YEAR_T: "year",
                                C.COL_AUTHORS_T: "authors", C.COL_FIELDS_T: "fields"})
        yield ch.dropna(subset=[c for c in ("authors",) if c in ch])


def explode_authors(ch):
    """One row per (paper, author); author ids as int64."""
    a = ch.assign(author=ch.authors.str.split(C.LIST_SEP)).explode("author")
    a = a[a.author.notna() & (a.author != "")]
    a["author"] = a.author.astype(np.int64)
    return a.drop(columns="authors")


def field_fractions(fields):
    """Fractional field counts per row (1/n_fields to each tagged discipline)."""
    out = {}
    nf = fields.str.count(C.LIST_SEP) + 1
    for d in C.DISCIPLINES:
        has = fields.str.contains(rf"(?:^|{C.LIST_SEP}){d}(?:{C.LIST_SEP}|$)", regex=True)
        out[d] = has.astype("float32") / nf
    return pd.DataFrame(out, index=fields.index)


class Embeddings:
    """Row lookup into the collected SPECTER2 array (memory-mapped)."""

    def __init__(self):
        self.X = np.load(C.EMB_NPY, mmap_mode="r")
        ids = np.load(C.EMB_IDS).astype(np.int64)
        if len(ids) != len(self.X):
            raise ValueError(f"{C.EMB_IDS} and {C.EMB_NPY} differ in length")
        self.order = np.argsort(ids, kind="stable")
        self.sorted_ids = ids[self.order]
        log(f"  embeddings: {self.X.shape[0]:,} x {self.X.shape[1]} ({self.X.dtype})")

    def rows(self, paper_ids):
        """Row index for each paper id, -1 if missing."""
        p = np.asarray(paper_ids, dtype=np.int64)
        pos = np.searchsorted(self.sorted_ids, p)
        pos = np.clip(pos, 0, len(self.sorted_ids) - 1)
        hit = self.sorted_ids[pos] == p
        return np.where(hit, self.order[pos], -1)

    def preload(self, rows, block=500_000):
        """Read the given rows into memory with one sequential pass over the file.
        Random row reads from a memmap on scratch are very slow (one seek per paper);
        reading contiguous blocks and keeping only the needed rows is much faster."""
        need = np.unique(np.asarray(rows)[np.asarray(rows) >= 0])
        cache = np.empty((len(need), self.X.shape[1]), dtype=self.X.dtype)
        n_blocks = (len(self.X) + block - 1) // block
        for b in range(n_blocks):
            lo, hi = b * block, min((b + 1) * block, len(self.X))
            i0, i1 = np.searchsorted(need, [lo, hi])
            if i1 > i0:
                cache[i0:i1] = np.asarray(self.X[lo:hi])[need[i0:i1] - lo]
            if (b + 1) % 10 == 0 or b + 1 == n_blocks:
                log(f"  preload: {hi:,}/{len(self.X):,} rows scanned, {i1:,}/{len(need):,} kept")
        self.cache_rows, self.cache = need, cache

    def get(self, rows):
        """Normalised float32 vectors for the given rows (read in sorted order), and a mask
        of usable rows. Rows with NaN/inf or all zeros (broken embeddings) are set to 0 and
        flagged False, so callers can drop them instead of averaging NaNs into centroids."""
        rows = np.asarray(rows)
        V = np.empty((len(rows), self.X.shape[1]), dtype=np.float32)
        if getattr(self, "cache", None) is not None:
            V[:] = self.cache[np.searchsorted(self.cache_rows, rows)]
        else:
            o = np.argsort(rows)
            V[o] = self.X[rows[o]]
        ok = np.isfinite(V).all(axis=1)
        V[~ok] = 0
        n = np.linalg.norm(V, axis=1)
        ok &= n > 0
        V[ok] /= n[ok, None]
        return V, ok


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
