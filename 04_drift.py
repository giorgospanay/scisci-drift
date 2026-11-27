"""
Step 4 — Drift measures for every sampled author and career age a.

Roster: per cohort, the first N_PER_COHORT sampled authors (random order) that pass
the true-first-year check (no work anywhere in OpenAlex before their first year here).

For t = first_year + a:   before = [t-W+1, t]   after = [t+1, t+W]   (W = WINDOW)
Both windows need >= MIN_PAPERS_WINDOW papers with embeddings. All distances are
cosine distances between L2-normalised SPECTER2 vectors.

  d_centroid        between the mean vector of each window (main measure)
  d_centroid_k      same, with MAXK papers drawn per window (MAXK_DRAWS draws averaged);
                    centroid distance also shrinks with more papers (less noise), and
                    productivity correlates with citations, so use this for impact comparisons
  d_max             largest distance between a before paper and an after paper
  d_max_k           same, with MAXK papers drawn per window (MAXK_DRAWS draws averaged);
                    removes the mechanical growth of d_max with productivity
  d_mean_pair       mean distance over all before x after pairs
  spread_before/after  mean distance of a window's papers to its own centroid

Baselines
  d_centroid_prev     same measure one step earlier: [t-2W+1, t-W] vs [t-W+1, t]
  d_centroid_shuffled before centroid vs the after centroid of a random other author
                      (same cohort and a): the level for unrelated research
  d_field             how far the discipline's own yearly centroid moved between the windows

Field movement
  home_share_before/after  fractional share of the author's papers tagged DISC
  top_field_after          discipline with the largest share in the after window
  nearest_before/after     discipline whose centroid (same years) is closest to the window centroid

Interdisciplinarity (position among the discipline centroids of the same years)
  home_aff_<w>        similarity to home centroid minus similarity to the most similar other
                      field, for w = prev [t-2W+1, t-W], before, after, next [t+W+1, t+2W];
                      > 0 closer to home, < 0 closer to another field
  gap_before/after    similarity gap between the two nearest fields (small = between fields)
  second_before/after the second-nearest field
  nearest_next, n_next  nearest field and papers in the window after "after" (persistence)
  field_div_before/after Blau diversity of the papers' discipline tags in the window

Impact
  cites_to_t   citations up to t (IMPACT="by_t") or all citations ("total") to papers published <= t
  papers_to_t  papers published <= t
  impact_q     quantile (1 = lowest) of cites_to_t within cohort x a, N_QUANTILES bins

Outputs (OUT_DIR): roster.parquet, drift_parts/cohort_<year>.parquet, drift.parquet
A rerun skips cohorts whose part file exists (delete drift_parts/ to start over).
"""
import sys

import numpy as np
import pandas as pd

import config as C
from common import log, Embeddings, field_fractions, unit

W = C.WINDOW


def roster():
    samp = pd.read_parquet(C.OUT_DIR / "sample.parquet")
    tf_path = C.OUT_DIR / "true_first.parquet"
    if C.TRUE_FIRST_YEAR and tf_path.exists():
        tf = pd.read_parquet(tf_path)
        samp = samp.merge(tf, on="author", how="left")
        early = (samp.true_first_year >= 0) & (samp.true_first_year < samp.first_year)
        log(f"true-first-year check: dropping {early.sum():,} of {len(samp):,} sampled authors "
            f"({early.mean():.1%}) with an earlier work elsewhere in OpenAlex")
        samp = samp[~early]
    elif C.TRUE_FIRST_YEAR:
        log("WARNING: true_first.parquet not found (step 3 not run) — using first year in papers.tsv")
    r = samp.sort_values(["first_year", "rank"]).groupby("first_year").head(C.N_PER_COHORT)
    r.to_parquet(C.OUT_DIR / "roster.parquet", index=False)
    log("roster per cohort: " + ", ".join(f"{k}:{v:,}" for k, v in r.first_year.value_counts().sort_index().items()))
    return r


def paper_citations(ap):
    """Per author-paper row: cumulative citations by year (n x n_years), or totals."""
    if C.IMPACT == "by_t":
        p = C.OUT_DIR / "cites_by_year.npz"
        if p.exists():
            z = np.load(p)
            pos = np.searchsorted(z["papers"], ap.paper.values)
            pos = np.clip(pos, 0, len(z["papers"]) - 1)
            hit = z["papers"][pos] == ap.paper.values
            cum = np.cumsum(z["counts"], axis=1)[pos]
            cum[~hit] = 0
            return "by_t", cum
        log("WARNING: cites_by_year.npz not found (step 3 not run) — falling back to IMPACT=total")
    z = np.load(C.CITES_NPZ)
    pos = np.clip(np.searchsorted(z["ids"], ap.paper.values), 0, len(z["ids"]) - 1)
    tot = np.where(z["ids"][pos] == ap.paper.values, z["cited_by"][pos], 0)
    return "total", tot


def field_centroid(fc, d, y0, y1):
    """Normalised centroid of discipline index d over years [y0, y1]."""
    ys = slice(y0 - C.YEAR_MIN, y1 - C.YEAR_MIN + 1)
    n = fc["counts"][d, ys].sum()
    return unit(fc["sums"][d, ys].sum(axis=0) / max(n, 1)) if n else None


def window_fields(fc, y0, y1):
    """Field centroids for years [y0, y1]: matrix, names, index of DISC (None if absent)."""
    if y0 < C.YEAR_MIN or y1 > C.YEAR_MAX:
        return None
    cs = [(d, field_centroid(fc, i, y0, y1)) for i, d in enumerate(C.DISCIPLINES)]
    cs = [(d, v) for d, v in cs if v is not None]
    names = [d for d, _ in cs]
    if C.DISC not in names or len(names) < 2:
        return None
    return np.stack([v for _, v in cs]), names, names.index(C.DISC)


def position(c, wf):
    """Where a window centroid sits among the disciplines.
    nearest/second: the two most similar discipline centroids
    gap:       similarity(nearest) - similarity(second); small = between two fields
    home_aff:  similarity(home) - similarity(most similar other field);
               > 0 closer to home, < 0 closer to another field"""
    M, names, hi = wf
    s = M @ c
    o = np.argsort(-s)
    other = np.delete(s, hi).max()
    return names[o[0]], names[o[1]], float(s[o[0]] - s[o[1]]), float(s[hi] - other)


def blau(Fsum):
    p = Fsum / max(Fsum.sum(), 1e-9)
    return float(1 - (p ** 2).sum())


def main():
    ro = roster()
    parts = C.OUT_DIR / "drift_parts"          # one file per cohort, so a rerun resumes
    parts.mkdir(exist_ok=True)
    def done(p):                               # part exists and has the current columns
        if not p.exists():
            return False
        import pyarrow.parquet as pq
        return "home_aff_before" in pq.read_schema(p).names
    todo = [fy for fy in sorted(ro.first_year.unique()) if not done(parts / f"cohort_{fy}.parquet")]
    if len(todo) < ro.first_year.nunique():
        log(f"resuming: {ro.first_year.nunique() - len(todo)} cohorts already done, {len(todo)} to go")
    ap = pd.read_parquet(C.OUT_DIR / "author_papers.parquet")
    ap = ap[ap.author.isin(set(ro.author))].reset_index(drop=True)
    E = Embeddings()
    ap["row"] = E.rows(ap.paper.values)
    log(f"embedding coverage of the roster's papers: {(ap.row >= 0).mean():.1%}")
    E.preload(ap.row.values[ap.author.isin(set(ro.author[ro.first_year.isin(todo)])).values])
    mode, cites = paper_citations(ap)
    log(f"impact mode: {mode}")
    F = field_fractions(ap.fields.fillna("")).values                        # n x n_disc
    di = C.DISCIPLINES.index(C.DISC)
    fc = dict(np.load(C.FIELD_CENTROIDS))
    for fy, grp in ro.groupby("first_year"):
        if fy not in todo:
            continue
        rng = np.random.default_rng(C.SEED + int(fy))
        out = []
        sub = ap[ap.author.isin(set(grp.author))]
        emb = sub[sub.row >= 0]
        V, okv = E.get(emb.row.values)
        if not okv.all():
            log(f"  cohort {fy}: dropping {(~okv).sum():,} papers with broken embeddings")
        emb, V = emb[okv], V[okv]
        vpos = pd.Series(np.arange(len(emb)), index=emb.index)
        n_rows = 0
        for a in C.CAREER_AGES:
            t = fy + a
            if t + W > C.YEAR_MAX:
                continue
            fb = [field_centroid(fc, d, t - W + 1, t) for d in range(len(C.DISCIPLINES))]
            fa = [field_centroid(fc, d, t + 1, t + W) for d in range(len(C.DISCIPLINES))]
            ok_d = [d for d in range(len(C.DISCIPLINES)) if fb[d] is not None and fa[d] is not None]
            FB, FA = np.stack([fb[d] for d in ok_d]), np.stack([fa[d] for d in ok_d])
            d_field = 1 - float(fb[di] @ fa[di]) if di in ok_d else np.nan
            names = [C.DISCIPLINES[d] for d in ok_d]
            WB, WA = window_fields(fc, t - W + 1, t), window_fields(fc, t + 1, t + W)
            WP, WN = window_fields(fc, t - 2 * W + 1, t - W), window_fields(fc, t + W + 1, t + 2 * W)

            # impact up to t over all papers (with or without embeddings)
            upto = sub[sub.year <= t]
            c = cites[upto.index] if mode == "total" else cites[upto.index, t - C.YEAR_MIN]
            imp = pd.DataFrame({"author": upto.author.values, "c": c}).groupby("author").c.agg(["sum", "size"])

            win = emb[(emb.year >= t - 2 * W + 1) & (emb.year <= t + 2 * W)]
            recs, CB, CA = [], [], []
            for author, g in win.groupby("author"):
                y = g.year.values
                pb, pa = g.index[(y > t - W) & (y <= t)], g.index[(y > t) & (y <= t + W)]
                pp, pn = g.index[y <= t - W], g.index[y > t + W]
                if len(pb) < C.MIN_PAPERS_WINDOW or len(pa) < C.MIN_PAPERS_WINDOW:
                    continue
                Vb, Va = V[vpos[pb].values], V[vpos[pa].values]
                cb, ca = unit(Vb.mean(0)), unit(Va.mean(0))
                cross = 1 - Vb @ Va.T
                kb, ka = min(C.MAXK, len(pb)), min(C.MAXK, len(pa))
                mk = mc = 0.0
                for _ in range(C.MAXK_DRAWS):
                    ib = rng.choice(len(pb), kb, replace=False)
                    ia = rng.choice(len(pa), ka, replace=False)
                    mk += cross[np.ix_(ib, ia)].max()
                    mc += 1 - float(unit(Vb[ib].mean(0)) @ unit(Va[ia].mean(0)))
                mk, mc = mk / C.MAXK_DRAWS, mc / C.MAXK_DRAWS
                prev, aff_p = np.nan, np.nan
                if len(pp) >= C.MIN_PAPERS_WINDOW and t - 2 * W + 1 >= fy:
                    cp = unit(V[vpos[pp].values].mean(0))
                    prev = 1 - float(cp @ cb)
                    if WP is not None:
                        aff_p = position(cp, WP)[3]
                nb, sb, gb, aff_b = position(cb, WB) if WB else (None, None, np.nan, np.nan)
                na, sa, ga, aff_a = position(ca, WA) if WA else (None, None, np.nan, np.nan)
                nn, aff_n = None, np.nan
                if WN is not None and len(pn) >= C.MIN_PAPERS_WINDOW:
                    nn, _, _, aff_n = position(unit(V[vpos[pn].values].mean(0)), WN)
                Fb, Fa = F[pb].sum(0), F[pa].sum(0)
                extra = (aff_p, aff_b, aff_a, aff_n, gb, ga, sb, sa, nn, len(pn),
                         blau(Fb), blau(Fa))
                recs.append((author, fy, a, t, len(pb), len(pa),
                             1 - float(cb @ ca), float(mc), float(cross.max()), float(mk), float(cross.mean()),
                             float((1 - Vb @ cb).mean()), float((1 - Va @ ca).mean()), prev, d_field,
                             Fb[di] / max(Fb.sum(), 1e-9), Fa[di] / max(Fa.sum(), 1e-9),
                             C.DISCIPLINES[int(Fa.argmax())],
                             names[int((FB @ cb).argmax())], names[int((FA @ ca).argmax())]) + extra)
                CB.append(cb)
                CA.append(ca)
            if not recs:
                continue
            df = pd.DataFrame(recs, columns=[
                "author", "first_year", "a", "t", "n_before", "n_after",
                "d_centroid", "d_centroid_k", "d_max", "d_max_k", "d_mean_pair", "spread_before", "spread_after",
                "d_centroid_prev", "d_field", "home_share_before", "home_share_after",
                "top_field_after", "nearest_before", "nearest_after",
                "home_aff_prev", "home_aff_before", "home_aff_after", "home_aff_next",
                "gap_before", "gap_after", "second_before", "second_after", "nearest_next", "n_next",
                "field_div_before", "field_div_after"])
            CB, CA = np.stack(CB), np.stack(CA)
            perm = rng.permutation(len(df))
            if len(df) > 1:                                   # derangement-ish: avoid self pairs
                perm = np.where(perm == np.arange(len(df)), np.roll(perm, 1), perm)
            df["d_centroid_shuffled"] = 1 - (CB * CA[perm]).sum(1)
            df = df.join(imp.rename(columns={"sum": "cites_to_t", "size": "papers_to_t"}), on="author")
            r = df.cites_to_t.rank(method="first")
            df["impact_q"] = pd.qcut(r, min(C.N_QUANTILES, len(df)), labels=False) + 1
            out.append(df)
            n_rows += len(df)
        part = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
        part["discipline"] = C.DISC
        part["impact_mode"] = mode
        part.to_parquet(parts / f"cohort_{fy}.parquet", index=False)
        log(f"cohort {fy}: {len(grp):,} authors, {n_rows:,} author-age rows")

    res = pd.concat([pd.read_parquet(p) for p in sorted(parts.glob("cohort_*.parquet"))], ignore_index=True)
    res.to_parquet(C.OUT_DIR / "drift.parquet", index=False)
    log(f"saved drift.parquet ({len(res):,} rows)")


if __name__ == "__main__":
    sys.exit(main())
