"""
Local comparison across disciplines, from the downloaded results (no cluster needed).

    python compare_disciplines.py RESULTS_DIR [--metric d_centroid_k] [--age 8] [--out figures]

Reads results/<DISC>/drift.parquet for every discipline present and tests every
pair of disciplines one by one. Figures have no titles (add captions in the paper).

Tables (OUT/disciplines/):
  summary_by_age.csv    per discipline x career age: n, median/IQR of the metric, share moving out
  pairwise_tests.csv    per career age, every pair of disciplines: medians, Wasserstein, KS (+ Holm-adjusted p)
  transitions.csv       home -> destination: authors whose before centroid is nearest home and
                        after centroid nearest destination (count, share of all, share of movers)
  impact_gradient.csv   per discipline x career age x decile: median metric and share moving out
  impact_tests.csv      per discipline x career age: top vs bottom decile (Wasserstein, KS)

Figures:
  D1_median_by_age       median metric by career age, one line per discipline (IQR band)
  D2_moving_out          share moving out of the home discipline by career age
  D3_transitions         home x destination heatmap (share of all authors with that home)
  D4_impact              median metric by impact decile, one panel per discipline; lines = career
                         ages with >= MIN_N authors per decile, dashed = all ages pooled
  D5_pairwise_<age>      Wasserstein distance between disciplines at one career age (* = Holm p < 0.05)
"""
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from plot_drift import CAT, TEXT, TEXT2, SEQ, LABEL, ramp, save

ORDER = ["CS", "Math", "Physics", "Biology", "Sociology", "Economics", "Linguistics"]
COLOR = dict(zip(ORDER, CAT))          # colour follows the discipline, whatever subset is present
MIN_N = 30                             # skip groups smaller than this in tests and plots


def load(root):
    dfs = []
    for d in ORDER:
        p = root / d / "drift.parquet"
        if p.exists():
            dfs.append(pd.read_parquet(p).assign(discipline=d))
    if not dfs:
        raise SystemExit(f"no results/<DISC>/drift.parquet under {root}")
    df = pd.concat(dfs, ignore_index=True)
    df["moved_out"] = (df.nearest_before == df.discipline) & (df.nearest_after != df.discipline)
    print("disciplines:", ", ".join(f"{d} ({n:,} rows)" for d, n in df.discipline.value_counts()[
        [d for d in ORDER if d in set(df.discipline)]].items()))
    return df


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    out = np.empty_like(adj)
    out[o] = adj
    return out


def summary(df, m):
    g = df.groupby(["discipline", "a"])
    s = g[m].describe(percentiles=[.25, .5, .75])[["count", "25%", "50%", "75%"]]
    s.columns = ["n", "q25", "median", "q75"]
    s["share_moving_out"] = g.moved_out.mean()
    return s.reset_index()


def pairwise(df, m):
    rows = []
    for a, ga in df.groupby("a"):
        groups = {d: g[m].dropna() for d, g in ga.groupby("discipline")}
        for d1, d2 in combinations([d for d in ORDER if d in groups], 2):
            x, y = groups[d1], groups[d2]
            if len(x) < MIN_N or len(y) < MIN_N:
                continue
            ks = stats.ks_2samp(x, y)
            rows.append({"a": a, "disc_1": d1, "disc_2": d2, "metric": m, "n_1": len(x), "n_2": len(y),
                         "median_1": x.median(), "median_2": y.median(),
                         "wasserstein": stats.wasserstein_distance(x, y),
                         "ks": ks.statistic, "ks_p": ks.pvalue})
    t = pd.DataFrame(rows)
    if len(t):
        t["ks_p_holm"] = holm(t.ks_p.values)
    return t


def transitions(df):
    base = df.groupby("discipline").size().rename("n_home")
    mv = df[df.moved_out].groupby(["discipline", "nearest_after"]).size().rename("n").reset_index()
    mv = mv.rename(columns={"discipline": "home", "nearest_after": "destination"})
    mv = mv.merge(base, left_on="home", right_index=True)
    mv["share_of_all"] = mv.n / mv.n_home
    mv["share_of_movers"] = mv.n / mv.groupby("home").n.transform("sum")
    return mv


def impact(df, m):
    g = df.groupby(["discipline", "a", "impact_q"])
    t = g.agg(n=(m, "size"), median=(m, "median"), share_moving_out=("moved_out", "mean")).reset_index()
    rows = []
    for (d, a), ga in df.groupby(["discipline", "a"]):
        lo = ga.loc[ga.impact_q == ga.impact_q.min(), m].dropna()
        hi = ga.loc[ga.impact_q == ga.impact_q.max(), m].dropna()
        if len(lo) < MIN_N or len(hi) < MIN_N:
            continue
        ks = stats.ks_2samp(lo, hi)
        rows.append({"discipline": d, "a": a, "metric": m, "n_bottom": len(lo), "n_top": len(hi),
                     "median_bottom": lo.median(), "median_top": hi.median(),
                     "wasserstein": stats.wasserstein_distance(lo, hi), "ks": ks.statistic, "ks_p": ks.pvalue})
    return t, pd.DataFrame(rows)


# ── figures ───────────────────────────────────────────────────────────────────
def fig_median(s, m, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    for d in [d for d in ORDER if d in set(s.discipline)]:
        g = s[(s.discipline == d) & (s.n >= MIN_N)].sort_values("a")
        ax.fill_between(g.a, g.q25, g.q75, color=COLOR[d], alpha=0.10, lw=0)
        ax.plot(g.a, g["median"], color=COLOR[d], lw=2, marker="o", ms=4, label=d)
    ax.set_xticks(sorted(s.a.unique()))
    ax.set_xlabel("career age a")
    ax.set_ylabel(f"{LABEL[m]} (median, IQR band)")
    ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, out, f"D1_median_by_age_{m}")


def fig_moving_out(s, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    for d in [d for d in ORDER if d in set(s.discipline)]:
        g = s[(s.discipline == d) & (s.n >= MIN_N)].sort_values("a")
        ax.plot(g.a, g.share_moving_out, color=COLOR[d], lw=2, marker="o", ms=4, label=d)
    ax.set_xticks(sorted(s.a.unique()))
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("career age a")
    ax.set_ylabel("share moving out of home discipline")
    ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, out, "D2_moving_out")


def fig_transitions(tr, out):
    present = [d for d in ORDER if d in set(tr.home) | set(tr.destination)]
    homes = [d for d in present if d in set(tr.home)]
    p = tr.pivot(index="home", columns="destination", values="share_of_all").reindex(index=homes, columns=present)
    fig, ax = plt.subplots(figsize=(1 + 0.8 * len(present), 0.8 + 0.6 * len(homes)))
    im = ax.imshow(p.values, cmap=SEQ, aspect="auto")
    vmax = np.nanmax(p.values)
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            v = p.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=7,
                        color="white" if v > vmax * 0.6 else TEXT)
            elif homes[i] == present[j]:
                ax.text(j, i, "–", ha="center", va="center", color=TEXT2)
    ax.set_xticks(range(len(present)), present, rotation=30, ha="right")
    ax.set_yticks(range(len(homes)), homes)
    ax.grid(False)
    ax.set_xlabel("destination (after centroid nearest)")
    ax.set_ylabel("home discipline")
    fig.colorbar(im, ax=ax, shrink=0.8, label="share of authors with that home",
                 format=plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    save(fig, out, "D3_transitions")


def fig_impact(t, m, out, df):
    discs = [d for d in ORDER if d in set(t.discipline)]
    nc = min(4, len(discs))
    nr = int(np.ceil(len(discs) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.8 * nr), sharex=True, squeeze=False)
    ages = sorted(t.a.unique())
    cols = dict(zip(ages, ramp(len(ages))))
    for ax, d in zip(axes.flat, discs):
        for a in ages:
            g = t[(t.discipline == d) & (t.a == a) & (t.n >= MIN_N)].sort_values("impact_q")
            if len(g):
                ax.plot(g.impact_q, g["median"], color=cols[a], lw=1.6, marker="o", ms=3, label=f"age {a}")
        # all career ages pooled: always drawn, so small disciplines still show a gradient
        pool = df[df.discipline == d].groupby("impact_q")[m].agg(["median", "size"]).reset_index()
        pool = pool[pool["size"] >= MIN_N]
        ax.plot(pool.impact_q, pool["median"], color=TEXT2, lw=1.6, ls="--", label="all ages")
        ax.text(0.0, 1.03, d, transform=ax.transAxes, va="bottom", color=TEXT, fontsize=10, fontweight="bold")
        ax.set_xticks([1, 5, 10])
    for ax in axes.flat[len(discs):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("impact decile")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"median {LABEL[m]}", fontsize=8)
    hl = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            hl.setdefault(l, h)
    keys = [f"age {a}" for a in ages if f"age {a}" in hl] + ["all ages"]
    fig.legend([hl[k] for k in keys], keys, ncols=len(keys), loc="upper center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    save(fig, out, f"D4_impact_{m}")


def fig_pairwise(pw, age, out):
    t = pw[pw.a == age]
    if t.empty:
        print(f"  no pairwise tests at age {age}")
        return
    present = [d for d in ORDER if d in set(t.disc_1) | set(t.disc_2)]
    M = pd.DataFrame(np.nan, index=present, columns=present)
    S = pd.DataFrame("", index=present, columns=present)
    for r in t.itertuples():
        M.loc[r.disc_1, r.disc_2] = M.loc[r.disc_2, r.disc_1] = r.wasserstein
        S.loc[r.disc_1, r.disc_2] = S.loc[r.disc_2, r.disc_1] = "*" if r.ks_p_holm < 0.05 else ""
    fig, ax = plt.subplots(figsize=(1 + 0.8 * len(present), 0.6 + 0.7 * len(present)))
    im = ax.imshow(M.values, cmap=SEQ)
    vmax = np.nanmax(M.values)
    for i in range(len(present)):
        for j in range(len(present)):
            v = M.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.3f}{S.values[i, j]}", ha="center", va="center", fontsize=7,
                        color="white" if v > vmax * 0.6 else TEXT)
    ax.set_xticks(range(len(present)), present, rotation=30, ha="right")
    ax.set_yticks(range(len(present)), present)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label=f"Wasserstein distance, age {age}")
    save(fig, out, f"D5_pairwise_age{age}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--metric", default="d_centroid_k",
                    choices=["d_centroid", "d_centroid_k", "d_max", "d_max_k", "d_mean_pair"])
    ap.add_argument("--age", type=int, default=8, help="career age for the pairwise heatmap")
    ap.add_argument("--out", type=Path, default=Path("figures"))
    a = ap.parse_args()
    out = a.out / "disciplines"
    out.mkdir(parents=True, exist_ok=True)
    df = load(a.results)
    m = a.metric

    s = summary(df, m)
    pw = pairwise(df, m)
    tr = transitions(df)
    it, itest = impact(df, m)
    s.to_csv(out / f"summary_by_age_{m}.csv", index=False)
    pw.to_csv(out / f"pairwise_tests_{m}.csv", index=False)
    tr.to_csv(out / "transitions.csv", index=False)
    it.to_csv(out / f"impact_gradient_{m}.csv", index=False)
    itest.to_csv(out / f"impact_tests_{m}.csv", index=False)
    print(f"  tables in {out}")

    fig_median(s, m, out)
    fig_moving_out(s, out)
    fig_transitions(tr, out)
    fig_impact(it, m, out, df)
    fig_pairwise(pw, a.age, out)


if __name__ == "__main__":
    main()
