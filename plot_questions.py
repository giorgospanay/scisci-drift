"""
One large figure per research question, all disciplines side by side (4 x 2 grid:
seven discipline panels, bottom-right panel holds the legend or colour bar).

    python plot_questions.py RESULTS_DIR [--metric d_centroid_k] [--out figures]

Reads the CSVs in results/<DISC>/ (quantiles, hist_pooled, crossing, destinations).
No titles; each panel is labelled with its discipline. Axes are shared across panels
(and heatmaps share one colour scale) so disciplines can be compared directly.

  Q1_baselines        How far do authors move, and is there a moment of change?
                      centroid distance (median, IQR) vs placebo, random author, field drift
  Q2_age_hist         Does drift depend on career stage?  distribution by career age
  Q3_cohorts          Do cohorts differ?  median per cohort x career age (heatmap)
  Q4_impact           Is impact a factor?  median by impact decile, lines = career age,
                      dashed = all ages (n-weighted), shown even when single ages are too thin
  Q4b_moving_out      ... and for leaving the field: share moving out, decile x career age
  Q5_destinations     Where do movers go?  share by destination discipline and career age
  Q6_types_by_age     Who are the interdisciplinary researchers?  share of migrants, integrators,
                      explorers (step 6) by career age, plus the absolute "crossed the border" share
  Q6b_types_by_impact the same by impact decile (career ages pooled)
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_drift import CAT, TEXT, TEXT2, SEQ, LABEL, ramp, save

ORDER = ["CS", "Math", "Physics", "Biology", "Sociology", "Economics", "Linguistics"]
COLOR = dict(zip(ORDER, CAT))           # destination colours follow the discipline
MIN_N = 30                              # hide line-plot points with fewer authors than this
MIN_CELL = 10                           # hide heatmap cells with fewer authors than this
N_BINS = 40                             # histogram bins across the plotted range


def grid(sharex=True, sharey=True, w=10, h=12):
    fig, axes = plt.subplots(4, 2, figsize=(w, h), sharex=sharex, sharey=sharey,
                             gridspec_kw={"hspace": 0.38, "wspace": 0.18})
    axes = axes.flat
    leg = axes[7]
    leg.axis("off")
    return fig, list(axes[:7]), leg


def label(ax, d, missing=False, why="no results"):
    ax.text(0.0, 1.03, d, transform=ax.transAxes, va="bottom", color=TEXT, fontsize=11, fontweight="bold")
    if missing:
        ax.text(0.5, 0.5, why, transform=ax.transAxes, ha="center", va="center", color=TEXT2)


def read(root, d, name):
    p = root / d / name
    return pd.read_csv(p) if p.exists() else None


def outer_labels(axes, xlabel, ylabel):
    for i, ax in enumerate(axes):
        if i in (5, 6):
            ax.set_xlabel(xlabel)
            ax.tick_params(labelbottom=True)
        if i % 2 == 0:
            ax.set_ylabel(ylabel)


def legend_panel(leg, handles, labels, title=None):
    leg.legend(handles, labels, loc="center", bbox_to_anchor=(0.5, 0.38), title=title, ncols=1,
               fontsize=10, title_fontsize=10)


# ── Q1 ─────────────────────────────────────────────────────────────────────────
def q1(root, out):
    series = ["d_centroid", "d_centroid_prev", "d_centroid_shuffled", "d_field"]
    fig, axes, leg = grid()
    hl = {}
    for ax, d in zip(axes, ORDER):
        q = read(root, d, "quantiles.csv")
        label(ax, d, q is None)
        if q is None:
            continue
        q = q[(q.first_year == 0) & (q.impact_q == 0) & (q.n >= MIN_N)]
        for s, c in zip(series, CAT):
            g = q[q.metric == s].sort_values("a")
            if g.empty:
                continue
            ax.fill_between(g.a, g["25%"], g["75%"], color=c, alpha=0.15, lw=0)
            hl[LABEL[s]] = ax.plot(g.a, g["median"], color=c, lw=2, marker="o", ms=3.5)[0]
        ax.set_xticks(sorted(q.a.unique()))
    axes[0].set_ylim(bottom=0)                          # shared y: set once, after all panels
    outer_labels(axes, "career age a", "cosine distance")
    legend_panel(leg, list(hl.values()), list(hl.keys()), "median (band: IQR)")
    save(fig, out, "Q1_baselines")


# ── Q2 ─────────────────────────────────────────────────────────────────────────
def rebin(g, xmax):
    """Merge the 0.005-wide bins so about N_BINS cover [0, xmax] (readable with few authors)."""
    w = (g.bin_hi - g.bin_lo).iloc[0]
    f = max(1, int(round(xmax / N_BINS / w)))
    k = np.arange(len(g)) // f
    return g.groupby(k).agg(bin_lo=("bin_lo", "min"), bin_hi=("bin_hi", "max"), count=("count", "sum"))


def q2(root, m, out):
    qs = [read(root, d, "quantiles.csv") for d in ORDER]
    xmax = max(q.loc[(q.metric == m) & (q.impact_q == 0) & (q.first_year == 0), "90%"].max()
               for q in qs if q is not None) * 1.5
    fig, axes, leg = grid(sharey=False)
    hl, hi = {}, xmax
    for ax, d in zip(axes, ORDER):
        h = read(root, d, "hist_pooled.csv")
        q = read(root, d, "quantiles.csv")
        label(ax, d, h is None)
        if h is None:
            continue
        h = h[(h.metric == m) & (h.impact_q == 0)]
        q = q[(q.metric == m) & (q.impact_q == 0) & (q.first_year == 0)]
        ages = sorted(h.a.unique())
        for a, c in zip(ages, ramp(len(ages))):
            g = h[h.a == a]
            if g["count"].sum() < MIN_N:
                continue
            g = rebin(g, xmax)
            dens = g["count"] / g["count"].sum() / (g.bin_hi - g.bin_lo)
            hl[f"age {a}"] = ax.step(g.bin_lo, dens, where="post", color=c, lw=1.6)[0]
            med = q.loc[q.a == a, "median"]
            if len(med):
                ax.axvline(med.iloc[0], color=c, lw=0.8, ls=":")
        ax.set_yticks([])
    for ax in axes:
        ax.set_xlim(0, hi)
    outer_labels(axes, f"{LABEL[m]} (cosine)", "density")
    legend_panel(leg, list(hl.values()), list(hl.keys()), "career age (dotted: median)")
    save(fig, out, f"Q2_age_hist_{m}")


# ── Q3 ─────────────────────────────────────────────────────────────────────────
def q3(root, m, out):
    piv = {}
    for d in ORDER:
        q = read(root, d, "quantiles.csv")
        if q is not None:
            q = q[(q.metric == m) & (q.impact_q == 0) & (q.first_year > 0) & (q.n >= MIN_CELL)]
            p = q.pivot(index="first_year", columns="a", values="median")
            if p.size:
                piv[d] = p
    vals = np.concatenate([p.values.ravel() for p in piv.values()])
    vmin, vmax = np.nanpercentile(vals, [2, 98])
    fig, axes, leg = grid(sharex=False, sharey=False, h=14)
    im = None
    for ax, d in zip(axes, ORDER):
        label(ax, d, d not in piv, "no results" if read(root, d, "quantiles.csv") is None
              else f"too few authors (< {MIN_CELL} per cell)")
        if d not in piv:
            ax.set_xticks([]); ax.set_yticks([])
            ax.grid(False)
            continue
        p = piv[d]
        im = ax.imshow(p.values, aspect="auto", cmap=SEQ, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(p.shape[1]), p.columns)
        ys = range(0, p.shape[0], 4)
        ax.set_yticks(list(ys), [p.index[i] for i in ys])
        ax.grid(False)
    outer_labels(axes, "career age a", "cohort (first year)")
    if im is not None:
        cax = leg.inset_axes([0.1, 0.45, 0.8, 0.08])
        fig.colorbar(im, cax=cax, orientation="horizontal", label=f"median {LABEL[m]}")
    save(fig, out, f"Q3_cohorts_{m}")


# ── Q4 ─────────────────────────────────────────────────────────────────────────
def q4(root, m, out):
    fig, axes, leg = grid()
    hl = {}
    for ax, d in zip(axes, ORDER):
        q = read(root, d, "quantiles.csv")
        label(ax, d, q is None)
        if q is None:
            continue
        q = q[(q.metric == m) & (q.impact_q > 0) & (q.first_year == 0)]
        ages = sorted(q.a.unique())
        for a, c in zip(ages, ramp(len(ages))):
            g = q[(q.a == a) & (q.n >= MIN_N)].sort_values("impact_q")
            if len(g):
                hl[f"age {a}"] = ax.plot(g.impact_q, g["median"], color=c, lw=1.8, marker="o", ms=3)[0]
        pool = q[q.n >= 1].assign(w=q["median"] * q.n).groupby("impact_q")[["w", "n"]].sum()
        pool = pool[pool.n >= MIN_N]
        if len(pool):                        # n-weighted mean of the per-age medians, all ages
            hl["all ages (weighted)"] = ax.plot(pool.index, pool.w / pool.n, color=TEXT2, lw=1.6, ls="--")[0]
        ax.set_xticks([1, 2, 4, 6, 8, 10])
    outer_labels(axes, "impact decile (1 = lowest)", "median distance")
    keys = [k for k in hl if k.startswith("age")] + [k for k in hl if not k.startswith("age")]
    legend_panel(leg, [hl[k] for k in keys], keys, "career age")
    save(fig, out, f"Q4_impact_{m}")


def q4b(root, out):
    piv = {}
    for d in ORDER:
        c = read(root, d, "crossing.csv")
        if c is not None:
            c = c[(c.first_year == 0) & (c.impact_q > 0) & (c.n >= MIN_CELL)]
            p = c.pivot(index="impact_q", columns="a", values="moved_by_centroid")
            if p.size:
                piv[d] = p
    vals = np.concatenate([p.values.ravel() for p in piv.values()])
    vmax = np.nanpercentile(vals, 98)
    fig, axes, leg = grid(sharex=False, sharey=False, h=14)
    im = None
    for ax, d in zip(axes, ORDER):
        label(ax, d, d not in piv, "no results" if read(root, d, "quantiles.csv") is None
              else f"too few authors (< {MIN_CELL} per cell)")
        if d not in piv:
            ax.set_xticks([]); ax.set_yticks([])
            ax.grid(False)
            continue
        p = piv[d]
        im = ax.imshow(p.values, aspect="auto", cmap=SEQ, origin="lower", vmin=0, vmax=vmax)
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                v = p.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=6,
                            color="white" if v > vmax * 0.6 else TEXT)
        ax.set_xticks(range(p.shape[1]), p.columns)
        ax.set_yticks(range(p.shape[0]), p.index)
        ax.grid(False)
    outer_labels(axes, "career age a", "impact decile (1 = lowest)")
    if im is not None:
        cax = leg.inset_axes([0.1, 0.45, 0.8, 0.08])
        fig.colorbar(im, cax=cax, orientation="horizontal",
                     label="share moving out (before nearest home,\nafter nearest another discipline)",
                     format=plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    save(fig, out, "Q4b_moving_out")


# ── Q5 ─────────────────────────────────────────────────────────────────────────
def q5(root, out):
    fig, axes, leg = grid()
    hl = {}
    for ax, d in zip(axes, ORDER):
        t = read(root, d, "destinations.csv")
        label(ax, d, t is None)
        if t is None:
            continue
        t = t.assign(share=t.n / t.groupby("a").n.transform("sum"))
        for dest in ORDER:
            g = t[t.nearest_after == dest].sort_values("a")
            if len(g):
                hl[dest] = ax.plot(g.a, g.share, color=COLOR[dest], lw=1.8, marker="o", ms=3)[0]
        ax.set_xticks(sorted(t.a.unique()))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].set_ylim(bottom=0)
    outer_labels(axes, "career age a", "share of movers")
    keys = [k for k in ORDER if k in hl]
    legend_panel(leg, [hl[k] for k in keys], keys, "destination discipline")
    save(fig, out, "Q5_destinations")


# ── Q6 ─────────────────────────────────────────────────────────────────────────
TYPE_COL = {"migrant": CAT[1], "integrator": CAT[2], "explorer": CAT[6]}


def _types(root, out, by, name, xlabel):
    fig, axes, leg = grid()
    hl = {}
    for ax, d in zip(axes, ORDER):
        t = read(root, d, "typology_shares.csv")
        label(ax, d, t is None, "no results (run step 6)")
        if t is None:
            continue
        if by == "a":
            t = t[(t.first_year == 0) & (t.impact_q == 0)]
        else:                                    # pool career ages, weighted by n
            t = t[(t.first_year == 0) & (t.impact_q > 0)]
            cols = [c for c in t.columns if c.startswith("share_")]
            t = t.assign(**{c: t[c] * t.n for c in cols}).groupby("impact_q")[cols + ["n"]].sum()
            t = t.assign(**{c: t[c] / t.n for c in cols}).reset_index()
        t = t[t.n >= MIN_N].sort_values(by)
        for ty, c in TYPE_COL.items():
            hl[ty] = ax.plot(t[by], t[f"share_{ty}"], color=c, lw=2, marker="o", ms=3.5)[0]
        hl["crossed the border (absolute)"] = ax.plot(t[by], t.share_crossed, color=TEXT2, lw=1.6, ls="--")[0]
        ax.set_xticks(sorted(t[by].unique()) if by == "a" else [1, 2, 4, 6, 8, 10])
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].set_ylim(bottom=0)
    outer_labels(axes, xlabel, "share of authors")
    legend_panel(leg, list(hl.values()), list(hl.keys()), "type")
    save(fig, out, name)


def q6(root, out):
    _types(root, out, "a", "Q6_types_by_age", "career age a")
    _types(root, out, "impact_q", "Q6b_types_by_impact", "impact decile (1 = lowest), all ages")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--metric", default="d_centroid_k",
                    choices=["d_centroid", "d_centroid_k", "d_max", "d_max_k", "d_mean_pair"])
    ap.add_argument("--out", type=Path, default=Path("figures"))
    a = ap.parse_args()
    out = a.out / "questions"
    out.mkdir(parents=True, exist_ok=True)
    q1(a.results, out)
    q2(a.results, a.metric, out)
    q3(a.results, a.metric, out)
    q4(a.results, a.metric, out)
    q4b(a.results, out)
    q5(a.results, out)
    q6(a.results, out)


if __name__ == "__main__":
    main()
