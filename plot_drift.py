"""
Local plots from the downloaded results (no cluster needed).

    python plot_drift.py RESULTS_DIR [--disc CS] [--metric d_centroid] [--out figures]

Figures have no titles (add captions in the paper).

RESULTS_DIR is the downloaded `results/` folder (one subfolder per discipline).
Figures:
  1_hist_by_age        distribution of the metric at each career age (all cohorts pooled)
  2_median_cohort_age  median per cohort x career age
  3_impact             median by impact decile, one line per career age
  4_baselines          the metric next to its baselines, per career age
  5_crossing           share moving out: before centroid nearest DISC, after nearest another discipline
  7_impact_raw_vs_k    impact gradient with and without the productivity control
  8_destinations       which discipline the after centroid is nearest to, by career age
  6_disciplines        median by career age for every discipline found in RESULTS_DIR
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be",
        "#1757ac", "#0f4a96", "#0e3d7e"]            # ordinal ramp, step 250 -> 700
SEQ = "Blues"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})
LABEL = {"d_centroid": "centroid distance", "d_max": "max cross distance",
         "d_max_k": "max cross distance (2 papers per window)",
         "d_centroid_k": "centroid distance (2 papers per window)", "d_mean_pair": "mean cross distance",
         "d_centroid_prev": "previous step (placebo)", "d_centroid_shuffled": "random other author",
         "d_field": "discipline's own drift"}


def ramp(n):
    idx = np.linspace(0, len(BLUE) - 1, n).round().astype(int)
    return [BLUE[i] for i in idx]


def save(fig, out, name):
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    print(f"  {out / name}.png")


def hist_by_age(R, m, out, disc):
    h = pd.read_csv(R / "hist_pooled.csv").query("metric == @m and impact_q == 0")
    q = pd.read_csv(R / "quantiles.csv").query("metric == @m and impact_q == 0 and first_year == 0")
    ages = sorted(h.a.unique())
    hi = q["90%"].max() * 1.6
    fig, ax = plt.subplots(figsize=(7, 4))
    for a, c in zip(ages, ramp(len(ages))):
        g = h[h.a == a]
        dens = g["count"] / g["count"].sum() / (g.bin_hi - g.bin_lo)
        ax.step(g.bin_lo, dens, where="post", color=c, lw=2, label=f"age {a}")
        med = q.loc[q.a == a, "median"].iloc[0]
        ax.axvline(med, color=c, lw=1, ls=":")
    ax.set_xlim(0, hi)
    ax.set_xlabel(f"{LABEL[m]} (cosine)")
    ax.set_ylabel("density")
    ax.legend(title="career age", ncols=2)
    save(fig, out, f"1_hist_by_age_{m}")


def median_cohort_age(R, m, out, disc):
    q = pd.read_csv(R / "quantiles.csv").query("metric == @m and impact_q == 0 and first_year > 0")
    p = q.pivot(index="first_year", columns="a", values="median")
    fig, ax = plt.subplots(figsize=(5, 7))
    im = ax.imshow(p.values, aspect="auto", cmap=SEQ, origin="upper")
    ax.set_xticks(range(p.shape[1]), p.columns)
    ax.set_yticks(range(p.shape[0]), p.index)
    ax.grid(False)
    ax.set_xlabel("career age a")
    ax.set_ylabel("cohort (first year)")
    fig.colorbar(im, ax=ax, shrink=0.6, label="median")
    save(fig, out, f"2_median_cohort_age_{m}")


def impact(R, m, out, disc):
    q = pd.read_csv(R / "quantiles.csv").query("metric == @m and impact_q > 0 and first_year == 0")
    ages = sorted(q.a.unique())
    fig, ax = plt.subplots(figsize=(7, 4))
    for a, c in zip(ages, ramp(len(ages))):
        g = q[q.a == a].sort_values("impact_q")
        ax.plot(g.impact_q, g["median"], color=c, lw=2, marker="o", ms=4, label=f"age {a}")
    ax.set_xticks(range(1, int(q.impact_q.max()) + 1))
    ax.set_xlabel("impact decile within cohort × age (citations up to t; 1 = lowest)")
    ax.set_ylabel(f"median {LABEL[m]}")
    ax.legend(title="career age", ncols=2)
    save(fig, out, f"3_impact_{m}")


def baselines(R, m, out, disc):
    q = pd.read_csv(R / "quantiles.csv").query("impact_q == 0 and first_year == 0")
    series = [m, "d_centroid_prev", "d_centroid_shuffled", "d_field"] if m == "d_centroid" else [m]
    fig, ax = plt.subplots(figsize=(7, 4))
    for s, c in zip(series, CAT):
        g = q[q.metric == s].sort_values("a")
        if g["median"].isna().all():
            continue
        ax.fill_between(g.a, g["25%"], g["75%"], color=c, alpha=0.15, lw=0)
        ax.plot(g.a, g["median"], color=c, lw=2, marker="o", ms=4, label=LABEL[s])
    ax.set_xticks(sorted(q.a.unique()))
    ax.set_xlabel("career age a")
    ax.set_ylabel("cosine distance (median, IQR band)")
    ax.set_ylim(bottom=0)
    ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, out, f"4_baselines_{m}")


def crossing(R, out, disc):
    c = pd.read_csv(R / "crossing.csv").query("first_year == 0 and impact_q > 0")
    # moved = before centroid nearest DISC, after centroid nearest another discipline.
    # ("left_by_centroid" alone is mostly authors already nearest another field before t.)
    p = c.pivot(index="impact_q", columns="a", values="moved_by_centroid")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(p.values, aspect="auto", cmap=SEQ, origin="lower")
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            v = p.values[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7,
                    color="white" if v > np.nanmax(p.values) * 0.6 else TEXT)
    ax.set_xticks(range(p.shape[1]), p.columns)
    ax.set_yticks(range(p.shape[0]), p.index)
    ax.grid(False)
    ax.set_xlabel("career age a")
    ax.set_ylabel("impact decile (1 = lowest)")
    fig.colorbar(im, ax=ax, shrink=0.7)
    save(fig, out, "5_crossing")


def impact_raw_vs_k(R, out, disc):
    q = pd.read_csv(R / "quantiles.csv").query("impact_q > 0 and first_year == 0")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, m in zip(axes, ["d_centroid", "d_centroid_k"]):
        g0 = q[q.metric == m]
        ages = sorted(g0.a.unique())
        for a, c in zip(ages, ramp(len(ages))):
            g = g0[g0.a == a].sort_values("impact_q")
            ax.plot(g.impact_q, g["median"], color=c, lw=2, marker="o", ms=4, label=f"age {a}")
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("impact decile (1 = lowest)")
        ax.set_ylabel(f"median {LABEL[m]}")
        ax.text(-0.12, 1.02, "(a)" if m == "d_centroid" else "(b)",
                transform=ax.transAxes, color=TEXT, fontsize=11, fontweight="bold")
    axes[0].legend(title="career age", ncols=2)
    save(fig, out, "7_impact_raw_vs_k")


def destinations(R, out, disc):
    d = pd.read_csv(R / "destinations.csv")
    d["share"] = d.n / d.groupby("a").n.transform("sum")
    p = d.pivot(index="a", columns="nearest_after", values="share")
    p = p[p.mean().sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(7, 4))
    for (name, s), c in zip(p.items(), CAT):
        ax.plot(p.index, s, color=c, lw=2, marker="o", ms=4, label=name)
    ax.set_xticks(p.index)
    ax.set_xlabel("career age a")
    ax.set_ylabel("share of authors nearest another field")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, out, "8_destinations")


def disciplines(root, m, out):
    found = [d for d in sorted(root.iterdir()) if (d / "quantiles.csv").exists()]
    if len(found) < 2:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for d, c in zip(found[:8], CAT):
        g = pd.read_csv(d / "quantiles.csv").query("metric == @m and impact_q == 0 and first_year == 0")
        g = g.sort_values("a")
        ax.plot(g.a, g["median"], color=c, lw=2, marker="o", ms=4, label=d.name)
        if len(found) <= 4:
            ax.text(g.a.iloc[-1] + 0.3, g["median"].iloc[-1], d.name, color=TEXT2, va="center", fontsize=8)
    ax.set_xlabel("career age a")
    ax.set_ylabel(f"median {LABEL[m]}")
    ax.legend()
    save(fig, out, f"6_disciplines_{m}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--disc", default="CS")
    ap.add_argument("--metric", default="d_centroid", choices=["d_centroid", "d_centroid_k", "d_max", "d_max_k", "d_mean_pair"])
    ap.add_argument("--out", type=Path, default=Path("figures"))
    a = ap.parse_args()
    R = a.results / a.disc
    out = a.out / a.disc
    out.mkdir(parents=True, exist_ok=True)
    hist_by_age(R, a.metric, out, a.disc)
    median_cohort_age(R, a.metric, out, a.disc)
    impact(R, a.metric, out, a.disc)
    baselines(R, a.metric, out, a.disc)
    crossing(R, out, a.disc)
    impact_raw_vs_k(R, out, a.disc)
    destinations(R, out, a.disc)
    disciplines(a.results, a.metric, a.out)


if __name__ == "__main__":
    main()
