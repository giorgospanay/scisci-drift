"""
Step 5 — Summaries to download and plot locally (RESULTS_DIR = results/DISC/).

  drift.parquet        the full author x a table from step 4 (small; for any re-analysis)
  retention.csv        roster size and authors with valid windows, per cohort x a
  hist.csv             histogram counts: metric, first_year, a, impact_q (0 = all), bin_lo, bin_hi, count
  quantiles.csv        n, mean, q10/q25/median/q75/q90 per metric x cohort x a x impact_q (0 = all)
  compare_ages.csv     within a cohort: every pair of career ages (Wasserstein, KS)
  compare_cohorts.csv  at the same career age: every pair of cohorts
  compare_impact.csv   within cohort x a: every impact quantile against the lowest
  crossing.csv         field movement shares per cohort x a x impact_q
  regression.txt       OLS (clustered by author) and median regressions of d_centroid
"""
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

import config as cfg
from common import log

BASELINES = ["d_centroid_prev", "d_centroid_shuffled", "d_field"]


def hist(df, keys):
    edges = np.linspace(0, cfg.HIST_MAX, cfg.HIST_BINS + 1)
    rows = []
    for k, g in df.groupby(keys):
        for m in cfg.METRICS + BASELINES:
            x = np.clip(g[m].dropna().values, 0, cfg.HIST_MAX - 1e-9)
            cnt, _ = np.histogram(x, edges)
            rows.append(pd.DataFrame({**dict(zip(keys, k)), "metric": m,
                                      "bin_lo": edges[:-1], "bin_hi": edges[1:], "count": cnt}))
    return pd.concat(rows, ignore_index=True)


def quant(df, keys):
    q = df.groupby(keys)[cfg.METRICS + BASELINES].describe(percentiles=[.1, .25, .5, .75, .9])
    q = q.stack(level=0, future_stack=True).reset_index().rename(columns={f"level_{len(keys)}": "metric"})
    return q.drop(columns=["std", "min", "max"]).rename(columns={"count": "n", "50%": "median"})


def compare(df, within, across, pairs_fn):
    rows = []
    for k, g in df.groupby(within):
        k = k if isinstance(k, tuple) else (k,)
        groups = {v: gg for v, gg in g.groupby(across)}
        for u, v in pairs_fn(sorted(groups)):
            for m in cfg.METRICS:
                x, y = groups[u][m].dropna(), groups[v][m].dropna()
                if len(x) < 20 or len(y) < 20:
                    continue
                ks = stats.ks_2samp(x, y)
                rows.append({**dict(zip(within, k)), f"{across}_1": u, f"{across}_2": v, "metric": m,
                             "n_1": len(x), "n_2": len(y), "median_1": x.median(), "median_2": y.median(),
                             "wasserstein": stats.wasserstein_distance(x, y),
                             "ks": ks.statistic, "ks_p": ks.pvalue})
    return pd.DataFrame(rows)


def regressions(df, path):
    import statsmodels.formula.api as smf
    d = df.dropna(subset=["d_centroid", "d_field"]).copy()
    d["lnb"], d["lna"] = np.log(d.n_before), np.log(d.n_after)
    f = "d_centroid ~ C(a) + C(first_year) + C(impact_q) + lnb + lna + d_field"
    with open(path, "w") as fh:
        ols = smf.ols(f, d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.author)[0]})
        fh.write("OLS, SE clustered by author\n" + str(ols.summary()) + "\n\n")
        try:
            med = smf.quantreg(f, d).fit(q=0.5, max_iter=5000)
            fh.write("Median regression\n" + str(med.summary()) + "\n")
        except Exception as e:  # noqa: BLE001
            fh.write(f"Median regression failed: {e}\n")


def main():
    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(cfg.OUT_DIR / "drift.parquet")
    ro = pd.read_parquet(cfg.OUT_DIR / "roster.parquet")
    df.to_parquet(cfg.RESULTS_DIR / "drift.parquet", index=False)

    ret = df.groupby(["first_year", "a"]).size().rename("n_valid").reset_index()
    ret = ret.merge(ro.first_year.value_counts().rename("n_roster"), left_on="first_year", right_index=True)
    ret["share_valid"] = ret.n_valid / ret.n_roster
    ret.to_csv(cfg.RESULTS_DIR / "retention.csv", index=False)
    log("valid share by career age:\n" + ret.groupby("a").share_valid.mean().round(3).to_string())

    allq = df.assign(impact_q=0)
    both = pd.concat([allq, df], ignore_index=True)
    keys = ["first_year", "a", "impact_q"]
    hist(both, keys).to_csv(cfg.RESULTS_DIR / "hist.csv", index=False)
    # also pooled over cohorts, first_year = 0
    pooled = both.assign(first_year=0)
    hist(pooled, keys).to_csv(cfg.RESULTS_DIR / "hist_pooled.csv", index=False)
    pd.concat([quant(both, keys), quant(pooled, keys)]).to_csv(cfg.RESULTS_DIR / "quantiles.csv", index=False)
    log("saved hist.csv, hist_pooled.csv, quantiles.csv")

    compare(df, ["first_year"], "a", lambda v: combinations(v, 2)).to_csv(
        cfg.RESULTS_DIR / "compare_ages.csv", index=False)
    compare(df, ["a"], "first_year", lambda v: combinations(v, 2)).to_csv(
        cfg.RESULTS_DIR / "compare_cohorts.csv", index=False)
    compare(df, ["first_year", "a"], "impact_q", lambda v: [(v[0], x) for x in v[1:]]).to_csv(
        cfg.RESULTS_DIR / "compare_impact.csv", index=False)
    log("saved compare_*.csv")

    both = pd.concat([both, pooled], ignore_index=True)       # first_year = 0: all cohorts
    cr = both.assign(
        left_by_centroid=both.nearest_after != cfg.DISC,
        was_out_before=both.nearest_before != cfg.DISC,
        moved_by_centroid=(both.nearest_before == cfg.DISC) & (both.nearest_after != cfg.DISC),
        top_field_not_home=both.top_field_after != cfg.DISC,
        home_share_change=both.home_share_after - both.home_share_before)
    cr = cr.groupby(keys).agg(
        n=("author", "size"), left_by_centroid=("left_by_centroid", "mean"),
        was_out_before=("was_out_before", "mean"), moved_by_centroid=("moved_by_centroid", "mean"),
        top_field_not_home=("top_field_not_home", "mean"),
        home_share_change=("home_share_change", "mean")).reset_index()
    cr.to_csv(cfg.RESULTS_DIR / "crossing.csv", index=False)
    dest = df[df.nearest_after != cfg.DISC].groupby(["a", "nearest_after"]).size().rename("n").reset_index()
    dest.to_csv(cfg.RESULTS_DIR / "destinations.csv", index=False)
    log("saved crossing.csv, destinations.csv")

    regressions(df, cfg.RESULTS_DIR / "regression.txt")
    log("saved regression.txt")


if __name__ == "__main__":
    sys.exit(main())
