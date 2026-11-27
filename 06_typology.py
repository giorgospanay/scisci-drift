"""
Step 6 — Interdisciplinary types per author x career age (cheap; reruns without step 4).

Thresholds are relative to peers: computed within discipline x cohort x career age, with
TYPE_Q (default 10 %) as the cut. Types are assigned in this order (first match wins):

  migrant      moved toward another field: toward_other in the top TYPE_Q of the group
               AND the after centroid is closer to another field than to home (home_aff_after < 0)
  integrator   sits on the border between home and another field after t:
               |home_aff_after| in the bottom TYPE_Q of the group
  explorer     broad after t while the core stays home: spread_after (mean distance of the after
               papers to their own centroid) in the top TYPE_Q AND home_aff_after > 0
  stayer       everyone else

  toward_other = home_aff_before - home_aff_after   (> 0: moved toward another field)

Extra flags (not exclusive):
  crossed            home_aff_before > 0 and home_aff_after < 0 (crossed the border; absolute, no quantile)
  persistent         migrant who is still closer to another field in the next window (NaN if unknown)
  beyond_own_pace    toward_other larger than the author's own directional change one window earlier

Outputs (RESULTS_DIR):
  typology.parquet          author x a with toward_other, flags and type
  typology_shares.csv       share of each type and flag per cohort x a x impact_q (0 = pooled)
  typology_profiles.csv     mean characteristics per type (validation: tags, breadth, citations ...)
  interdisc_quantiles.csv   quantiles of toward_other, home_aff_after, gap_after, field_div_after
"""
import sys

import numpy as np
import pandas as pd

import config as C
from common import log

TYPES = ["migrant", "integrator", "explorer", "stayer"]


def main():
    df = pd.read_parquet(C.OUT_DIR / "drift.parquet")
    if "home_aff_before" not in df:
        raise SystemExit("drift.parquet has no home_aff_* columns: rerun step 4 with the current code")
    q = C.TYPE_Q
    df["toward_other"] = df.home_aff_before - df.home_aff_after
    df["abs_aff_after"] = df.home_aff_after.abs()
    g = df.groupby(["first_year", "a"])
    hi_tow = g.toward_other.transform(lambda x: x.quantile(1 - q))
    lo_abs = g.abs_aff_after.transform(lambda x: x.quantile(q))
    hi_spr = g.spread_after.transform(lambda x: x.quantile(1 - q))

    mig = (df.toward_other >= hi_tow) & (df.home_aff_after < 0)
    integ = (df.abs_aff_after <= lo_abs) & ~mig
    expl = (df.spread_after >= hi_spr) & (df.home_aff_after > 0) & ~mig & ~integ
    df["type"] = np.select([mig, integ, expl], TYPES[:3], default="stayer")
    df["crossed"] = (df.home_aff_before > 0) & (df.home_aff_after < 0)
    df["persistent"] = np.where(mig & df.home_aff_next.notna(), df.home_aff_next < 0, np.nan)
    df["beyond_own_pace"] = np.where(df.home_aff_prev.notna(),
                                     df.toward_other > (df.home_aff_prev - df.home_aff_before), np.nan)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    keep = ["author", "first_year", "a", "t", "impact_q", "cites_to_t", "toward_other", "home_aff_before",
            "home_aff_after", "home_aff_next", "gap_after", "type", "crossed", "persistent", "beyond_own_pace"]
    df[keep].to_parquet(C.RESULTS_DIR / "typology.parquet", index=False)
    log("type shares (all cohorts and ages):\n" + df.type.value_counts(normalize=True).round(3).to_string())

    both = pd.concat([df.assign(impact_q=0), df], ignore_index=True)
    both = pd.concat([both, both.assign(first_year=0)], ignore_index=True)
    for t in TYPES:
        both[f"is_{t}"] = both.type == t
    sh = both.groupby(["first_year", "a", "impact_q"]).agg(
        n=("author", "size"), **{f"share_{t}": (f"is_{t}", "mean") for t in TYPES},
        share_crossed=("crossed", "mean"), share_persistent_migrants=("persistent", "mean"),
        share_beyond_own_pace=("beyond_own_pace", "mean")).reset_index()
    sh.to_csv(C.RESULTS_DIR / "typology_shares.csv", index=False)

    prof_cols = ["n_before", "n_after", "papers_to_t", "cites_to_t", "d_centroid_k", "d_max_k",
                 "spread_before", "spread_after", "field_div_before", "field_div_after",
                 "home_share_before", "home_share_after", "home_aff_before", "home_aff_after", "gap_after"]
    prof = df.groupby("type")[prof_cols].mean()
    prof.insert(0, "n", df.type.value_counts())
    prof["share_crossed"] = df.groupby("type").crossed.mean()
    prof.reindex(TYPES).reset_index().to_csv(C.RESULTS_DIR / "typology_profiles.csv", index=False)

    cols = ["toward_other", "home_aff_after", "gap_after", "field_div_after"]
    pooled = pd.concat([df.assign(impact_q=0), df])
    iq = pooled.groupby(["a", "impact_q"])[cols].describe(percentiles=[.1, .25, .5, .75, .9])
    iq = iq.stack(level=0, future_stack=True).reset_index().rename(columns={"level_2": "metric"})
    iq.drop(columns=["std", "min", "max"]).rename(columns={"count": "n", "50%": "median"}).to_csv(
        C.RESULTS_DIR / "interdisc_quantiles.csv", index=False)
    log("saved typology.parquet, typology_shares.csv, typology_profiles.csv, interdisc_quantiles.csv")


if __name__ == "__main__":
    sys.exit(main())
