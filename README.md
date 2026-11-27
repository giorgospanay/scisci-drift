# scisci-drift: how far do authors move, and when?

For each discipline, authors are grouped into cohorts by their first publication year. About 10k
authors are sampled per cohort. For career age `a` we set `t = first_year + a` and compare the
author's papers in **before = [t−2, t]** (this includes `t`) with their papers in
**after = [t+1, t+3]**. Distances are cosine distances between L2-normalised SPECTER2 vectors.

## Folders

| What | Where |
|---|---|
| Code, Slurm scripts, logs | `/N/slate/gpanayio/scisci-drift/` (`logs/` is created by `submit_all.sh`) |
| Results to download | `/N/slate/gpanayio/scisci-drift/results/<DISC>/` |
| Large intermediates | `/N/scratch/gpanayio/scisci-drift/` (`careers.parquet`, `field_centroids.npz`, `<DISC>/…`) |
| Inputs, read only | `/N/scratch/gpanayio/scisci-temporal/`: `papers.tsv`, `paper_cites.npz`, `embeddings_needed{,_ids}.npy`; and the raw works TSV in `openalex-pre/` |

## Steps

| Step | Script | Scope | Output |
|---|---|---|---|
| 1 | `01_careers.py` | all disciplines, run once | first year, number of papers, and home discipline (majority field in the first 3 career years) |
| 1b | `01b_field_centroids.py` | all disciplines, run once | yearly centroid of each discipline |
| 2 | `02_sample.py` | `DISC` | 1.5 × N authors per cohort in a fixed random order, plus all their papers |
| 3 | `03_works_pass.py` | `DISC` | one pass over the works TSV: each author's true first year anywhere in OpenAlex, and citations by year |
| 4 | `04_drift.py` | `DISC` | the first N authors per cohort that pass the true-first-year check; one row per author × a |
| 5 | `05_summarize.py` | `DISC` | the CSVs in `results/<DISC>/` |
| 6 | `06_typology.py` | `DISC` | interdisciplinary types per author × a (migrant, integrator, explorer, stayer), their shares and profiles |
| local | `plot_drift.py` | any | figures from the downloaded `results/` |

### Columns in `drift.parquet`

**Distances**

| Column | Meaning |
|---|---|
| `d_centroid` | distance between the before centroid and the after centroid. This is the main measure. |
| `d_centroid_k` | same, but with 2 papers drawn per window, averaged over 20 draws. Use this when comparing groups that differ in productivity (impact deciles in particular). The centroid distance shrinks as the number of papers grows, because there is less noise. |
| `d_max` | largest distance between any before paper and any after paper. It grows with the number of papers. |
| `d_max_k` | the version of `d_max` controlled for productivity, with 2 papers per window. |
| `d_mean_pair` | mean distance over all before × after pairs |

**Baselines**

| Column | Meaning |
|---|---|
| `d_centroid_prev` | placebo: the same measure one step earlier |
| `d_centroid_shuffled` | before centroid compared with a random other author's after centroid. This is the level for unrelated research. |
| `d_field` | how far the discipline's own centroid moved between the two windows |

**Field movement**

| Column | Meaning |
|---|---|
| `home_share_before`, `home_share_after` | share of the author's papers tagged with their home discipline, before and after |
| `top_field_after` | discipline with the largest share in the after window |
| `nearest_before`, `nearest_after` | discipline whose centroid (same years) is closest to the window's centroid |

**Impact**

| Column | Meaning |
|---|---|
| `cites_to_t` | citations received up to `t` by papers published up to `t` |
| `impact_q` | decile of `cites_to_t` within cohort × a |

**Interdisciplinarity**

| Column | Meaning |
|---|---|
| `home_aff_{prev,before,after,next}` | similarity to the home field's centroid minus similarity to the closest other field, for the windows [t−5, t−3], [t−2, t], [t+1, t+3] and [t+4, t+6]. Above 0: closer to home; below 0: closer to another field. |
| `gap_before`, `gap_after` | similarity gap between the two nearest fields. Small means the window sits between fields. |
| `second_before`, `second_after` | the second-nearest field |
| `field_div_before`, `field_div_after` | Blau diversity of the papers' discipline tags in the window |
| `nearest_next`, `n_next` | nearest field and number of papers in the window after "after", used to check whether a move persists |

**Types** (step 6; thresholds within discipline × cohort × a, `TYPE_Q` = 10 %)

| Type | Definition |
|---|---|
| migrant | in the top 10% for movement toward another field (`toward_other = home_aff_before − home_aff_after`) and ends closer to another field |
| integrator | in the 10% closest to the border between home and another field after t |
| explorer | in the 10% broadest (`spread_after`) while still closest to home |
| stayer | everyone else |

Step 6 also adds three flags:

| Flag | Meaning |
|---|---|
| `crossed` | closer to home before t and closer to another field after t, with no quantile involved |
| `persistent` | a migrant who is still closer to another field in the next window |
| `beyond_own_pace` | the move toward another field is larger than the author's own move one window earlier |

### Files in `results/<DISC>/`

`impact_q = 0` and `first_year = 0` mean the row is pooled over all deciles or all cohorts.

| File | Contents |
|---|---|
| `retention.csv` | authors in the roster and authors with valid windows, per cohort × a |
| `hist.csv`, `hist_pooled.csv` | histogram counts, bin width 0.005 |
| `quantiles.csv` | n, mean, and the 10/25/50/75/90 % quantiles |
| `compare_ages.csv` | pairs of career ages within each cohort: Wasserstein distance and KS test |
| `compare_cohorts.csv` | pairs of cohorts at the same career age, same statistics |
| `compare_impact.csv` | each impact decile against the lowest, same statistics |
| `crossing.csv`, `destinations.csv` | share of authors whose after window lies nearest another discipline, and which discipline |
| `regression.txt` | regressions of `d_centroid` on age, cohort, decile, log number of papers and field drift: OLS (SE clustered by author) and median |
| `drift.parquet` | the full author × a table |
| `typology.parquet`, `typology_shares.csv` | type of each author × a, and the share of each type per cohort × a × impact decile |
| `typology_profiles.csv` | the average profile of each type: papers, citations, breadth, tag shares. Use this to check that the types are meaningful. |
| `interdisc_quantiles.csv` | quantiles of `toward_other`, `home_aff_after`, `gap_after` and `field_div_after` |

## Running

```bash
cd /N/slate/gpanayio/scisci-drift
bash slurm/setup_env.sh                       # once
bash slurm/submit_all.sh                      # CS: 1 + 1b → 2 → 3 → 4 → 5
```

Variants:

```bash
DISCS="Math Physics" FROM=2 bash slurm/submit_all.sh   # more disciplines, reusing steps 1/1b
SKIP_WORKS=1 bash slurm/submit_all.sh                  # skip step 3
CAREER_AGES="3 6 9 12" FROM=4 bash slurm/submit_all.sh # new ages, reusing the sample
```

- `SKIP_WORKS=1` saves a day, but drops the true-first-year check, and impact then uses all citations.
- Any setting in `config.py` can be overridden the same way (`N_PER_COHORT`, `MIN_PAPERS_WINDOW`, `COHORT_MIN`, …).

All other disciplines (steps 2–5, one parallel chain per discipline):

```bash
bash slurm/submit_other_disciplines.sh            # Math Physics Biology Sociology Economics Linguistics
```

Cross-discipline comparison, run locally on the downloaded `results/`:

```bash
python compare_disciplines.py results --metric d_centroid_k --age 8
```

This tests every pair of disciplines at each career age, with Holm-adjusted KS p-values. It also produces the home → destination transition table and the impact gradient per discipline, with tables and figures D1–D5 in `figures/disciplines/`.

One large figure per question with all disciplines side by side (a 4 × 2 grid, with the legend in the last panel):

```bash
python plot_questions.py results --metric d_centroid_k     # Q1–Q5 in figures/questions/
```

Plotting locally after downloading `results/`:

```bash
python plot_drift.py results --disc CS --metric d_centroid
python plot_drift.py results --disc CS --metric d_centroid_k
```

Smoke test on synthetic data:

```bash
python make_toy_data.py /tmp/toy/src
SRC_DIR=/tmp/toy/src WORKS_FILE=/tmp/toy/src/works.tsv OUT_DIR=/tmp/toy/out RESULTS_DIR=/tmp/toy/results N_PER_COHORT=150 \
  bash -c 'for s in 01_careers 01b_field_centroids 02_sample 03_works_pass 04_drift 05_summarize; do python $s.py; done'
```

## Caveats

- **The papers cover only the seven disciplines.** `papers.tsv` and the embeddings hold only CS, Math, Physics, Biology, Sociology, Economics and Linguistics. A CS author who moves into medicine or chemistry shows up as having fewer papers, not as having moved.
- **Survivor bias.** Both windows need ≥2 papers, so authors who publish little or leave research drop out. Check `retention.csv` before comparing career ages.
- **Cohorts start in 1995.** Earlier cohorts are left-censored, because `papers.tsv` starts in 1990.
