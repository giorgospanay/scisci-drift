"""
Configuration for the topic-drift pipeline.

Question: how far does an author's research move between the 3 years up to career
age a (inclusive) and the 3 years after it, and how does that depend on career
age, cohort (year of first publication), discipline and impact?

Inputs are reused read-only from the scisci-temporal run (papers.tsv, paper_cites.npz,
the collected SPECTER2 array) and the raw OpenAlex works TSV. Everything this
pipeline writes goes to its own folders.

Every setting below can be overridden by an environment variable of the same name,
e.g.  DISC=Math sbatch slurm/02-sample.sh
"""
import os
from pathlib import Path


def _env(name, default, cast=str):
    v = os.environ.get(name)
    return cast(default if v is None else v)


def _ints(s):
    return [int(x) for x in str(s).replace(",", " ").split()]


# ── WHICH DISCIPLINE ───────────────────────────────────────────────────────────
DISC = _env("DISC", "CS")          # one of the labels in DISCIPLINES below

# ── PATHS ──────────────────────────────────────────────────────────────────────
BASE = Path(_env("BASE", "/N/slate/gpanayio/scisci-drift"))           # code, logs, results
OUT_ROOT = Path(_env("OUT_DIR", "/N/scratch/gpanayio/scisci-drift"))   # big intermediates
RESULTS_ROOT = Path(_env("RESULTS_DIR", str(BASE / "results")))
OUT_DIR = OUT_ROOT / DISC                 # per-discipline intermediates
RESULTS_DIR = RESULTS_ROOT / DISC         # per-discipline CSVs to download

# read-only inputs from the earlier pipeline
SRC = Path(_env("SRC_DIR", "/N/scratch/gpanayio/scisci-temporal"))
PAPERS_TSV = Path(_env("PAPERS_TSV", str(SRC / "papers.tsv")))
CITES_NPZ = Path(_env("CITES_NPZ", str(SRC / "paper_cites.npz")))
EMB_NPY = Path(_env("EMB_NPY", str(SRC / "embeddings_needed.npy")))
EMB_IDS = Path(_env("EMB_IDS", str(SRC / "embeddings_needed_ids.npy")))
WORKS_FILE = _env("WORKS_FILE",
                  "/N/scratch/gpanayio/openalex-pre/"
                  "works_core+basic+authorship+ids+funding+concepts+references+mesh.tsv")

# shared across disciplines (computed once)
CAREERS = OUT_ROOT / "careers.parquet"
FIELD_CENTROIDS = OUT_ROOT / "field_centroids.npz"

# ── LAYOUTS ────────────────────────────────────────────────────────────────────
# papers.tsv (written by scisci-temporal step 0)
COL_PAPER, COL_YEAR_T, COL_AUTHORS_T, COL_FIELDS_T = "paper_id", "year", "author_ids", "fields"
LIST_SEP = ";"
CHUNKSIZE = _env("CHUNKSIZE", 2_000_000, int)
# raw works TSV (0-based columns, same as scisci-temporal)
COL_ID, COL_YEAR, COL_AUTHORS, COL_REFS = 0, 3, 11, 23
DISCIPLINES = ["CS", "Math", "Physics", "Biology", "Sociology", "Economics", "Linguistics"]
YEAR_MIN, YEAR_MAX = 1990, 2022           # years covered by papers.tsv

# ── CAREERS AND COHORTS ────────────────────────────────────────────────────────
HOME_YEARS = 3              # home discipline = majority field of papers in the first 3 career years
COHORT_MIN = _env("COHORT_MIN", 1995, int)   # cohorts before 1995 are left-censored by YEAR_MIN
COHORT_MAX = _env("COHORT_MAX", 2017, int)   # last cohort with at least one valid t (t+3 <= 2022)
MIN_PAPERS_TOTAL = _env("MIN_PAPERS_TOTAL", 3, int)   # floor for entering the sampling pool
N_PER_COHORT = _env("N_PER_COHORT", 10_000, int)
OVERSAMPLE = 1.5            # draw extra so the true-first-year check can drop some
TRUE_FIRST_YEAR = _env("TRUE_FIRST_YEAR", 1, int)     # 1: drop authors with an earlier work anywhere in OpenAlex
SEED = 42

# ── WINDOWS ────────────────────────────────────────────────────────────────────
# t = first_year + a.  before = [t-W+1, t] (includes t),  after = [t+1, t+W]
WINDOW = 3
CAREER_AGES = _env("CAREER_AGES", "2 5 8 12 16 20", _ints)
MIN_PAPERS_WINDOW = _env("MIN_PAPERS_WINDOW", 2, int)  # per window

# ── DISTANCES ──────────────────────────────────────────────────────────────────
# all distances are cosine distances (1 - cos) between L2-normalised SPECTER2 vectors
MAXK = 2                    # d_centroid_k / d_max_k: k papers drawn per window
MAXK_DRAWS = 20             # averaged over this many draws (controls for productivity)

# ── IMPACT ─────────────────────────────────────────────────────────────────────
# "by_t"  : citations received up to year t by the author's papers published up to t
#           (needs the works pass, step 03)
# "total" : all citations (paper_cites.npz) to the author's papers published up to t
IMPACT = _env("IMPACT", "by_t")
N_QUANTILES = _env("N_QUANTILES", 10, int)   # deciles within cohort x a

# ── INTERDISCIPLINARY TYPES (step 6) ─────────────────────────────────────────────
TYPE_Q = _env("TYPE_Q", 0.10, float)   # top / bottom share within discipline x cohort x age

# ── SUMMARIES ──────────────────────────────────────────────────────────────────
HIST_BINS = 400
HIST_MAX = 2.0              # cosine distance range; bins of 0.005
METRICS = ["d_centroid", "d_centroid_k", "d_max", "d_max_k", "d_mean_pair"]
