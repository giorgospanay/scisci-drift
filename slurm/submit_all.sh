#!/bin/bash
# Submit the pipeline as a dependency chain. Run from /N/slate/gpanayio/scisci-drift.
#
#   bash slurm/submit_all.sh                      # CS (default)
#   DISCS="CS Math Physics" bash slurm/submit_all.sh
#   SKIP_WORKS=1 bash slurm/submit_all.sh         # skip step 3 (no true-first-year check,
#                                                 # impact = all citations instead of up to t)
#   FROM=4 bash slurm/submit_all.sh               # start at step 4 (e.g. after changing CAREER_AGES)
#   FROM=6 bash slurm/submit_all.sh               # only the interdisciplinary types (e.g. new TYPE_Q)
#
# Steps 1 and 1b are shared by all disciplines and skip themselves if their output exists.
# Any config setting can be passed the same way, e.g. N_PER_COHORT=5000 bash slurm/submit_all.sh
set -e
cd /N/slate/gpanayio/scisci-drift
mkdir -p logs
DISCS=${DISCS:-CS}
FROM=${FROM:-1}

sub() { # dependency-list script  -> job id
  local dep=$1; shift
  local d=""; [ -n "$dep" ] && d="--dependency=afterok:$dep"
  sbatch --parsable $d "$@"
}

J1=""; J1B=""
if [ "$FROM" -le 1 ]; then
  J1=$(sub "" slurm/01-careers.sh)
  J1B=$(sub "" slurm/01b-field-centroids.sh)
  echo "careers: $J1   field centroids: $J1B"
fi

for D in $DISCS; do
  E="--export=ALL,DISC=$D"
  J2=""; J3=""; J4=""
  [ "$FROM" -le 2 ] && J2=$(sub "$J1" $E -J sample-$D slurm/02-sample.sh)
  if [ "$FROM" -le 3 ] && [ -z "${SKIP_WORKS:-}" ]; then
    J3=$(sub "$J2" $E -J works-pass-$D slurm/03-works-pass.sh)
  fi
  DEP4=$(echo "$J1B $J2 $J3" | xargs | tr ' ' ':')
  [ "$FROM" -le 4 ] && J4=$(sub "$DEP4" $E -J drift-$D slurm/04-drift.sh)
  J5=""
  [ "$FROM" -le 5 ] && J5=$(sub "$J4" $E -J summarize-$D slurm/05-summarize.sh)
  J6=$(sub "$J4" $E -J typology-$D slurm/06-typology.sh)
  echo "$D: sample=$J2 works-pass=$J3 drift=$J4 summarize=$J5 typology=$J6"
done
