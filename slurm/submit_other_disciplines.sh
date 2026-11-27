#!/bin/bash
# Run steps 2-5 for every discipline except CS (steps 1 and 1b are shared and already done).
# Each discipline is its own dependency chain, so they run in parallel and one failure
# does not stop the others. Results land in results/<DISC>/.
#
#   bash slurm/submit_other_disciplines.sh
#   DISCS="Math Physics" bash slurm/submit_other_disciplines.sh     # a subset
cd /N/slate/gpanayio/scisci-drift
DISCS=${DISCS:-"Math Physics Biology Sociology Economics Linguistics"} FROM=2 bash slurm/submit_all.sh
