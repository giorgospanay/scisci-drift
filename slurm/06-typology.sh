#!/bin/bash

#SBATCH -J typology
#SBATCH -o logs/%x_%j.txt
#SBATCH -e logs/%x_%j.err
#SBATCH --chdir=/N/slate/gpanayio/scisci-drift
#SBATCH -p general
#SBATCH --mail-type=ALL
#SBATCH --mail-user=gpanayio@iu.edu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=0-04:00:00
#SBATCH -A r02320

module load python/3.12.4
set -eo pipefail          # a failing step fails the job, so later steps do not start
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
DISC=${DISC:-CS}; export DISC

echo "===== [6 interdisciplinary types] discipline $DISC: started $(date) ====="
python -u 06_typology.py
echo "===== [6 interdisciplinary types] finished $(date) ====="
