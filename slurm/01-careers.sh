#!/bin/bash

#SBATCH -J careers
#SBATCH -o logs/%x_%j.txt
#SBATCH -e logs/%x_%j.err
#SBATCH --chdir=/N/slate/gpanayio/scisci-drift
#SBATCH -p general
#SBATCH --mail-type=ALL
#SBATCH --mail-user=gpanayio@iu.edu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --time=0-12:00:00
#SBATCH -A r02320

module load python/3.12.4
set -eo pipefail          # a failing step fails the job, so later steps do not start
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
DISC=${DISC:-CS}; export DISC

echo "===== [1 careers (all disciplines)] discipline $DISC: started $(date) ====="
python -u 01_careers.py
echo "===== [1 careers (all disciplines)] finished $(date) ====="
