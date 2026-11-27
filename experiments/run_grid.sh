#!/bin/bash
#SBATCH --job-name=eqp
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --array=1-60

# Usage: sbatch --array=1-$(wc -l < FILE) experiments/run_grid.sh FILE
# Each array task runs one line of the command file. 

set -euo pipefail
CMD_FILE=${1:?usage: sbatch experiments/run_grid.sh <command file>}

export EQP_OUT=${EQP_OUT:-results}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate equivariant-plasticity

CMD=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$CMD_FILE")
echo "[$SLURM_ARRAY_TASK_ID] $CMD"
bash -c "$CMD"