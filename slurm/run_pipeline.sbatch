#!/bin/bash
# Example Slurm job for the full analysis. Adjust partition, account and paths
# to your cluster. Run write_config.py and fetch_resources.py beforehand on a
# node with internet access.
#SBATCH --job-name=infoflow
#SBATCH --partition=defq
#SBATCH -N 1
#SBATCH -n 64
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail

REPO_DIR=${REPO_DIR:-$HOME/metabolic-information-flow}
WORK_DIR=${WORK_DIR:-$HOME/infoflow_work}
ENV_NAME=${ENV_NAME:-infoflow}

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd "$REPO_DIR"
python run_pipeline.py --config "$WORK_DIR/config.json" --preflight
python run_pipeline.py --config "$WORK_DIR/config.json" --threads "$SLURM_NTASKS"
