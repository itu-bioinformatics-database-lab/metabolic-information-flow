#!/bin/bash
# All analyses on one node. Set partition, account and paths for your cluster.
# Download the public data first, on a node with internet access (see README, "Running on the study data").
#SBATCH --job-name=infoflow
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --time=24:00:00
#SBATCH --output=infoflow-%j.out

set -euo pipefail
REPO=${REPO:-$HOME/metabolic-information-flow}
WORK=${WORK:-$HOME/infoflow_work}

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate infoflow
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd "$REPO"
python run_pipeline.py --config "$WORK/config.json" --threads "$SLURM_NTASKS"
python run_reactions.py --config "$WORK/reactions.json" --stage all
python run_variability.py --config "$WORK/reactions.json" --stage all
python run_enlarged_rosmap.py --config "$WORK/enlarged_rosmap.json"
python summarize.py --config "$WORK/reactions.json"
