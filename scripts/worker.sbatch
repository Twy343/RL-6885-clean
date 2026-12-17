#!/bin/bash
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --job-name=replay-check
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
module load anaconda/2023.09
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ $# == 0 ]]; then
    exec python -u scripts/check.py --figures
fi
: "${REPLAY_STAGE:?set an output directory}"
exec python -u "src/report_$1.py" "$2"
