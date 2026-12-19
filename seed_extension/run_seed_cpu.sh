#!/bin/bash
#SBATCH --job-name=tomato_seed
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/seed_%j.log

set -euo pipefail

SEED="${1:?Provide seed 43 or 44}"

case "$SEED" in
    43|44) ;;
    *) echo "Invalid seed"; exit 1 ;;
esac

export PATH="$HOME/tomato_env/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/tomato_env/lib:${LD_LIBRARY_PATH:-}"

export CUDA_VISIBLE_DEVICES=""
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TF_NUM_INTRAOP_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TF_NUM_INTEROP_THREADS=2

cd "$HOME/Tomato_Research"

echo "Starting seed $SEED"
echo "CPU node: $(hostname)"
echo "GPU disabled"

exec "$HOME/tomato_env/bin/python" -u \
"seed_extension/train_seed${SEED}.py"
