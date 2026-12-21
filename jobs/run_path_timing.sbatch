#!/bin/bash
# Sections 97-98: per-path layer timing for the cost model, and the large-M
# (prefill) tile sweep of the grouped Triton kernel vs stock grouped_mm.
#SBATCH --job-name=moe-paths
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/paths_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
nvidia-smi --query-gpu=name,memory.total --format=csv
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
[ -f logs/fused_best.env ] && source logs/fused_best.env
env | grep '^MOE_' | sort
echo "### Decode paths (cost model data)"
python experiments/moe_path_timing.py --mode decode --output-csv "logs/paths_decode_${J}.csv"
echo "### Prefill tile sweep"
python experiments/moe_path_timing.py --mode prefill --output-csv "logs/paths_prefill_${J}.csv"
