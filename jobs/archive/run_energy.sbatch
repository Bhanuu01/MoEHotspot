#!/bin/bash
# Energy per generated token: decode-phase GPU power sampled with nvidia-smi every 20 ms
# (trimmed to the middle 80% of each decode), stock / stock+graph / ours.
# 3 independent processes x 3 timed generations each, 256 new tokens for a long steady state.
#SBATCH --job-name=moe-energy
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/energy_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv
J=${SLURM_JOB_ID}
if nvidia-smi --query-gpu=power.draw.instant --format=csv,noheader,nounits >/dev/null 2>&1; then
  export MOE_POWER_FIELD=power.draw.instant
else
  export MOE_POWER_FIELD=power.draw
fi
echo "Power field: $MOE_POWER_FIELD"
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
IMPLS=stock-default,stock-grouped_mm+graph,hybrid@adaptive-mix-fused/16+graph
for R in 1 2 3; do
  echo "### Process repeat $R"
  python experiments/mixtral_cuda_graph_decode_benchmark.py --energy --implementations "$IMPLS" \
    --batch-sizes 1,4,16 --prompt-length 128 --new-tokens 256 --repeats 3 \
    --output-csv "logs/energy_p128_r${R}_${J}.csv" || true
  python experiments/mixtral_cuda_graph_decode_benchmark.py --energy --implementations "$IMPLS" \
    --batch-sizes 8 --prompt-length 512 --new-tokens 256 --repeats 3 \
    --output-csv "logs/energy_p512_r${R}_${J}.csv" || true
done
