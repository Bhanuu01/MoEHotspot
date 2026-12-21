#!/bin/bash
# Section 96 addition: per-layer path timing up to 2048 rows per MoE call
# (synthetic Mixtral shapes, no full model), bitwise check of our paths, and vLLM
# fused_experts on the same inputs.
#SBATCH --job-name=moe-rows
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/rows_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
CALLS=/scratch/$USER/moehotspot/rows_calls_${J}.pt
python experiments/moe_path_timing.py --mode decode \
  --tokens 1,2,4,8,16,32,64,128,256,512,1024,2048 \
  --output-csv "logs/rows_${J}.csv" --save-calls "$CALLS" || exit 1
deactivate
source venv_vllm/bin/activate
TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm python experiments/moe_layer_vllm_bench.py --load "$CALLS"
deactivate
rm -f "$CALLS"
