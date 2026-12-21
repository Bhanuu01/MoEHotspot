#!/bin/bash
# Section 93: fused decode MoE (route sort, gate+up+SwiGLU, down+combine).
# Gates: bitwise vs unfused, then route-locked replay 256/256; only then timing.
#SBATCH --job-name=moe-fused
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --output=logs/fused_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
export TRITON_DEFAULT_FP_FUSION=1
nvidia-smi --query-gpu=name,memory.total --format=csv
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache

echo "### Step 1: synthetic bitwise check, fused vs grouped-small"
python experiments/moe_fused_check.py | tee "logs/fused_check_${J}.log"
grep -q "for all cases: True" "logs/fused_check_${J}.log" || { echo "GATE 1 FAILED"; exit 1; }

echo "### Step 2: route-locked replay, adaptive-fused (must be 256/256 at every batch)"
python experiments/mixtral_triton_generation_benchmark.py \
  --execution adaptive-fused --adaptive-threshold 16 \
  --packing padded-vectorized --block-m 32 --block-n 128 --block-k 64 --num-warps 4 \
  --batch-sizes 1,2,4,16 --prompt-length 128 --new-tokens 8 --repeats 1 \
  --time-on-route-variation --output-csv "logs/fused_validate_${J}.csv" | tee "logs/fused_validate_${J}.log"
passes=$(grep -c "exact BF16-boundary outputs=256/256" "logs/fused_validate_${J}.log")
echo "Exactness gate: ${passes}/4 batches passed"
[ "$passes" -eq 4 ] || { echo "GATE 2 FAILED"; exit 1; }

echo "### Step 3: per-layer stock / ours / fused / vLLM on captured calls"
CAP=/scratch/$USER/moehotspot/moe_layer_capture_${J}.pt
python experiments/moe_layer_capture_bench.py --save "$CAP" || exit 1
deactivate
source venv_vllm/bin/activate
TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm python experiments/moe_layer_vllm_bench.py --load "$CAP"
deactivate
rm -f "$CAP"
source venv/bin/activate

echo "### Step 4: end-to-end CUDA-graph benchmark"
IMPLS=stock-default,stock-grouped_mm+graph,hybrid@adaptive-mix/16+graph,hybrid@adaptive-fused/16+graph
python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
  --batch-sizes 1,4,16 --prompt-length 128 --new-tokens 64 --repeats 5 \
  --output-csv "logs/fused_p128_${J}.csv"
python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
  --batch-sizes 8 --prompt-length 512 --new-tokens 64 --repeats 5 \
  --output-csv "logs/fused_p512_${J}.csv"
