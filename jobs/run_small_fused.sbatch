#!/bin/bash
# Section 105: fuse SwiGLU + combine into the per-route (1-2 token) decode path
# (small-tc-fused). Gates before timing; old path (small-tc + separate ops) side by side.
#SBATCH --job-name=moe-small-fused
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/small_fused_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
nvidia-smi --query-gpu=name,memory.total --format=csv
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
cp staged/moe_fixed_triton_baseline.py experiments/moe_fixed_triton_baseline.py

echo "### Step 1 + gate 1: bitwise vs small-tc at 1-2 tokens (20 random route draws each), tune configs"
python experiments/moe_small_fused_tune.py --tokens 1,2 --trials 20 \
  --output-csv "logs/small_fused_tune_${J}.csv" --env-out "logs/small_fused_best_${J}.env" | tee "logs/small_fused_tune_${J}.log"
grep -q "^BEST exact" "logs/small_fused_tune_${J}.log" || { echo "GATE 1 FAILED"; exit 1; }
source "logs/small_fused_best_${J}.env"
cat "logs/small_fused_best_${J}.env"

echo "### Gate 2: route-locked replay, adaptive-all-fused at batch 1 and 2"
python experiments/mixtral_triton_generation_benchmark.py \
  --execution adaptive-all-fused --adaptive-threshold 32 \
  --packing padded-vectorized --block-m 32 --block-n 128 --block-k 64 --num-warps 4 \
  --batch-sizes 1,2 --prompt-length 128 --new-tokens 8 --repeats 1 \
  --time-on-route-variation --output-csv "logs/small_fused_validate_${J}.csv" | tee "logs/small_fused_validate_${J}.log"
passes=$(grep -c "exact BF16-boundary outputs=256/256" "logs/small_fused_validate_${J}.log")
echo "Exactness gate: ${passes}/2 batches passed"
[ "$passes" -eq 2 ] || { echo "GATE 2 FAILED"; exit 1; }

echo "### Step 3: per-layer, 5 captures: stock / old (small-tc) / new (small-tc-fused) / vLLM"
CAP=/scratch/$USER/moehotspot/small_fused_capture_${J}.pt
python experiments/moe_layer_capture_bench.py --batch-sizes 1,2 --threshold 16 \
  --fused-execution adaptive-all-fused --fused-threshold 32 --captures 5 --save "$CAP" || exit 1
deactivate
source venv_vllm/bin/activate
TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm python experiments/moe_layer_vllm_bench.py --load "$CAP" --captures 5
deactivate
rm -f "$CAP"
source venv/bin/activate

echo "### Step 4: end to end, old vs new at batch 1-2, prompts 128/512/2048, 3 processes"
IMPLS=stock-default,stock-grouped_mm+graph,hybrid@adaptive-mix-fused/32+graph,hybrid@adaptive-all-fused/32+graph
for R in 1 2 3; do
  for P in 128 512 2048; do
    echo "### Process repeat $R prompt $P"
    python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" --hybrid-max-rows 128 \
      --batch-sizes 1,2 --prompt-length $P --new-tokens 64 --repeats 3 \
      --output-csv "logs/small_fused_e2e_p${P}_r${R}_${J}.csv" || true
  done
done
