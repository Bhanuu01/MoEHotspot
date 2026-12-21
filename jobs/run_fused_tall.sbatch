#!/bin/bash
# Section 104: fused kernel for tall decode calls (33-128 tokens): tile-parallel grid and
# tuned tall launch settings. Gates before timing; old path (grouped for 33-128) side by side.
#SBATCH --job-name=moe-fused-tall
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --output=logs/fused_tall_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
nvidia-smi --query-gpu=name,memory.total --format=csv
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
# The new kernel code was staged while an earlier job was still importing the old file.
cp staged/moe_fixed_triton_baseline.py experiments/moe_fixed_triton_baseline.py

echo "### Step 1: tune tall settings (exact candidates only)"
python experiments/moe_fused_tall_tune.py --tokens 40,48,64,96,128 \
  --output-csv "logs/fused_tall_tune_${J}.csv" --env-out "logs/fused_tall_best_${J}.env" || exit 1
source "logs/fused_tall_best_${J}.env"
cat "logs/fused_tall_best_${J}.env"

echo "### Gate 1: bitwise, fused vs grouped-small, 1-128 tokens"
python experiments/moe_fused_check.py --tokens 1,2,4,8,16,24,32,33,40,48,64,80,96,112,128 | tee "logs/fused_tall_check_${J}.log"
grep -q "for all cases: True" "logs/fused_tall_check_${J}.log" || { echo "GATE 1 FAILED"; exit 1; }

echo "### Gate 2: route-locked replay, adaptive-mix-fused threshold 128 at batch 32/48/64/96/128"
# stock generate() switches decode to batched_mm, which OOMs from batch 96 (job 26393975)
for spec in "32,48,64 " "96,128 --keep-grouped-mm-decode"; do
  set -- $spec
  python experiments/mixtral_triton_generation_benchmark.py ${2:-} \
    --execution adaptive-mix-fused --adaptive-threshold 128 \
    --packing padded-vectorized --block-m 32 --block-n 128 --block-k 64 --num-warps 4 \
    --batch-sizes "$1" --prompt-length 128 --new-tokens 8 --repeats 1 \
    --time-on-route-variation --output-csv "logs/fused_tall_validate_b${1//,/-}_${J}.csv"
done | tee "logs/fused_tall_validate_${J}.log"
passes=$(grep -c "exact BF16-boundary outputs=256/256" "logs/fused_tall_validate_${J}.log")
echo "Exactness gate: ${passes}/5 batches passed"
[ "$passes" -eq 5 ] || { echo "GATE 2 FAILED"; exit 1; }

echo "### Step 4: per-layer, 5 captures: stock / old (ours = adaptive-mix thr16: grouped above 16) / new fused thr128 / vLLM"
CAP=/scratch/$USER/moehotspot/fused_tall_capture_${J}.pt
python experiments/moe_layer_capture_bench.py --batch-sizes 32,48,64,96,128 --threshold 16 \
  --fused-execution adaptive-mix-fused --fused-threshold 128 --captures 5 --save "$CAP" || exit 1
deactivate
source venv_vllm/bin/activate
TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm python experiments/moe_layer_vllm_bench.py --load "$CAP" --captures 5
deactivate
rm -f "$CAP"
source venv/bin/activate

echo "### Step 5: end to end, old (fused <=32, grouped 33-128) vs new (fused <=128), 3 processes"
IMPLS=stock-default,stock-grouped_mm+graph,hybrid@adaptive-mix-fused/32+graph,hybrid@adaptive-mix-fused/128+graph
for R in 1 2 3; do
  echo "### Process repeat $R"
  python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" --hybrid-max-rows 128 \
    --batch-sizes 32,48,64,96,128 --prompt-length 128 --new-tokens 64 --repeats 3 \
    --output-csv "logs/fused_tall_e2e_r${R}_${J}.csv" || true
done
