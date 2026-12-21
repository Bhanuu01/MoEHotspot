#!/bin/bash
# Section 96: decode batches 32/64/128. Fused path extended to 128 tokens (taller tiles).
#SBATCH --job-name=moe-bigbatch
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/bigbatch_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
nvidia-smi --query-gpu=name,memory.total --format=csv
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
[ -f logs/fused_best.env ] && source logs/fused_best.env
echo "Fused configs: ${MOE_FUSED_GATE_UP_CONFIG:-default} / ${MOE_FUSED_DOWN_CONFIG:-default}"

echo "### Step 1: synthetic bitwise check and timing, 16-128 tokens (fused vs grouped-small; time vs grouped)"
python experiments/moe_fused_check.py --tokens 16,24,32,48,64,96,128 | tee "logs/bigbatch_check_${J}.log"
grep -q "for all cases: True" "logs/bigbatch_check_${J}.log" || { echo "GATE 1 FAILED"; exit 1; }

echo "### Step 2: route-locked replay, adaptive-mix-fused threshold 128 at batch 32/64/128"
# Batch 128: stock generate() switches decode experts to batched_mm, which gathers one
# weight copy per route (56 GiB at 256 routes) and runs out of memory, so the b128 stock
# reference keeps grouped_mm for decode (--keep-grouped-mm-decode).
for spec in "32,64 128 " "128 128 --keep-grouped-mm-decode"; do
  set -- $spec
  python experiments/mixtral_triton_generation_benchmark.py ${3:-} \
    --execution adaptive-mix-fused --adaptive-threshold 128 \
    --packing padded-vectorized --block-m 32 --block-n 128 --block-k 64 --num-warps 4 \
    --batch-sizes "$1" --prompt-length "$2" --new-tokens 8 --repeats 1 \
    --time-on-route-variation --output-csv "logs/bigbatch_validate_b${1//,/-}_${J}.csv"
done | tee "logs/bigbatch_validate_${J}.log"
passes=$(grep -c "exact BF16-boundary outputs=256/256" "logs/bigbatch_validate_${J}.log")
echo "Exactness gate: ${passes}/3 batches passed"
[ "$passes" -eq 3 ] || { echo "GATE 2 FAILED"; exit 1; }

echo "### Step 3: per-layer stock / ours (adaptive-mix thr16) / fused (adaptive-mix-fused thr128) / vLLM, batch 1-128"
CAP=/scratch/$USER/moehotspot/bigbatch_capture_${J}.pt
python experiments/moe_layer_capture_bench.py --batch-sizes 1,2,4,8,16,32,64,128 --threshold 16 \
  --fused-execution adaptive-mix-fused --fused-threshold 128 --save "$CAP" || exit 1
deactivate
source venv_vllm/bin/activate
TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm python experiments/moe_layer_vllm_bench.py --load "$CAP"
deactivate
rm -f "$CAP"
source venv/bin/activate
[ -f logs/fused_best.env ] && source logs/fused_best.env

echo "### Step 4: end-to-end CUDA-graph decode at batch 32/64/128 (hybrid rows <=128 go to Triton)"
IMPLS=stock-default,stock-grouped_mm+graph,hybrid@adaptive-mix/16+graph,hybrid@adaptive-mix-fused/32+graph,hybrid@adaptive-mix-fused/128+graph
python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" --hybrid-max-rows 128 \
  --batch-sizes 32,64,128 --prompt-length 128 --new-tokens 64 --repeats 5 \
  --output-csv "logs/bigbatch_e2e_${J}.csv"
