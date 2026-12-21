#!/bin/bash
# Report numbers, part 1: gates, quality check, and the per-layer stock / ours /
# fused / vLLM comparison with 5 independent CUDA-graph captures per measurement.
#SBATCH --job-name=moe-report-layer
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/report_layer_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
nvidia-smi --query-gpu=name,memory.total --format=csv
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
env | grep '^MOE_' | sort

echo "### Gate 1: synthetic bitwise check"
python experiments/moe_fused_check.py | tee "logs/report_check_${J}.log"
grep -q "for all cases: True" "logs/report_check_${J}.log" || { echo "GATE 1 FAILED"; exit 1; }
echo "### Gate 2: route-locked replay, adaptive-mix-fused"
python experiments/mixtral_triton_generation_benchmark.py \
  --execution adaptive-mix-fused --adaptive-threshold 16 \
  --packing padded-vectorized --block-m 32 --block-n 128 --block-k 64 --num-warps 4 \
  --batch-sizes 1,2,4,8,16 --prompt-length 128 --new-tokens 8 --repeats 1 \
  --time-on-route-variation --output-csv "logs/report_validate_${J}.csv" | tee "logs/report_validate_${J}.log"
passes=$(grep -c "exact BF16-boundary outputs=256/256" "logs/report_validate_${J}.log")
echo "Exactness gate: ${passes}/5 batches passed"
[ "$passes" -eq 5 ] || { echo "GATE 2 FAILED"; exit 1; }

echo "### Quality: teacher-forced, adaptive-mix-fused"
for B in 1 4 16; do
  echo "### quality adaptive-mix-fused/16, batch $B"
  python experiments/mixtral_decode_quality_check.py --execution adaptive-mix-fused --adaptive-threshold 16 --batch-size $B
done

echo "### Per-layer comparison, 5 independent captures each"
CAP=/scratch/$USER/moehotspot/report_capture_${J}.pt
python experiments/moe_layer_capture_bench.py --batch-sizes 1,2,4,8,16 --fused-execution adaptive-mix-fused \
  --captures 5 --save "$CAP" || exit 1
deactivate
source venv_vllm/bin/activate
python -c "import vllm, torch, triton; print('VERSIONS vllm', vllm.__version__, 'torch', torch.__version__, 'triton', triton.__version__)"
TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm python experiments/moe_layer_vllm_bench.py --load "$CAP" --captures 5
deactivate
rm -f "$CAP"
