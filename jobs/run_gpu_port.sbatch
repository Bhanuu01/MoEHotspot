#!/bin/bash
# Section 97: rerun on another GPU type. Submit with the GPU as the constraint, e.g.
#   sbatch --constraint=b200 run_gpu_port.sbatch
#   sbatch --constraint=rtx6000 run_gpu_port.sbatch
# Steps: re-sweep decode launch configs on this GPU, exactness gates, quality check,
# evaluation matrix, per-layer stock / ours / fused / vLLM on captured calls.
#SBATCH --job-name=moe-port
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --output=logs/port_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_${J}
python -c "import torch; print('device', torch.cuda.get_device_name(0), 'capability', torch.cuda.get_device_capability(0))"

echo "### Step 1: launch-config sweeps on this GPU (only bit-exact configs qualify)"
python experiments/moe_small_m_tune.py --output-csv "logs/port_small_m_${J}.csv" > "logs/port_small_m_${J}.log" 2>&1 || { tail -20 "logs/port_small_m_${J}.log"; echo "SWEEP FAILED"; exit 1; }
python experiments/moe_fused_tune.py --output-csv "logs/port_fused_tune_${J}.csv" | tee "logs/port_fused_tune_${J}.log" || { echo "SWEEP FAILED"; exit 1; }
python experiments/pick_launch_configs.py "logs/port_small_m_${J}.csv" "logs/port_fused_tune_${J}.csv" | tee "logs/port_configs_${J}.env"
source "logs/port_configs_${J}.env"
env | grep '^MOE_' | sort

echo "### Step 2: gates (synthetic bitwise, then route-locked replay 256/256)"
python experiments/moe_fused_check.py | tee "logs/port_check_${J}.log"
grep -q "for all cases: True" "logs/port_check_${J}.log" || { echo "GATE 1 FAILED"; exit 1; }
python experiments/mixtral_triton_generation_benchmark.py \
  --execution adaptive-mix-fused --adaptive-threshold 16 \
  --packing padded-vectorized --block-m 32 --block-n 128 --block-k 64 --num-warps 4 \
  --batch-sizes 1,2,4,16 --prompt-length 128 --new-tokens 8 --repeats 1 \
  --time-on-route-variation --output-csv "logs/port_validate_${J}.csv" | tee "logs/port_validate_${J}.log"
passes=$(grep -c "exact BF16-boundary outputs=256/256" "logs/port_validate_${J}.log")
echo "Exactness gate: ${passes}/4 batches passed"
[ "$passes" -eq 4 ] || { echo "GATE 2 FAILED"; exit 1; }

echo "### Step 3: teacher-forced quality check"
for B in 1 4 16; do
  python experiments/mixtral_decode_quality_check.py --execution adaptive-mix-fused --adaptive-threshold 16 --batch-size $B || true
done

echo "### Step 4: evaluation matrix"
IMPLS=stock-default,stock-grouped_mm+graph,hybrid@adaptive-mix/16+graph,hybrid@adaptive-mix-fused/16+graph
python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
  --batch-sizes 1,2,4,8,16 --prompt-length 128 --new-tokens 64 --repeats 5 \
  --output-csv "logs/port_p128_${J}.csv" || true
python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
  --batch-sizes 1,2,4,8,16 --prompt-length 512 --new-tokens 64 --repeats 5 \
  --output-csv "logs/port_p512_${J}.csv" || true
python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
  --batch-sizes 1,4,8 --prompt-length 2048 --new-tokens 64 --repeats 3 \
  --output-csv "logs/port_p2048_${J}.csv" || true

echo "### Step 5: per-layer stock / ours / fused / vLLM on captured calls"
CAP=/scratch/$USER/moehotspot/port_capture_${J}.pt
python experiments/moe_layer_capture_bench.py --fused-execution adaptive-mix-fused --save "$CAP" || exit 1
deactivate
source venv_vllm/bin/activate
python -c "import vllm, torch, triton; print('VERSIONS vllm', vllm.__version__, 'torch', torch.__version__, 'triton', triton.__version__)"
TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm_${J} python experiments/moe_layer_vllm_bench.py --load "$CAP"
deactivate
rm -f "$CAP"
