#!/bin/bash
# The baseline a Transformers user has: model.generate() as shipped, without its batched_mm switch,
# with SonicMoE, and with moehotspot.patch(). Filler prompts (as in section 107) and real text.
# Three processes each. Failures (out of memory, SonicMoE not installed) are recorded, not fatal.
set -uo pipefail
cd /scratch/$USER/moehotspot
P=logs/generate_${SLURM_JOB_ID}
mkdir -p $P
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1 TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
# SonicMoE from fixed local copies (kernels-community/sonic-moe b8e666eb, einops bd3d771e), no internet needed
K=/scratch/$USER/moehotspot/hub_kernels
export LOCAL_KERNELS=kernels-community/sonic-moe=$K/sonic-moe:kernels-community/einops=$K/einops HF_HUB_OFFLINE=1
[ -f logs/gsm8k_test.jsonl ] || { echo "missing logs/gsm8k_test.jsonl (tools/make_gsm8k_prompts.py)"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
for R in 1 2 3; do
  for TEXT in filler real; do
    echo "### $TEXT prompts, process $R $(date +%T)"
    ARG=""; [ $TEXT = real ] && ARG="--real-text logs/gsm8k_test.jsonl"
    python experiments/mixtral_generate_benchmark.py --batch-sizes 1,2,4,8,16,32,64,96,128 $ARG \
      --output-csv $P/generate_${TEXT}_r$R.csv 2>&1 | tee $P/generate_${TEXT}_r$R.log
  done
done
ls -la $P
