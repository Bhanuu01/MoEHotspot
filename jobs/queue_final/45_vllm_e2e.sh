#!/bin/bash
# vLLM engine end to end on the same prompts (reference row, not bit-exact), 3 processes.
set -uo pipefail
cd /scratch/$USER/moehotspot
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
if nvidia-smi --query-gpu=power.draw.instant --format=csv,noheader,nounits >/dev/null 2>&1; then
  export MOE_POWER_FIELD=power.draw.instant; else export MOE_POWER_FIELD=power.draw; fi
FINAL=hybrid@adaptive-all-fused/128+graph
IMPLS=stock-default,stock-grouped_mm+graph,$FINAL
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv
deactivate
source venv_vllm/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm
python -c "import vllm, torch; print('VERSIONS vllm', vllm.__version__, 'torch', torch.__version__)"
for R in 1 2 3; do
  echo "### Process repeat $R"
  for spec in "128 1,2,4,8,16,32,64,96,128" "512 1,2,4,8,16" "1024 1,2,4,8,16" "2048 1,2,4,8"; do
    set -- $spec
    python mixtral_vllm_e2e.py --prompt-length $1 --batch-sizes "$2" --new-tokens 64 --repeats 3 \
      --tokens-dir "logs/tokens_${J}" --output-csv "logs/refresh_vllm_p${1}_r${R}_${J}.csv" || true
  done
done
