#!/bin/bash
# vLLM end to end: the (prompt, process) runs that job 26412093 did not finish before its time
# limit. Same script and saved prompts (logs/tokens_26412093); a run counts as done if its CSV exists.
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
export XDG_CACHE_HOME=/scratch/$USER/moehotspot/cache_home XDG_CONFIG_HOME=/scratch/$USER/moehotspot/config_home
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor
export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/moehotspot/home_vllm
export HOME=/scratch/$USER/moehotspot/home_vllm   # /home is at its file-count quota
export LD_PRELOAD=/usr/lib64/libstdc++.so.6   # FlashInfer JIT ops need GLIBCXX_3.4.32 (see 48d)
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$HOME"
OLD=26412093
# Wait until job 26412093 has ended, so its finished runs are known.
while squeue -h -j $OLD 2>/dev/null | grep -q .; do sleep 60; done
echo "$(date +%T) job $OLD ended; finished runs: $(ls logs/refresh_vllm_p*_r*_${OLD}.csv 2>/dev/null | wc -l)"
for R in 1 2 3; do
  for spec in "128 1,2,4,8,16,32,64,96,128,192,256" "512 1,2,4,8,16,32,64,128" "1024 1,2,4,8,16,32,64,128" \
              "2048 1,2,4,8,16,32,64,128" "8192 1,2,4,8" "32768 1"; do
    set -- $spec
    if [ -s "logs/refresh_vllm_p${1}_r${R}_${OLD}.csv" ] || [ -s "logs/refresh_vllm_p${1}_triton_r${R}_${OLD}.csv" ]; then echo "skip p$1 r$R (done in $OLD)"; continue; fi
    echo "### run p$1 process $R"
    python experiments/mixtral_vllm_e2e.py --prompt-length $1 --batch-sizes "$2" --new-tokens 64 --repeats 3 \
      --tokens-dir "logs/tokens_${OLD}" --output-csv "logs/refresh_vllm_p${1}_r${R}_${J}.csv" || true
    if [ ! -s "logs/refresh_vllm_p${1}_r${R}_${J}.csv" ]; then
      echo "engine failed at p$1 r$R with the default MoE backend; retry with triton"
      python experiments/mixtral_vllm_e2e.py --prompt-length $1 --batch-sizes "$2" --new-tokens 64 --repeats 3 --moe-backend triton \
        --tokens-dir "logs/tokens_${OLD}" --output-csv "logs/refresh_vllm_p${1}_triton_r${R}_${J}.csv" || true
    fi
  done
done
