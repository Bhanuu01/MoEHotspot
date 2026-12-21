#!/bin/bash
# The vLLM engine on Qwen3-30B-A3B, processes 2 and 3. Job 27024312 was cancelled by the cluster
# (root, 2026-12-18 02:32) during process 2; process 1 and all generate() runs were complete.
# Same command as queue8/82_qwen_generate.sh; results go next to process 1.
set -uo pipefail
cd /scratch/$USER/moehotspot
source venv_vllm/bin/activate
P=logs/qwen_generate_27024312
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm
export XDG_CACHE_HOME=/scratch/$USER/moehotspot/cache_home XDG_CONFIG_HOME=/scratch/$USER/moehotspot/config_home
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor
export HOME=/scratch/$USER/moehotspot/home_vllm FLASHINFER_WORKSPACE_BASE=/scratch/$USER/moehotspot/home_vllm
export LD_PRELOAD=/usr/lib64/libstdc++.so.6
FAIL=0
for R in 2 3; do
  if [ -s $P/vllm_r$R.csv ]; then echo "### vllm_r$R: have it"; continue; fi
  echo "job $SLURM_JOB_ID on $(hostname)" > $P/vllm_r$R.log
  python experiments/mixtral_vllm_e2e.py --model /scratch/$USER/models/Qwen3-30B-A3B-Instruct-2507 --prompt-length 128 \
    --batch-sizes 1,4,16,32,64,128 --output-csv $P/vllm_r$R.csv >> $P/vllm_r$R.log 2>&1
  RC=$?; echo "### vllm_r$R exit $RC"; [ $RC -eq 0 ] || FAIL=1
done
exit $FAIL
