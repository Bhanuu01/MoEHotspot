#!/bin/bash
# Ablation fill-in (section 109): the four untuned middle stages at prompt 128, batch 64 and 128,
# which 43_ablation did not run. Same method: untuned (no section-94 configs), 3 processes.
# stock-default is left out (already in ablation_untuned_p128big_*), so the reference for the
# token comparison here is the first stage; timing does not depend on it.
set -uo pipefail
cd /scratch/$USER/moehotspot
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_DEFAULT_FP_FUSION=1
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
if nvidia-smi --query-gpu=power.draw.instant --format=csv,noheader,nounits >/dev/null 2>&1; then
  export MOE_POWER_FIELD=power.draw.instant; else export MOE_POWER_FIELD=power.draw; fi
source logs/fused_best.env   # as 43_ablation, then drop the tuned configs
export MOE_FUSED_GATE_UP_CONFIG=64,128,2,4 MOE_FUSED_DOWN_CONFIG=128,128,2,4  # untuned (section 94 values are now code defaults)
STAGES=triton@grouped+graph,hybrid@grouped+graph,hybrid@adaptive-mix/16+graph,hybrid@adaptive-mix-fused/16+graph
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv
for R in 1 2 3; do
  echo "### Process repeat $R"
  python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$STAGES" \
    --batch-sizes 64,128 --prompt-length 128 --new-tokens 64 --repeats 3 \
    --output-csv "logs/ablation_untuned_p128bigstages_r${R}_${J}.csv" || true
done
