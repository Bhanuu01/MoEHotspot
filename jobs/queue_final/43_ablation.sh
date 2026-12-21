#!/bin/bash
# Ablation to the final configuration: section 100 stages plus A (fused 33-128) and B (fused 1-2).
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
A=stock-default,stock-grouped_mm+graph,triton@grouped+graph,hybrid@grouped+graph,hybrid@adaptive-mix/16+graph,hybrid@adaptive-mix-fused/16+graph
B=stock-default,hybrid@adaptive-mix-fused/16+graph,hybrid@adaptive-mix-fused/128+graph,$FINAL
run() {  # tag impls prompt batches
  python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$2" \
    --batch-sizes "$4" --prompt-length "$3" --new-tokens 64 --repeats 3 \
    --output-csv "logs/ablation_${1}_p${3}_r${R}_${J}.csv" || true
}
for R in 1 2 3; do
  echo "### Process repeat $R"
  ( export MOE_FUSED_GATE_UP_CONFIG=64,128,2,4 MOE_FUSED_DOWN_CONFIG=128,128,2,4  # untuned (section 94 values are now code defaults)
    run untuned "$A" 128 1,4,16; run untuned "$A" 512 8 )
  # Note: the batch 64,128 call below reuses the CSV name of the batch 1,4,16 call and overwrote it in
  # job 26412093; those rows were rebuilt from this log with tools/recover_csv_from_log.py (section 109).
  run tuned "$B" 128 1,4,16; run tuned "$B" 512 8; run tuned "$B" 128 64,128
  ( export MOE_FUSED_GATE_UP_CONFIG=64,128,2,4 MOE_FUSED_DOWN_CONFIG=128,128,2,4  # untuned (section 94 values are now code defaults)
    python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations stock-default,stock-grouped_mm+graph \
      --batch-sizes 64,128 --prompt-length 128 --new-tokens 64 --repeats 3 \
      --output-csv "logs/ablation_untuned_p128big_r${R}_${J}.csv" || true )
done
