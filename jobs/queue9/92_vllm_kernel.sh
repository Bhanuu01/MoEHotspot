#!/bin/bash
# jobs/queue7/98_vllm_default_kernel.sh again: its CuteDSL half failed in job 26981673. The capture
# is redone (98 deletes it, several GB), then vLLM's Triton kernel and FlashInfer CuteDSL kernel.
set -uo pipefail
cd /scratch/$USER/moehotspot
P=logs/vllmkernel_${SLURM_JOB_ID}
mkdir -p $P
(
  source venv/bin/activate
  export TRITON_DEFAULT_FP_FUSION=1 TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
  source logs/fused_best.env
  python experiments/moe_layer_capture_bench.py --batch-sizes 1,2,4,8,16,32,48,64,96,128 --captures 3 \
    --threshold 128 --fused-execution adaptive-all-fused --fused-threshold 128 --save $P/capture.pt
) 2>&1 | tee $P/capture.log
(
  source tools/vllm_env.sh
  for B in triton cutedsl; do
    python experiments/moe_layer_vllm_bench.py --load $P/capture.pt --captures 3 --backend $B 2>&1 | tee $P/vllm_$B.log
  done
)
rm -f $P/capture.pt  # several GB of weights
ls -la $P
