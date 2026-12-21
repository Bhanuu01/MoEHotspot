#!/bin/bash
# One expert layer at a time: stock, tuned SonicMoE, ours, vLLM's Triton kernel and its tuned CuteDSL
# kernel on the same real decode calls. Three processes per environment, alternating.
set -uo pipefail
P=logs/fair_${SLURM_JOB_ID}
mkdir -p $P
for MODEL in mixtral qwen; do
  if [ $MODEL = mixtral ]; then
    M=/scratch/$USER/models/Mixtral-8x7B-Instruct-v0.1; BEST=logs/fused_best.env
    B=1,2,4,8,16,32,48,64,96,128
  else  # above 32 rows our package runs stock's experts on this model (256-route limit)
    M=/scratch/$USER/models/Qwen3-30B-A3B-Instruct-2507; BEST=logs/qwen_fused_best.env
    B=1,2,4,8,16,32,64,128
  fi
  transformers() {
    source venv/bin/activate
    export TRITON_DEFAULT_FP_FUSION=1 TRITON_CACHE_DIR=$PWD/triton_cache
    source tools/sonicmoe_env.sh
    source $BEST
    python experiments/moe_layer_fair_bench.py "$@"
  }
  (transformers capture --model $M --batch-sizes $B --calls $P/$MODEL.pt) 2>&1 | tee $P/${MODEL}_capture.log || exit 1
  for R in 1 2 3; do
    echo "### $MODEL, process $R $(date +%T)"
    (transformers transformers --calls $P/$MODEL.pt --save-stock $P/${MODEL}_stock.pt \
      --output $P/${MODEL}_transformers_r$R.json) 2>&1 | tee $P/${MODEL}_transformers_r$R.log
    (
      source tools/vllm_env.sh
      python experiments/moe_layer_fair_bench.py vllm --calls $P/$MODEL.pt --stock $P/${MODEL}_stock.pt \
        --tune-folder $PWD/$P/flashinfer --output $P/${MODEL}_vllm_r$R.json
    ) 2>&1 | tee $P/${MODEL}_vllm_r$R.log
  done
  rm -f $P/$MODEL.pt $P/${MODEL}_stock.pt  # several GB of weights
done
ls -la $P
