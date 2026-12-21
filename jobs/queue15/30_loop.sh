#!/bin/bash
# Whole-model decoding on our static-cache loop with the CUDA graph: stock, tuned SonicMoE and our
# kernels, each with the same loop and the same KV cache. Real text, prompt 128, three processes.
set -uo pipefail
P=logs/fair_${SLURM_JOB_ID}
mkdir -p $P
for R in 1 2 3; do
  for MODEL in mixtral qwen; do
    echo "### $MODEL, process $R $(date +%T)"
    (
      source venv/bin/activate
      export TRITON_DEFAULT_FP_FUSION=1 TRITON_CACHE_DIR=$PWD/triton_cache
      source tools/sonicmoe_env.sh
      if [ $MODEL = mixtral ]; then
        M=/scratch/$USER/models/Mixtral-8x7B-Instruct-v0.1; source logs/fused_best.env
      else
        M=/scratch/$USER/models/Qwen3-30B-A3B-Instruct-2507; source logs/qwen_fused_best.env
      fi
      python experiments/mixtral_cuda_graph_decode_benchmark.py --model $M --real-text logs/gsm8k_test.jsonl \
        --implementations stock-grouped_mm+graph,stock-sonicmoe+graph,moehotspot+graph,stock-grouped_mm+fkv+graph,stock-sonicmoe+fkv+graph,moehotspot+fkv+graph \
        --prompt-length 128 --batch-sizes 1,4,16,32,64,128 --new-tokens 64 --repeats 3 \
        --output-csv $P/${MODEL}_loop_r$R.csv 2>&1 | tee $P/${MODEL}_loop_r$R.log
    )
  done
done
ls -la $P
