#!/bin/bash
# The vLLM half of jobs/queue7/97_real_text.sh, which failed in job 26981673: the vLLM engine on the
# token ids that job saved for our runs (same prompts, same points, three processes).
set -uo pipefail
cd /scratch/$USER/moehotspot
T=${TOKENS_FROM:-logs/realtext_26981673}  # token ids saved by our runs in that job
P=logs/realtext_vllm_${SLURM_JOB_ID}
mkdir -p $P
POINTS=("128 1,2,4,8,16,32,64,96,128" "512 1,4,16,64,128" "2048 1,8,32")
for R in 1 2 3; do
  for SPEC in "${POINTS[@]}"; do
    set -- $SPEC
    echo "### vLLM, prompt $1, process $R $(date +%T)"
    (
      source tools/vllm_env.sh
      python experiments/mixtral_vllm_e2e.py --prompt-length $1 --batch-sizes $2 --tokens-dir $T/tokens_r$R \
        --output-csv $P/vllm_p$1_r$R.csv
    ) 2>&1 | tee $P/vllm_p$1_r$R.log
  done
done
ls -la $P
