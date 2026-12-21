#!/bin/bash
# Which component makes a one-pass forward differ from token-by-token decoding (Qwen3-30B-A3B)?
# The same 64 GSM8K questions in Qwen's chat template, sampled here by stock (temperature 1, seed 0, 128 tokens),
# attention pinned to one backend so that decoding repeats itself. experiments/moe_mismatch_components.py exits
# with an error unless the forward with every component switched equals decoding bit for bit.
set -uo pipefail
cd "${WORK:-/scratch/$USER/moehotspot}"
P=logs/mismatch_qwen_${SLURM_JOB_ID}
mkdir -p $P
source venv/bin/activate
ARGS="--model /scratch/$USER/models/Qwen3-30B-A3B-Instruct-2507 --prompts logs/gsm8k_prompts_qwen.pt
      --setting sdpa-efficient"
FAIL=0
python experiments/moe_mismatch_components.py probe $ARGS --out $P/probe.json 2>&1 | tee $P/probe.log
[ ${PIPESTATUS[0]} -eq 0 ] || FAIL=1
python experiments/moe_mismatch_components.py components $ARGS --out $P/components.pt 2>&1 | tee $P/components.log
[ ${PIPESTATUS[0]} -eq 0 ] || FAIL=1
ls -la $P
exit $FAIL
