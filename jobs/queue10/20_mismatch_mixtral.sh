#!/bin/bash
# Which component makes a one-pass forward differ from token-by-token decoding (Mixtral)?
# Same 64 stock-sampled GSM8K sequences as section 127 (batch 1, temperature 1, seed 0, 128 tokens),
# attention pinned to one backend so that decoding repeats itself. experiments/moe_mismatch_components.py exits
# with an error unless the forward with every component switched equals decoding bit for bit.
set -uo pipefail
cd "${WORK:-/scratch/$USER/moehotspot}"
P=logs/mismatch_mixtral_${SLURM_JOB_ID}
mkdir -p $P
source venv/bin/activate
ARGS="--model /scratch/$USER/models/Mixtral-8x7B-Instruct-v0.1 --prompts logs/gsm8k_prompts.pt
      --gen logs/rlstudy_26539536/gen_hf_sdpa-efficient.pt --setting sdpa-efficient"
FAIL=0
python experiments/moe_mismatch_components.py probe $ARGS --out $P/probe.json 2>&1 | tee $P/probe.log
[ ${PIPESTATUS[0]} -eq 0 ] || FAIL=1
python experiments/moe_mismatch_components.py components $ARGS --out $P/components.pt 2>&1 | tee $P/components.log
[ ${PIPESTATUS[0]} -eq 0 ] || FAIL=1
ls -la $P
exit $FAIL
