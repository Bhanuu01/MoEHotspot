#!/bin/bash
# Before any training on OLMoE: the tests of the training code and of OLMoE's shapes on the GPU, our expert
# kernels against stock on its real weights, and the invariant forward on it. A failure stops the queue.
set -uo pipefail
cd "${WORK:-/scratch/$USER/moehotspot}"
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
M=/scratch/$USER/models/OLMoE-1B-7B-0924-Instruct
P=${OUT:-logs/consistency_olmoe_$(basename "$PWD" | sed 's/.*_//')}
mkdir -p $P
stop() { echo "### OLMOE GATE FAILED: $1, stopping the queue"; touch "${QDIR:-queue13}/STOP"; exit 1; }
[ -s logs/gsm8k_train.jsonl ] && [ -s logs/gsm8k_prompts_olmoe.pt ] || stop "missing data"
python -m pytest -q -p no:cacheprovider tests/test_grpo.py tests/test_invariant.py tests/test_mismatch.py || stop tests
python experiments/moehotspot_stress.py --model $M --real-text logs/gsm8k_test.jsonl --json $P/stress.json > $P/stress.log 2>&1
tail -3 $P/stress.log
grep -q "exact for all cases: True" $P/stress.log || stop "stress test"
python experiments/moe_invariant_check.py exact --model $M --prompts logs/gsm8k_prompts_olmoe.pt --mode kernels \
  --out $P/exact_kernels.json > $P/exact_kernels.log 2>&1 || stop "invariant forward"
tail -1 $P/exact_kernels.log
echo "### OLMOE GATE PASSED"
