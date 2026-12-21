#!/bin/bash
# Steps 9 and 10 of docs/results_checklist.md: OLMoE's full setup on one GPU type. Tune, gate, then speed.
#   sbatch --constraint=h200 --job-name=full-h200 --export=ALL,WORK=$PWD,GPU=h200,VLLM=1 jobs/run_olmoe_full.sbatch
#   sbatch --constraint=a100 --job-name=full-a100 --export=ALL,WORK=$PWD,GPU=a100 jobs/run_olmoe_full.sbatch
# Step 22, the same on an H100 and a B200; both may be preempted and then go on (the H100s start sooner with the other account):
#   sbatch --constraint=h100 --account=torch_pr_1048_general --comment="preemption=yes;requeue=true" --job-name=full-h100 \
#     --export=ALL,WORK=$PWD,GPU=h100,TESTS=1 jobs/run_olmoe_full.sbatch
#   sbatch --constraint=b200 --comment="preemption=yes;requeue=true" --job-name=full-b200 --export=ALL,WORK=$PWD,GPU=b200,TESTS=1 jobs/run_olmoe_full.sbatch
# Step 13, after a change that leaves the tuned kernels alone: TUNED=<fused.env> takes that setting instead of tuning again,
# TESTS=1 adds the package tests to the gate, BITS=<bits.pt> demands that the invariant forward's bits are still those.
#   sbatch --constraint=a100 --job-name=prompt-a100 --export=ALL,WORK=$PWD,GPU=a100,TUNED=...,BITS=...,TESTS=1 jobs/run_olmoe_full.sbatch
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=3:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%j.out
source "${WORK:?}/jobs/steps.sh"
begin olmoe_full_${GPU:?}
M=$MODELS/OLMoE-1B-7B-0924-Instruct T=$TEXT
main_env
step bits.pt python experiments/moe_invariant_check.py bits --model $M --prompts logs/gsm8k_prompts_olmoe.pt \
  --gen logs/consistency_olmoe_l40s_7122f09/gen.pt --out $OUT/bits.pt
[ -z "${TUNED:-}" ] || { cp "$TUNED" $OUT/fused.env; touch $OUT/fused.env.done; }
step fused.env python experiments/moehotspot_tune.py --model $M --real-text $T --output-csv $OUT/tune.csv --env-out $OUT/fused.env
[ -n "${TUNED:-}" ] || grep -E "^reference|best|WARNING" $OUT/fused.log | tail -4
[ -s $OUT/fused.env ] || { echo "### no tuned setting: stop"; FAIL=1; finish; }
if [ "${TESTS:-0}" = 1 ]; then
  tests tests/test_kernels.py tests/test_models.py tests/test_invariant.py tests/test_sampling.py tests/test_benchmarks.py
fi
source $OUT/fused.env; env | grep MOE_FUSED
# Gate with the tuned setting: timings of kernels that are not exact are worth nothing.
PARTS=""; python -c "import torch, sys; from moehotspot.experts import stock_depends_on_rows as s; sys.exit(s(torch.device('cuda', 0)))" || PARTS="--parts D"
step stress.json python experiments/moehotspot_stress.py --model $M --real-text $T --json $OUT/stress.json $PARTS
step exact_kernels.json python experiments/moe_invariant_check.py exact --model $M --prompts logs/gsm8k_prompts_olmoe.pt \
  --gen logs/consistency_olmoe_l40s_7122f09/gen.pt --mode kernels --out $OUT/exact_kernels.json
grep -E "^D rows|^TOTAL|^exact" $OUT/stress.log; grep INVARIANT $OUT/exact_kernels.log
grep -q "exact for all cases: True" $OUT/stress.log && grep -q "every suite: True" $OUT/exact_kernels.log || FAIL=1
if [ -n "${BITS:-}" ]; then step same_bits.txt python tools/same_bits.py $BITS $OUT/bits.pt --out $OUT/same_bits.txt; fi
[ $FAIL = 0 ] || { echo "### gate failed: no timing"; finish; }
POINTS=("128 1,2,4,8,16,32,64,96,128" "512 1,8,32,128" "2048 1,8,32")
for R in 1 2 3; do
  for SPEC in "${POINTS[@]}"; do
    set -- $SPEC
    step loop_p$1_r$R.csv python experiments/mixtral_cuda_graph_decode_benchmark.py --model $M --real-text $T \
      --implementations stock-default,stock-grouped_mm,stock-grouped_mm+graph,moehotspot,moehotspot+graph \
      --prompt-length $1 --batch-sizes $2 --new-tokens 64 --repeats 3 --save-tokens $OUT/tokens_r$R --output-csv $OUT/loop_p$1_r$R.csv
    # Stock's batched_mm can be recorded on every GPU, grouped_mm not on all; it pays off at small batches only.
    SMALL=$(echo $2 | tr ',' '\n' | awk '$1 <= 16' | paste -sd, -)
    step loop_switched_p$1_r$R.csv python experiments/mixtral_cuda_graph_decode_benchmark.py --model $M --real-text $T --implementations stock-switched+graph \
      --prompt-length $1 --batch-sizes $SMALL --new-tokens 64 --repeats 3 --output-csv $OUT/loop_switched_p$1_r$R.csv
    [ "${VLLM:-0}" = 1 ] && ( source tools/vllm_env.sh
      step vllm_p$1_r$R.csv python experiments/mixtral_vllm_e2e.py --model $M --prompt-length $1 --batch-sizes $2 \
        --tokens-dir $OUT/tokens_r$R --output-csv $OUT/vllm_p$1_r$R.csv; exit $FAIL ) || { [ "${VLLM:-0}" = 1 ] && FAIL=1; }
  done
  step generate_r$R.csv python experiments/mixtral_generate_benchmark.py --model $M --real-text $T \
    --implementations generate,generate+grouped,generate+moehotspot,moehotspot \
    --batch-sizes 1,2,4,8,16,32,64,96,128 --output-csv $OUT/generate_r$R.csv
done
grep -h "FAILED" $OUT/loop_*.log $OUT/generate_*.log | cut -c1-150 | sort | uniq -c
finish
