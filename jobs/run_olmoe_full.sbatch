#!/bin/bash
# Steps 9 and 10 of docs/results_checklist.md: OLMoE's full setup on one GPU type. Tune, gate, then speed.
#   sbatch --constraint=h200 --job-name=full-h200 --export=ALL,WORK=$PWD,GPU=h200,VLLM=1 jobs/run_olmoe_full.sbatch
#   sbatch --constraint=a100 --job-name=full-a100 --export=ALL,WORK=$PWD,GPU=a100 jobs/run_olmoe_full.sbatch
# Step 13, after a change that leaves the tuned kernels alone: TUNED=<fused.env> takes that setting instead of tuning again,
# TESTS=1 adds the package tests to the gate, BITS=<bits.pt> demands that the invariant forward's bits are still those.
#   sbatch --constraint=a100 --job-name=prompt-a100 --export=ALL,WORK=$PWD,GPU=a100,TUNED=...,BITS=...,TESTS=1 jobs/run_olmoe_full.sbatch
# A step whose result exists is skipped, so a cancelled job can be submitted again.
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=3:00:00
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
cd "${WORK:?}"
M=/scratch/$USER/models/OLMoE-1B-7B-0924-Instruct
T=logs/gsm8k_test.jsonl
OUT=logs/olmoe_full_${GPU:?}_$(basename "$PWD" | sed 's/.*_//')
mkdir -p $OUT
main_env() { source venv/bin/activate; export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache; }
FAIL=0
step() {  # step <result file> <command...>
  local out=$OUT/$1 log=$OUT/${1%.*}.log; shift
  if [ -s $out ]; then echo "### ${out##*/}: have it"; return 0; fi
  echo "### ${out##*/} $(date +%T)"
  "$@" > $log 2>&1; local rc=$?
  tail -2 $log | cut -c1-300; echo "### exit $rc"
  [ $rc -eq 0 ] || FAIL=1
  return $rc
}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee $OUT/gpu.txt
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 10 > $OUT/gpu_use_$SLURM_JOB_ID.csv &
trap "kill $!" EXIT
main_env
step bits.pt python moe_invariant_check.py bits --model $M --prompts logs/gsm8k_prompts_olmoe.pt \
  --gen logs/consistency_olmoe_l40s_7122f09/gen.pt --out $OUT/bits.pt
[ -z "${TUNED:-}" ] || cp "$TUNED" $OUT/fused.env
step fused.env python moehotspot_tune.py --model $M --real-text $T --output-csv $OUT/tune.csv --env-out $OUT/fused.env
[ -n "${TUNED:-}" ] || grep -E "^reference|best|WARNING" $OUT/fused.log | tail -4
[ -s $OUT/fused.env ] || { echo "### no tuned setting: stop"; exit 1; }
source $OUT/fused.env; env | grep MOE_FUSED
if [ "${TESTS:-0}" = 1 ]; then  # with the default setting, as the tests expect
  step tests.ok env -u MOE_FUSED_GATE_UP_CONFIG -u MOE_FUSED_DOWN_CONFIG bash -c "python -m pytest -q -p no:cacheprovider \
    tests/test_kernels.py tests/test_models.py tests/test_invariant.py tests/test_sampling.py tests/test_benchmarks.py && echo passed > $OUT/tests.ok"
  grep -E "^FAILED|^ERROR|passed|failed" $OUT/tests.log | cut -c1-200 | tail -15
  [ $FAIL = 0 ] || { echo "### tests failed: stop"; exit 1; }
fi
# Gate with the tuned setting: timings of kernels that are not exact are worth nothing.
PARTS=""; python -c "import torch, sys; from moehotspot.experts import stock_depends_on_rows as s; sys.exit(s(torch.device('cuda', 0)))" || PARTS="--parts D"
step stress.json python moehotspot_stress.py --model $M --real-text $T --json $OUT/stress.json $PARTS
step exact_kernels.json python moe_invariant_check.py exact --model $M --prompts logs/gsm8k_prompts_olmoe.pt \
  --gen logs/consistency_olmoe_l40s_7122f09/gen.pt --mode kernels --out $OUT/exact_kernels.json
grep -E "^D rows|^TOTAL|^exact" $OUT/stress.log; grep INVARIANT $OUT/exact_kernels.log
grep -q "exact for all cases: True" $OUT/stress.log && grep -q "every suite: True" $OUT/exact_kernels.log || FAIL=1
if [ -n "${BITS:-}" ]; then step same_bits.txt python tools/same_bits.py $BITS $OUT/bits.pt --out $OUT/same_bits.txt; fi
[ $FAIL = 0 ] || { echo "### gate failed: no timing"; exit 1; }
POINTS=("128 1,2,4,8,16,32,64,96,128" "512 1,8,32,128" "2048 1,8,32")
for R in 1 2 3; do
  for SPEC in "${POINTS[@]}"; do
    set -- $SPEC
    step loop_p$1_r$R.csv python mixtral_cuda_graph_decode_benchmark.py --model $M --real-text $T \
      --implementations stock-default,stock-grouped_mm,stock-grouped_mm+graph,moehotspot,moehotspot+graph \
      --prompt-length $1 --batch-sizes $2 --new-tokens 64 --repeats 3 --save-tokens $OUT/tokens_r$R --output-csv $OUT/loop_p$1_r$R.csv
    if [ -n "$PARTS" ]; then  # grouped_mm cannot be recorded here, batched_mm can; it pays off at small batches only
      SMALL=$(echo $2 | tr ',' '\n' | awk '$1 <= 16' | paste -sd, -)
      step loop_switched_p$1_r$R.csv python mixtral_cuda_graph_decode_benchmark.py --model $M --real-text $T --implementations stock-switched+graph \
        --prompt-length $1 --batch-sizes $SMALL --new-tokens 64 --repeats 3 --output-csv $OUT/loop_switched_p$1_r$R.csv
    fi
    [ "${VLLM:-0}" = 1 ] && ( source tools/vllm_env.sh
      step vllm_p$1_r$R.csv python mixtral_vllm_e2e.py --model $M --prompt-length $1 --batch-sizes $2 \
        --tokens-dir $OUT/tokens_r$R --output-csv $OUT/vllm_p$1_r$R.csv; exit $FAIL ) || { [ "${VLLM:-0}" = 1 ] && FAIL=1; }
  done
  step generate_r$R.csv python mixtral_generate_benchmark.py --model $M --real-text $T \
    --implementations generate,generate+grouped,generate+moehotspot,moehotspot \
    --batch-sizes 1,2,4,8,16,32,64,96,128 --output-csv $OUT/generate_r$R.csv
done
grep -h "FAILED" $OUT/loop_*.log $OUT/generate_*.log | cut -c1-150 | sort | uniq -c
echo "### done $(date +%T), all steps passed: $([ $FAIL = 0 ] && echo yes || echo NO)"
exit $FAIL
