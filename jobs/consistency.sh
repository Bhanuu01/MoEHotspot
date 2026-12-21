#!/bin/bash
# Steps 2 and 3 of docs/results_checklist.md for one model: $1 = mixtral | qwen | olmoe. One worker per model.
#   probe, components   which part of the one-pass forward differs from decoding (all combinations, arms)
#   exact_*             the invariant modes in changing company; "control" is stock and must differ
#   accuracy, tune      error against FP64; tile sizes
#   speed_r1..3         one pass and decode, every mode, three processes
# OUT=<folder> adds the missing steps to an earlier run.
# WORKERS=<n> processes for the breakdown (default 6).
# The steps are independent: each runs even if another fails, and one whose result exists is skipped.
set -uo pipefail
cd "${WORK:-/scratch/$USER/moehotspot}"
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
case $1 in
  mixtral) MODEL=Mixtral-8x7B-Instruct-v0.1; PROMPTS=logs/gsm8k_prompts.pt
           GEN="--gen logs/rlstudy_26539536/gen_hf_sdpa-efficient.pt" ;;
  qwen) MODEL=Qwen3-30B-A3B-Instruct-2507; PROMPTS=logs/gsm8k_prompts_qwen.pt; GEN="" ;;
  olmoe) MODEL=OLMoE-1B-7B-0924-Instruct; PROMPTS=logs/gsm8k_prompts_olmoe.pt; GEN="" ;;
  *) echo "usage: $0 mixtral|qwen|olmoe"; exit 2 ;;
esac
P=${OUT:-logs/consistency_$1_$(basename "$PWD" | sed 's/.*_//')}
mkdir -p $P
COMMON="--model /scratch/$USER/models/$MODEL --prompts $PROMPTS"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
SPEED=""; [ $1 = olmoe ] && SPEED="--lengths 256 1024 4096"  # its context ends at 4,096 tokens
# The cluster cancels H200 jobs with low GPU use, so each run keeps its own record of it.
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 10 > $P/gpu_use_${SLURM_JOB_ID:-local}.csv &
trap "kill $!" EXIT
FAIL=0
step() {  # step <output file> <command...>
  local out=$P/$1 name=${1%.*}; shift
  if [ -s $out ]; then echo "### $name: have it"; return; fi
  echo "### $name $(date +%T)"
  "$@" --out $out > $P/$name.log 2>&1
  local rc=$?
  tail -3 $P/$name.log | cut -c1-500
  echo "### $name exit $rc"
  [ $rc -eq 0 ] || FAIL=1
  return $rc
}
# First the step that needs several processes: decoding one token at a time leaves the GPU mostly waiting for
# the CPU, and the cluster cancels H200 jobs below 60% GPU use. The workers share one copy of the weights, and
# every finished sequence is kept, so a cancelled run continues where it stopped.
step components.pt python experiments/moe_mismatch_components.py components $COMMON $GEN --workers ${WORKERS:-6}
# The other steps score the sequences of the breakdown; without this each would sample its own, token by token.
if [ -z "$GEN" ] && [ -s $P/components.pt ]; then
  [ -s $P/gen.pt ] || python - $P <<'PY'
import sys, torch
d = torch.load(sys.argv[1] + "/components.pt", weights_only=False)
torch.save({"gen": {("stock", 1, "sample", 0, 128): {"tokens": d["tokens"], "logp": d["sampler_logp"]}}}, sys.argv[1] + "/gen.pt")
PY
  [ -s $P/gen.pt ] && GEN="--gen $P/gen.pt"
fi
step probe.json python experiments/moe_mismatch_components.py probe $COMMON $GEN
EXACT="python experiments/moe_invariant_check.py exact $COMMON $GEN"
# Nothing is timed in these, so two run at a time where two copies of the weights fit (Qwen 61 GB, OLMoE 14 GB).
pair() {
  if [ $MODEL = Mixtral-8x7B-Instruct-v0.1 ]; then eval "$1"; eval "$2"; return; fi
  eval "$1" & local a=$!
  eval "$2" & local b=$!
  wait $a || FAIL=1
  wait $b || FAIL=1
}
pair "step exact_kernels.json $EXACT --mode kernels" "step exact_minimal.json $EXACT --mode minimal"
pair "step exact_grouped.json $EXACT --mode grouped" "step control.json $EXACT --control"
pair "step exact_kernels_b64.json $EXACT --mode kernels --batch 64" \
     "step exact_kernels_long.json $EXACT --mode kernels --n 8 --batch 4 --length 2050 --steps 32"
step accuracy.json python experiments/moe_invariant_check.py accuracy $COMMON
step tune.json python experiments/moe_invariant_check.py tune $COMMON
for R in 1 2 3; do step speed_r$R.json python experiments/moe_invariant_check.py speed $COMMON $SPEED; done
ls -la $P
exit $FAIL
