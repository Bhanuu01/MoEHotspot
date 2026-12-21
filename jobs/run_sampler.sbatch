#!/bin/bash
# Step 12 of docs/results_checklist.md: moehotspot.sample against vLLM, default and batch-invariant, one model per job.
#   sbatch --job-name=sampler-olmoe --export=ALL,WORK=$PWD,MODEL=olmoe jobs/run_sampler.sbatch      (mixtral, qwen)
# A step whose result exists is skipped, so a cancelled job can be submitted again.
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --constraint=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
#SBATCH --open-mode=append
set -uo pipefail
cd "${WORK:?}"
case ${MODEL:?} in
  mixtral) M=/scratch/$USER/models/Mixtral-8x7B-Instruct-v0.1; P=logs/gsm8k_prompts.pt; TUNED=logs/fused_best.env ;;
  qwen) M=/scratch/$USER/models/Qwen3-30B-A3B-Instruct-2507; P=logs/gsm8k_prompts_qwen.pt; TUNED=logs/qwen_fused_best.env ;;
  olmoe) M=/scratch/$USER/models/OLMoE-1B-7B-0924-Instruct; P=logs/gsm8k_prompts_olmoe.pt; TUNED=logs/olmoe_fused_best.env ;;
  *) echo "MODEL is mixtral, qwen or olmoe"; exit 2 ;;
esac
OUT=logs/sampler_${MODEL}_$(basename "$PWD" | sed 's/.*_//')
mkdir -p $OUT
FAIL=0
step() {  # step <result file> <log name> <command...>
  local out=$OUT/$1 log=$OUT/$2.log; shift 2
  if [ -s $out ]; then echo "### ${out##*/}: have it"; return 0; fi
  echo "### ${out##*/} $(date +%T)"
  "$@" > $log 2>&1; local rc=$?
  tail -1 $log | cut -c1-300; echo "### exit $rc"
  return $rc
}
ours() {  # in our environment, with the tuned tile sizes
  ( source venv/bin/activate; export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
    [ -f $TUNED ] && source $TUNED; step "$@" )
}
theirs() { ( source tools/vllm_env.sh; step "$@" ); }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee $OUT/gpu.txt
[ -f $TUNED ] && cat $TUNED
ours tests.ok tests bash -c "python -m pytest -q -p no:cacheprovider tests/test_sampling.py tests/test_sample_bench.py tests/test_grpo.py -k 'sampl or score or rollouts or end_id or generator' && echo passed > $OUT/tests.ok" ||
  { grep -E "^FAILED|^ERROR|passed|failed" $OUT/tests.log | cut -c1-200 | tail; echo "### tests failed: stop"; exit 1; }
for R in 1 2 3; do
  ours ours_r$R.csv ours_r$R python experiments/moe_sample_bench.py time --model $M --prompts $P --out $OUT/ours_r$R || FAIL=1
  theirs vllm_r$R.csv vllm_r$R python experiments/moe_sample_vllm.py --model $M --prompts $P --out $OUT/vllm_r$R || FAIL=1
  VLLM_BATCH_INVARIANT=1 theirs vllm_bi_r$R.csv vllm_bi_r$R python experiments/moe_sample_vllm.py --model $M --prompts $P --out $OUT/vllm_bi_r$R || FAIL=1
done
ours agree.ok agree bash -c "python experiments/moe_sample_bench.py agree --model $M --files \$(ls $OUT/*_r1_rollouts*.pt) && echo done > $OUT/agree.ok" || FAIL=1
grep -h "one pass" $OUT/*.log | cut -c1-250
echo "### done $(date +%T), all steps passed: $([ $FAIL = 0 ] && echo yes || echo NO)"
exit $FAIL
