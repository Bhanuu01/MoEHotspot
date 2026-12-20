# Sourced by the job scripts of steps 16 to 22 (docs/results_checklist.md), which run without anybody watching.
# A job works in one folder, logs/<name>_<commit>. A step that ended well is marked and never run twice, so a job that was
# cancelled, preempted or requeued goes on where it stopped; a step that was cut off runs again from its beginning.
# When a step fails the others still run, and the job then tries the missing ones once more.
set -uo pipefail
cd "${WORK:?submit from a snapshot folder with --export=ALL,WORK=\$PWD}"
MODELS=/scratch/$USER/models
TEXT=logs/gsm8k_test.jsonl
FAIL=0

begin() {  # begin <name>: the job's folder; node and GPU, and how busy both are while the job runs
  OUT=logs/$1_$(basename "$PWD" | sed 's/.*_//')
  mkdir -p $OUT
  echo "job ${SLURM_JOB_ID:?}, try $((${SLURM_RESTART_COUNT:-0} + 1)), $(hostname), $(date '+%F %T')" | tee -a $OUT/node.txt
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee $OUT/gpu.txt
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 10 >> $OUT/gpu_use_$SLURM_JOB_ID.csv &
  while sleep 10; do echo "$(date +%T) $(cut -d' ' -f1-3 /proc/loadavg)"; done >> $OUT/load_$SLURM_JOB_ID.txt 2>&1 &
  trap 'kill $(jobs -p) 2> /dev/null' EXIT
}

model() {  # model <name>: its folder M, its GSM8K prompts P and the launch setting tuned for it on the H200
  case $1 in
    olmoe) M=$MODELS/OLMoE-1B-7B-0924-Instruct P=logs/gsm8k_prompts_olmoe.pt TUNED=${TUNED:-logs/olmoe_full_h200_560a950/fused.env} ;;
    qwen) M=$MODELS/Qwen3-30B-A3B-Instruct-2507 P=logs/gsm8k_prompts_qwen.pt TUNED=${TUNED:-logs/qwen_fused_best.env} ;;
    mixtral) M=$MODELS/Mixtral-8x7B-Instruct-v0.1 P=logs/gsm8k_prompts.pt TUNED=${TUNED:-logs/fused_best.env} ;;
    *) echo "MODEL is olmoe, qwen or mixtral"; exit 2 ;;
  esac
}

main_env() { source venv/bin/activate; export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache; }
tuned() { [ -s "$TUNED" ] || { echo "### no tuned setting $TUNED"; FAIL=1; finish; }; cp $TUNED $OUT/fused.env; source $TUNED; env | grep MOE_FUSED; }

step() {  # step <result file in $OUT> <command...>: the command's output goes to <result>.log
  local out=$OUT/$1 log=$OUT/${1%.*}.log rc; shift
  if [ -e $out.done ]; then echo "### ${out#$OUT/}: have it"; return 0; fi
  mkdir -p "$(dirname $out)"
  echo "### ${out#$OUT/} $(date +%T), load $(cut -d' ' -f1-3 /proc/loadavg)"
  "$@" > $log 2>&1; rc=$?
  tail -2 $log | cut -c1-300; echo "### exit $rc"
  if [ $rc = 0 ]; then touch $out.done; else FAIL=1; fi
  return $rc
}

tests() {  # tests <files>: first of all, with the default launch setting; if one fails nothing is measured
  step tests.txt python -m pytest -q -p no:cacheprovider "$@"
  grep -E "^FAILED|^ERROR|passed|failed" $OUT/tests.log | cut -c1-200 | tail -15
  [ $FAIL = 0 ] || { echo "### tests failed: stop"; finish; }
}

finish() {  # the last line of a job
  echo "### done $(date +%T), all steps passed: $([ $FAIL = 0 ] && echo yes || echo NO)"
  if [ $FAIL != 0 ] && [ ! -e $OUT/second_try ]; then  # a file, because a preemption counts as a restart too
    echo "### once more, what is missing" | tee $OUT/second_try
    scontrol requeue $SLURM_JOB_ID && sleep 120  # ends this try
  fi
  exit $FAIL
}
