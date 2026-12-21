#!/bin/bash
# Section 127 (owner's request 2026-12-14 00:07 ET, "results as per research level"): one H200.
# Phase 0: why stock token-by-token decode is not bitwise repeatable; which setting fixes it.
# Phase 1: GSM8K prompts, 4 samplers x 2 trainers, under the Phase-0 setting (if any) and default.
set -uo pipefail
cd /scratch/$USER/moehotspot
J=${SLURM_JOB_ID}
P=logs/rlstudy_${J}
mkdir -p $P
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
main_env() {
  source venv/bin/activate
  export TRITON_DEFAULT_FP_FUSION=1 TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
  source logs/fused_best.env
}
run_setting() {  # $1 = setting name; CUBLAS workspace config only for det settings
  if [[ "$1" == *det* ]]; then export CUBLAS_WORKSPACE_CONFIG=:4096:8; else unset CUBLAS_WORKSPACE_CONFIG; fi
}
# ---- Phase 0
for S in default det sdpa-math sdpa-flash sdpa-efficient eager-attn static-cache det+sdpa-math; do
  ( main_env; run_setting $S; python experiments/moe_rl_study.py phase0 --setting $S --out $P/phase0_${S}.json ) \
    > $P/phase0_${S}.log 2>&1
  python3 -c "import json;d=json.load(open('$P/phase0_${S}.json'));print('$S', 'repeatable', d.get('repeatable'), 'first_diff', d.get('first_diff'), 'error', d.get('error'))" || echo "$S no json"
done
CHOSEN=$(python3 - <<PY
import glob, json
best = None
for f in sorted(glob.glob("$P/phase0_*.json")):
    d = json.load(open(f))
    if d.get("repeatable") and "error" not in d:
        t = d.get("decode_step_ms", {})
        cost = t.get("stock_b1_ms", 1e9) + t.get("stock_b4_ms", 1e9)
        if best is None or cost < best[0]:
            best = (cost, d["setting"])
print(best[1] if best else "none")
PY
)
echo "PHASE0 CHOSEN SETTING: $CHOSEN" | tee $P/chosen.txt
SETTINGS="default"
[ "$CHOSEN" != "none" ] && [ "$CHOSEN" != "default" ] && SETTINGS="$CHOSEN default"
# ---- Phase 1: vLLM samplers (once; numeric settings above do not apply to vLLM)
(
  source venv_vllm/bin/activate
  export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache_vllm
  export XDG_CACHE_HOME=/scratch/$USER/moehotspot/cache_home XDG_CONFIG_HOME=/scratch/$USER/moehotspot/config_home
  export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/inductor
  export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/moehotspot/home_vllm HOME=/scratch/$USER/moehotspot/home_vllm
  export LD_PRELOAD=/usr/lib64/libstdc++.so.6
  python experiments/moe_rl_sampler_vllm.py --study 127 --out $P/gen_vllm.pt > $P/gen_vllm.log 2>&1
  VLLM_BATCH_INVARIANT=1 python experiments/moe_rl_sampler_vllm.py --study 127 --out $P/gen_vllm_bi.pt > $P/gen_vllm_bi.log 2>&1
)
grep -h "done\|Saved\|Error" $P/gen_vllm.log $P/gen_vllm_bi.log | tail -30
# ---- Phase 1: HF samplers and trainers, per setting (chosen first)
for S in $SETTINGS; do
  T=${S//+/_}
  ( main_env; run_setting $S; python experiments/moe_rl_study.py generate --setting $S --out $P/gen_hf_${T}.pt ) > $P/gen_hf_${T}.log 2>&1
  tail -3 $P/gen_hf_${T}.log
  G="$P/gen_hf_${T}.pt"
  for f in $P/gen_vllm.pt $P/gen_vllm_bi.pt; do [ -f $f ] && G="$G $f"; done
  [ -f $P/gen_hf_${T}.pt ] && ( main_env; run_setting $S; python experiments/moe_rl_study.py score --setting $S --gen $G --out $P/score_${T}.pt ) > $P/score_${T}.log 2>&1
  tail -3 $P/score_${T}.log
done
ls -la $P
