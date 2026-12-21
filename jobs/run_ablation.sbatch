#!/bin/bash
# Ablation: add one idea at a time, same job, same GPU, same points.
#   1 stock-default                      Transformers, eager
#   2 stock-grouped_mm+graph             + CUDA-graph decode
#   3 triton@grouped+graph               + Triton grouped experts everywhere (prefill too)
#   4 hybrid@grouped+graph               + stock prefill, Triton grouped decode only
#   5 hybrid@adaptive-mix/16+graph       + small-batch kernels (per-route / grouped-small)
#   6 hybrid@adaptive-mix-fused/16+graph + fused SwiGLU/combine kernel, untuned launch configs
#   7 same as 6 with tuned launch configs (logs/fused_best.env)
# Stages 1-6 run in one process; stage 7 needs the tuned-config environment, so it runs in
# a second process right after. 3 process repeats x 3 timed generations.
#SBATCH --job-name=moe-ablation
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --output=logs/ablation_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
nvidia-smi --query-gpu=name,memory.total --format=csv
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
A=stock-default,stock-grouped_mm+graph,triton@grouped+graph,hybrid@grouped+graph,hybrid@adaptive-mix/16+graph,hybrid@adaptive-mix-fused/16+graph
B=hybrid@adaptive-mix-fused/16+graph
run() {  # tag impls prompt batches
  python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$2" \
    --batch-sizes "$4" --prompt-length "$3" --new-tokens 64 --repeats 3 \
    --output-csv "logs/ablation_${1}_p${3}_r${R}_${J}.csv" || true
}
for R in 1 2 3; do
  echo "### Process repeat $R"
  export MOE_FUSED_GATE_UP_CONFIG=64,128,2,4 MOE_FUSED_DOWN_CONFIG=128,128,2,4  # untuned (section 94 values are now code defaults)
  run untuned "$A" 128 1,4,16
  run untuned "$A" 512 8
  ( source logs/fused_best.env; echo "tuned: $MOE_FUSED_GATE_UP_CONFIG / $MOE_FUSED_DOWN_CONFIG"
    run tuned "$B" 128 1,4,16; run tuned "$B" 512 8 )
done
