#!/bin/bash
# Report numbers, part 2: headline end-to-end matrix, 5 independent processes
# (fresh model load and graph capture each), 3 timed generations per process.
#SBATCH --job-name=moe-report-e2e
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/report_e2e_%j.out

set -uo pipefail
cd /scratch/$USER/moehotspot
nvidia-smi --query-gpu=name,memory.total --format=csv
J=${SLURM_JOB_ID}
source venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
source logs/fused_best.env
IMPLS=stock-default,stock-grouped_mm+graph,hybrid@adaptive-mix-fused/16+graph
for R in 1 2 3 4 5; do
  echo "### Process repeat $R"
  python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
    --batch-sizes 1,2,4,8,16 --prompt-length 128 --new-tokens 64 --repeats 3 \
    --output-csv "logs/report_e2e_p128_r${R}_${J}.csv" || true
  python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
    --batch-sizes 1,2,4,8,16 --prompt-length 512 --new-tokens 64 --repeats 3 \
    --output-csv "logs/report_e2e_p512_r${R}_${J}.csv" || true
  python experiments/mixtral_cuda_graph_decode_benchmark.py --implementations "$IMPLS" \
    --batch-sizes 1,2,4,8 --prompt-length 2048 --new-tokens 64 --repeats 3 \
    --output-csv "logs/report_e2e_p2048_r${R}_${J}.csv" || true
done
