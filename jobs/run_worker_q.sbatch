#!/bin/bash
# Second H200 allocation: same as run_worker.sbatch, but runs its own queue directory
# ($QDIR, default queue2), so it never takes scripts meant for another worker.
# WORK is the code folder (default: the main one); a snapshot of one commit made by tools/snapshot.sh
# keeps a queued job on the code it was submitted with.
# Stop early: touch $QDIR/STOP (the worker exits after the current script).
#SBATCH --job-name=moe-worker2
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/worker_%j.out

cd "${WORK:-/scratch/$USER/moehotspot}"
Q=${QDIR:-queue2}
mkdir -p $Q/done
nvidia-smi --query-gpu=name,memory.total --format=csv
while [ ! -e $Q/STOP ]; do
  next=$(ls $Q/*.sh 2>/dev/null | sort | head -1)
  if [ -z "$next" ]; then sleep 30; continue; fi
  name=$(basename "$next" .sh)
  mv "$next" "$Q/done/${name}.sh"
  echo "$(date +%F' '%T) start $name"
  SLURM_JOB_ID=$SLURM_JOB_ID bash "$Q/done/${name}.sh" > "logs/${name}_${SLURM_JOB_ID}.out" 2>&1
  rc=$?
  echo "$(date +%F' '%T) end $name exit $rc"
done
rm -f $Q/STOP
echo "$(date +%F' '%T) worker stopped"
