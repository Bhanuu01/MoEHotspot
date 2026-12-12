#!/bin/bash
# One long H200 allocation that runs queued experiment scripts back to back.
# Put a script in queue/ (names run in sorted order); the worker runs it with bash,
# writes logs/<name>_<jobid>.out, and moves the script to queue/done/. With an empty
# queue it waits, so later steps reuse this allocation instead of a new job.
# Stop early: touch queue/STOP (the worker exits after the current script).
#SBATCH --job-name=moe-worker
#SBATCH --account=torch_pr_1048_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/worker_%j.out

cd /scratch/$USER/moehotspot
mkdir -p queue/done
nvidia-smi --query-gpu=name,memory.total --format=csv
while [ ! -e queue/STOP ]; do
  next=$(ls queue/*.sh 2>/dev/null | sort | head -1)
  if [ -z "$next" ]; then sleep 30; continue; fi
  name=$(basename "$next" .sh)
  mv "$next" "queue/done/${name}.sh"
  echo "$(date +%F' '%T) start $name"
  SLURM_JOB_ID=$SLURM_JOB_ID bash "queue/done/${name}.sh" > "logs/${name}_${SLURM_JOB_ID}.out" 2>&1
  rc=$?
  echo "$(date +%F' '%T) end $name exit $rc"
done
rm -f queue/STOP
echo "$(date +%F' '%T) worker stopped"
