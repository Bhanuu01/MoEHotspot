# Cluster job scripts

One script per experiment, for the NYU Torch H200 nodes (account and paths inside). Copy the needed
script and the Python files to the cluster working directory (`/scratch/$USER/moehotspot`) and submit
from there, e.g. `sbatch run_report_layer.sbatch`; each writes `logs/<name>_<jobid>.*`, which were copied
into `results/<name>_<jobid>/`. The log section that used each script names it.

- `run_worker.sbatch`: one long allocation that runs queued scripts from `queue/` back to back
  (used from section 104 on); `queue_final/` holds the scripts of the final-numbers refresh.
- `run_worker_q.sbatch`: a second worker on its own queue folder (`QDIR`, default `queue2/`); `queue2/` holds the steps of job 26452627 (sections 115, 116, 118-120); `archive/queue2_hold/` holds a vLLM step that was never run.
- `run_gpu_port.sbatch`: re-tunes the launch configs on a different GPU (uses `pick_launch_configs.py`).
- `queue3/`: the step of job 26498699 (section 121: counting route sort default, re-measurement).
- `queue4/`: the step of job 26516031 (section 122: vLLM batch invariance) and the CPU-only sbatch of job 26520351 (section 124: weight entropy).
- `queue5/`: the steps of job 26528100 (`90_rl_mismatch.sh`, sections 125-126 pilot) and job 26539536 (`92_rl_study.sh`, section 127).
- `queue7/`: the package gate (`90`, stops the queue if it fails), the expanded and folded KV caches, exactness gate and speed (`94`), `generate()` as the baseline (`96`), real-text prompts (`97`) and vLLM's default MoE kernel per layer (`98`); prepared, not run. Copy `moehotspot/` and `tests/` to the cluster with the scripts.
- `archive/`: scripts of experiments whose results are archived or superseded (sections 84-101; see `archive/README.md`).
