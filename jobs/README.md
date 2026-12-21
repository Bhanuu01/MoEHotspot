# Cluster job scripts

One script per experiment, for the NYU Torch GPU nodes (account and paths inside). Up to section 127 a script was
copied with the Python files to the cluster working directory (`/scratch/$USER/moehotspot`) and submitted from there,
writing `logs/<name>_<jobid>.*`. From section 128 on every job runs from a snapshot folder of one commit
(`/scratch/$USER/moehotspot_<commit>`, made by `tools/snapshot.sh` or `git archive`, with `logs`, `venv` and the caches linked
to the main folder) and is submitted with `--export=ALL,WORK=$PWD`; its folder is `logs/<name>_<commit>`. Results were copied
into `results/`. The log section that used each script names it.

- `run_worker.sbatch`: one long allocation that runs queued scripts from `queue/` back to back
  (used from section 104 on; that folder is not kept); `queue_final/` holds the scripts of the final-numbers refresh.
- Kernel development, sections 94-106 (results in `results/<name>_<jobid>/`): `run_fused_tune.sbatch` (94), `run_big_batch.sbatch`
  and `run_rows_sweep.sbatch` (96-97), `run_path_timing.sbatch` (97-98), `run_report_layer.sbatch` (99), `run_ablation.sbatch` (100; results archived), `run_limit128.sbatch`
  and `run_limit_split.sh` (102), `run_step_profile.sbatch` (103), `run_fused_tall.sbatch` and `run_fused_tall_resume.sh` (104),
  `run_small_fused.sbatch` (105), `run_final_check.sh` (106). The `.sh` ones ran from `queue/`. `run_fused_tall.sbatch`, `run_small_fused.sbatch`
  and `run_final_check.sh` copy a `staged/` kernel file that is not kept: run them at their own commits, not on the package.
- `run_worker_q.sbatch`: a second worker on its own queue folder (`QDIR`, default `queue2/`); `queue2/` holds the steps of job 26452627 (sections 115, 116, 118-120); `archive/queue2_hold/` holds a vLLM step that was never run.
- `run_gpu_port.sbatch`: re-tunes the Mixtral launch configs on a different GPU (uses `experiments/pick_launch_configs.py`); never used for a logged result. The package's own tuner is `experiments/moehotspot_tune.py`.
- `queue3/`: the step of job 26498699 (section 121: counting route sort default, re-measurement).
- `queue4/`: the step of job 26516031 (section 122: vLLM batch invariance) and the CPU-only sbatch of job 26520351 (section 124: weight entropy).
- `queue5/`: the steps of job 26528100 (`90_rl_mismatch.sh`, sections 125-126 pilot) and job 26539536 (`92_rl_study.sh`, section 127).
- `queue6/`: batch invariance on all 32 layers (`93_invariance.sh`); prepared, not run.
- `queue7/`: the package gate (`90`, stops the queue if it fails), the expanded and folded KV caches, exactness gate and speed (`94`), `generate()` as the baseline (`96`), real-text prompts (`97`) and vLLM's default MoE kernel per layer (`98`). Job 26977255 ran the gate (stress test exact, test errors fixed, §128); resubmitted as job 26981673. Copy `moehotspot/` and `tests/` to the cluster with the scripts.
- `queue8/`: Qwen3-30B-A3B, the second model (§129): tuning and exactness gate (`80`, stops the queue if it fails), speed (`81`), `generate()`, SonicMoE and the vLLM engine (`82`). Needs `tools/download_qwen3.sh` first. Job 26990179 stopped at the gate (prompt bug, §130); rerun as job 27024312.
- `queue9/`: the vLLM parts of `queue7` that failed on a C++ library (§130): a load gate (`90`), the engine on real text (`91`), vLLM's kernels per layer (`92`). Job 27023081, §132. Needs `tools/vllm_env.sh`.
- `queue10/`: the package gate on the audited code (`10`), then the breakdown of the one-pass vs decode mismatch by component for Mixtral (`20`) and Qwen3 (`30`, needs `tools/make_gsm8k_prompts.py logs/gsm8k_prompts_qwen.pt <Qwen folder>`). Run from a snapshot folder: `tools/snapshot.sh`, then submit with `WORK=<folder>`.
- `queue12/10_qwen_vllm_rest.sh`: vLLM processes 2 and 3 of section 133; they ran in job 27091196 instead (section 137).
- `queue11/`, `queue12/`: steps 2 and 3 of `docs/results_checklist.md` for Mixtral and Qwen3: `consistency.sh` runs the breakdown, the equality suites of every invariant mode with the stock control, FP64 error, tile sizes and speed. A step whose result file exists is skipped. Run from a snapshot folder.
- `queue13/`: step 4 of `docs/results_checklist.md` on OLMoE: tests and exactness gate (`10`, stops the queue if it fails), the training pilot (`20`, `grpo.sh`; commit 053d211; now in `queue14/`), then steps 2 and 3 for OLMoE (`30`). Job 27105659; the pilot ran out of memory and is now `queue14/`. Needs `logs/gsm8k_train.jsonl` and `logs/gsm8k_prompts_olmoe.pt`.
- `queue14/`: the corrected training pilot (`10`): the tests of `experiments/moe_grpo.py` on the GPU, then 20 steps of two arms.
- `queue15/`: SonicMoE and vLLM's CuteDSL kernel with their own tuning working: gate (`10`, stops the queue if a baseline is not tuned), single expert layers (`20`), decoding from the CUDA graph (`30`) and through `generate()` (`40`). Tables: `tools/fair_report.py`.
- `run_grpo.sbatch`: one seed of the training experiment, four arms (`grpo.sh` runs one arm); submit once per seed from a snapshot folder.
- `run_grpo_clipped_pilot.sbatch`, `run_grpo_clipped.sbatch`: step 6 of `docs/results_checklist.md`, the clipped objective: a pilot with the GPU tests, then one job per seed that starts only if the pilot passed.
- `run_olmoe_other_gpu.sbatch`: step 7 of `docs/results_checklist.md`, every exactness check on OLMoE on another GPU type.
- `run_router_ties.sbatch`: step 8 of `docs/results_checklist.md`, Qwen3 with its experts chosen from FP32 router logits.
- `run_other_gpu_diagnosis.sbatch`: step 7 again after its first run, the matmuls of one GPU type compared.
- `run_other_gpu_invariant.sbatch`: step 7, the invariant forward with our experts at every size on such a GPU.
- `run_olmoe_full.sbatch`: step 9 of `docs/results_checklist.md`, OLMoE tuned, gated and timed on one GPU type; vLLM on the H200 only. Step 13 ran it with `TUNED` (an earlier tuned setting), `BITS` (earlier bits that must not change) and `TESTS=1` (the package's tests first). Step 22 runs it on an H100 and a B200.
- `run_gpu_type.sbatch`: step 10, every exactness check of one model on one GPU type, and the bits for the comparison across types.
- `run_scale.sbatch`: step 11, sampler against trainer over more than a million tokens of one model.
- `run_sampler.sbatch`: step 12, `moehotspot.sample` against vLLM's two modes on one model.
- `run_stock_recorded.sbatch`: step 14, on an H200 stock recorded in a CUDA graph with either of its expert methods against ours, three models.
- `run_grpo_harder.sbatch`: step 15, stock and invariant training at learning rates 3e-6 and 1e-5, one seed per job.
- `steps.sh`: what the jobs of steps 16 to 22 share: each runs unattended, marks what is done and goes on there after an interruption.
- `run_energy.sbatch`, `run_scoring.sbatch`: step 16, energy against `generate()` on an H200, one model per job; scoring speed on an L40S and an A100, and OLMoE's speed again on the L40S.
- `run_grpo_long_pilot.sbatch`, `run_grpo_long.sbatch`: step 17, training with answers of up to 1,024 tokens: the pilot picks instruction and micro-batch, then one job per seed.
- `run_grpo_vllm.sbatch`: step 18, vLLM samples and Transformers trains on one GPU, one seed per job.
- `run_refill.sbatch`: step 19, rollouts with `slots` against groups and vLLM, one model per job.
- `run_longer.sbatch`: step 20, `generate()` with 256 and 1,024 new tokens, one model per job.
- `run_rows.sbatch`: step 21, batches above the A100's row limit.
- `run_package_check.sbatch`: the GPU tests on one GPU type after a change of the kernels; on an H200 the stress test too.
- `archive/`: scripts of experiments whose results are archived or superseded (sections 84-101; see `archive/README.md`).
