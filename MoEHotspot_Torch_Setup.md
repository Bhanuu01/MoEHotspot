# MoEHotspot: HPC Setup and Experiment Log

This log records the commands run, the outputs observed, the scripts created, and the current next step. One-time Microsoft device-login PINs are intentionally omitted.

> Repository layout note (2026-12-12): job scripts (`run_*.sbatch`, `run_*.sh`, `queue_final/`) now live in `jobs/`; early diagnostic scripts in `tools/diagnostics/`; result folders superseded by later sections in `results/archive/` (see `results/README.md`). Paths below have been updated; job scripts are referred to by file name and are run from the cluster working directory.

## Current status (updated 2026-12-11)

- Hardware and model: one NVIDIA H200, real `mistralai/Mixtral-8x7B-Instruct-v0.1` in BF16, Hugging Face Transformers, greedy decoding. Earlier synthetic work used an A100 (Sections 7–19).
- Correctness: with BF16-rounded SiLU and FP32 route combine, a 512-token all-layer full forward is bit-exact versus stock (Section 55), and route-locked replay of every captured expert call matches stock exactly at the BF16 boundary (Sections 64, 73–77). Stock Transformers itself changes some expert IDs between repeated long-prompt runs (Sections 58–62), so route variation is reported against that stock-to-stock band.
- Short prompts (32 in, 32 out): adaptive-TC/grouped Triton is faster than stock eager Transformers from batch 3 upward (20–56% lower latency at batches 3–8, 3.7–4.5x throughput at 12–16), and slower at batches 1–2 (Sections 35–44).
- Long prompts with vectorized packing and tile (32,128,64): batch 4/prompt 128 is 27.8% faster with exact routes (reproduced, Section 76); batch 4/prompt 512 is 9.0% faster and batch 8/prompt 512 24.1% faster with route variation; batch 1/prompt 512 is 37% slower (Sections 74–77). Grouped prefill alone is still 1.3–2.1x slower than stock (Section 79).
- Open from Section 83: the `padded-fused` packer has not been run on a GPU.

**Current next step (plan of 2026-12-11):** remove host synchronization from the Triton MoE decode path and add a CUDA-graph decode benchmark with a static KV cache, measured against stock eager and stock `grouped_mm` Transformers baselines, with TTFT and TPOT reported separately (Section 84). Later steps: an expert-grouped small-M decode kernel, prefill dispatch to cuBLAS or larger tiles, a measured dispatch policy, and the final evaluation matrix.

## 1. Connect to NYU Torch

An initial hostname typo failed:

```text
ssh sa9876@torch.login.hpc.nyu.edu
ssh: Could not resolve hostname torch.login.hpc.nyu.edu
```

The correct login hostname is `login.torch.hpc.nyu.edu`:

```bash
ssh sa9876@login.torch.hpc.nyu.edu
```

The SSH login succeeded after Microsoft device authentication and opened a shell on `torch-login`.

Later, SSH reported that the login host key had changed. NYU Torch documentation says this can happen because the login hostname is load-balanced across multiple login nodes. A later connection also timed out, likely because the NYU VPN/network connection was unavailable or interrupted. The one-command options used for file transfer were:

```bash
scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  "<repo>/moe_correctness_smoke.py" \
  sa9876@login.torch.hpc.nyu.edu:/scratch/sa9876/moehotspot/
```

These options skip host-key verification for that transfer. NYU's Torch setup documentation describes these settings for its load-balanced login nodes. Access from off campus requires the NYU VPN or NYU network.

## 2. Check Slurm accounts and GPU allocation

Command:

```bash
my_slurm_accounts
```

Accounts listed:

- `torch_pr_1048_general`
- `torch_pr_1048_tandon_advanced`
- `torch_pr_1048_tandon_priority`
- `users`

Interactive A100 request used:

```bash
srun --account=torch_pr_1048_tandon_advanced --gres=gpu:1 --constraint=a100 \
  --cpus-per-task=4 --mem=16G --time=1:00:00 --pty /bin/bash
```

Observed allocations:

- Job `21921332` ran on `ga016`; its one-hour step was later cancelled at the time limit.
- Job `21928856` ran on `ga029`; a later `squeue -u "$USER"` showed no jobs, so this allocation had ended too.

The latest queue check was:

```bash
squeue -u "$USER"
```

It printed only the column headings and no jobs.

Additional GPU partitions/resources reported as available by the user:

| Partition | Resources |
| --- | --- |
| `interactive` | Interactive jobs |
| `n2c48m24` | CPU only |
| `c12m85-a100-1` | 1 × A100 40GB |
| `c24m170-a100-2` | 2 × A100 40GB |

Confirm the cluster and account before using these partition names; the successful Torch `srun` above used `--constraint=a100` and the `torch_pr_1048_tandon_advanced` account.

## 3. Check the default Python environment

Commands:

```bash
module avail python
module avail pytorch
module avail triton
which python
python --version
```

No Python, PyTorch, or Triton modules were listed. The default Python was:

```text
/share/apps/anaconda3/2025.06/bin/python
Python 3.13.5
```

Lmod printed a missing cache-file warning; it did not prevent checking Python.

The first import check failed because the default environment lacked PyTorch and Triton:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
python -c "import triton; print('Triton:', triton.__version__)"
```

Observed error: `ModuleNotFoundError: No module named 'torch'` and `ModuleNotFoundError: No module named 'triton'`.

## 4. Create the project virtual environment

Commands:

```bash
mkdir -p /scratch/$USER/moehotspot
python -m venv /scratch/$USER/moehotspot/venv
source /scratch/$USER/moehotspot/venv/bin/activate
python -m pip install --upgrade pip
```

The environment was created at `/scratch/sa9876/moehotspot/venv`; pip upgraded from `25.1.1` to `26.3`. Pip warned that it could not check for the latest version, but the upgrade succeeded.

The PyTorch installation command that was run inside the active virtual environment was:

```bash
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu134
```

Installation completed successfully with `torch-2.15.0+cu134`, `torchvision-0.29.2+cu134`, and `triton-3.9.0`.

## 5. Verify PyTorch, Triton, and the A100

The checks completed with:

```text
Torch: 2.15.0+cu134 CUDA build: 13.4
Triton: 3.9.0
CUDA available: True
GPU: NVIDIA A100-SXM4-80GB
GPU matmul OK: torch.Size([512, 512])
```

`nvidia-smi` reported an NVIDIA A100-SXM4-80GB and CUDA UMD version `13.3`. The installed PyTorch wheel reports CUDA build `13.4`; the GPU check and matrix multiplication both succeeded.

## 6. Copy project scripts from Mac to Torch

The scripts live in the local project folder:

```text
<repo>/
```

An attempt to run `scp` from the remote HPC shell failed because the Mac path does not exist on the HPC server. Run `scp` from **Mac Terminal** instead. Example used for the smoke-test script:

```bash
scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  "<repo>/moe_correctness_smoke.py" \
  sa9876@login.torch.hpc.nyu.edu:/scratch/sa9876/moehotspot/
```

The scripts are present in `/scratch/sa9876/moehotspot/`, as confirmed by running them there.

## 7. Tiny synthetic MoE correctness check

Script: `tools/diagnostics/moe_correctness_smoke.py`.

It compares a straightforward token-by-token PyTorch reference against a packed per-expert PyTorch path. It checks expert routing, gate values, expert computation, and output combination. This tiny case is for correctness only, not performance.

Command:

```bash
python tools/diagnostics/moe_correctness_smoke.py
```

Observed A100 output:

```text
Device: cuda
GPU: NVIDIA A100-SXM4-80GB
Input: tokens=11, hidden=16, intermediate=24
Routing: experts=4, top_k=2, packed counts=[5, 7, 8, 2]
Max absolute output error: 6.104e-05
PASS: routing, packing, expert computation, and output combination agree.
```

## 8. Mixtral-shaped single-layer correctness check

Script: `tools/diagnostics/moe_mixtral_layer_correctness.py`.

This uses synthetic BF16 weights with one layer shaped like Mixtral 8x7B: 8 experts, top-2 routing, hidden size 4096, intermediate size 14336, and 16 tokens. It is still not a real Mixtral checkpoint or a performance benchmark.

Command:

```bash
python tools/diagnostics/moe_mixtral_layer_correctness.py
```

Observed A100 output:

```text
GPU: NVIDIA A100-SXM4-80GB
Dtype: torch.bfloat16
Layer: tokens=16, hidden=4096, intermediate=14336, experts=8, top_k=2
Packed tokens per expert: [1, 8, 4, 2, 5, 4, 4, 4]
Max absolute output error: 0.000e+00
PASS: Mixtral-shaped routing, packing, expert computation, and combine.
```

## 9. Fixed Triton grouped-GEMM baseline

Script: `moe_fixed_triton_baseline.py`.

The script implements a first fixed Triton grouped-GEMM prototype. PyTorch performs routing and packing; Triton performs grouped gate/up and down projections; PyTorch combines expert outputs. The script checks output against a PyTorch reference and then times the complete path. This is a prototype, not yet a validated or optimized result.

The first attempt used:

```bash
python moe_fixed_triton_baseline.py --tokens 16 --iterations 20
```

That attempt failed before Triton compiled the kernel because it tried to create its cache under `/home/sa9876/.triton` and received:

```text
OSError: [Errno 122] Disk quota exceeded: '/home/sa9876/.triton'
```

This was a home-directory quota error, not a kernel correctness or compilation error. The successful rerun used a scratch cache:

```bash
mkdir -p /scratch/$USER/moehotspot/triton_cache
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
python moe_fixed_triton_baseline.py --tokens 16 --iterations 20
```

Observed output on `ga001`:

```text
GPU: NVIDIA A100-SXM4-80GB
BF16 Mixtral-shaped layer; tokens=16; experts=8; top_k=2
Packed rows per expert: [5, 5, 5, 2, 4, 6, 3, 2]
Max absolute error vs PyTorch reference: 1.315e-02
Full fixed-path latency median: 4.360 ms
PASS: fixed grouped-GEMM output matches the PyTorch reference.
Note: this is synthetic data and the first baseline implementation, not an optimized result.
```

The output passed the script's configured numerical tolerance (`atol=2e-2`, `rtol=2e-2`). The measured 4.360 ms is for one synthetic workload with 16 tokens; it includes routing, packing/metadata setup, Triton expert projections, and output combination. It is not yet a real-model result or a comparison against the adaptive implementation.

### Fixed-path token-count sweep

After setting the Triton cache to scratch and explicitly keeping FP fusion enabled, this sweep was run on `ga001`:

```bash
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
export TRITON_DEFAULT_FP_FUSION=1
for tokens in 1 4 16 64 256; do
  echo "=== tokens=$tokens ==="
  python moe_fixed_triton_baseline.py --tokens "$tokens" --iterations 20
done
```

All five cases passed the correctness check. Results:

| Tokens | Packed rows per expert | Max absolute error | Full fixed-path median |
| ---: | --- | ---: | ---: |
| 1 | `[0, 1, 1, 0, 0, 0, 0, 0]` | `1.244e-02` | 3.169 ms |
| 4 | `[1, 1, 1, 1, 1, 0, 2, 1]` | `1.244e-02` | 4.140 ms |
| 16 | `[5, 5, 5, 2, 4, 6, 3, 2]` | `1.315e-02` | 4.356 ms |
| 64 | `[19, 14, 20, 21, 12, 16, 13, 13]` | `1.432e-02` | 4.593 ms |
| 256 | `[71, 60, 61, 70, 65, 62, 60, 63]` | `1.562e-02` | 6.194 ms |

These are preliminary measurements from one synthetic random-router setup per token count. They show that the path runs correctly over several shapes, but do not yet show whether adaptive dispatch helps. The route counts are mostly balanced at larger token counts. Controlled skewed routing and a direct fixed-versus-alternative comparison are still needed. Timings are medians of 20 iterations after 5 warmups; compilation and weight initialization are outside the timed region.

### Controlled routing modes added

The local `moe_fixed_triton_baseline.py` has now been extended with `--routing random`, `--routing balanced`, and `--routing skewed`. The balanced profile spreads assignments round-robin across experts. The skewed profile sends every token to expert 0 plus one rotating secondary expert. For controlled profiles, expert IDs and 0.6/0.4 gate weights are precomputed and supplied identically to the PyTorch reference and Triton path. The timed controlled path excludes router/top-k selection, so compare it only with another kernel path using those same precomputed routes. The default `random` mode preserves the prior end-to-end route-and-compute timing.

The updated script was copied to Torch and run on the A100 with:

```bash
for tokens in 16 64 256; do
  for routing in balanced skewed; do
    echo "=== tokens=$tokens routing=$routing ==="
    python moe_fixed_triton_baseline.py --tokens "$tokens" --routing "$routing" --iterations 20
  done
done
```

The controlled run was then completed on `ga001` in Slurm job `21984172`. All six cases passed. The fixed expert-path timings exclude route selection because route IDs and gate weights were precomputed:

| Tokens | Profile | Packed rows per expert | Max absolute error | Fixed expert-path median |
| ---: | --- | --- | ---: | ---: |
| 16 | balanced | `[4, 4, 4, 4, 4, 4, 4, 4]` | `1.250e-02` | 4.246 ms |
| 16 | skewed | `[16, 3, 3, 2, 2, 2, 2, 2]` | `1.328e-02` | 4.265 ms |
| 64 | balanced | `[16, 16, 16, 16, 16, 16, 16, 16]` | `1.250e-02` | 4.314 ms |
| 64 | skewed | `[64, 10, 9, 9, 9, 9, 9, 9]` | `1.328e-02` | 4.429 ms |
| 256 | balanced | `[64, 64, 64, 64, 64, 64, 64, 64]` | `1.250e-02` | 6.021 ms |
| 256 | skewed | `[256, 37, 37, 37, 37, 36, 36, 36]` | `1.250e-02` | 6.265 ms |

The skewed cases were slightly slower in these runs, but this single synthetic setup is not enough to conclude that routing skew has little effect. The next comparison should run a specialized small-workload path and the fixed grouped path with identical precomputed routes, then repeat measurements and report medians/spread.

Triton also printed this warning:

```text
TRITON_DEFAULT_FP_FUSION is unset: defaulting to FP fusion ENABLED for backward compatibility in Triton 3.9.
```

Record the fusion setting for future comparisons; set `TRITON_DEFAULT_FP_FUSION=1` explicitly to retain this behavior and silence the warning. `TRITON_CACHE_DIR` must also be set again in each new shell/job unless added to a shell startup file.

## 10. Historical status snapshot (2026-11-09; superseded by the current status above)

- Tiny and Mixtral-shaped synthetic correctness checks passed on Torch A100.
- Fixed grouped-GEMM baseline and experimental small-GEMV both ran on A100. Padded packing remains the default after compact packing showed no consistent benefit.
- Three-repeat sweeps at 6–15 tokens suggest a crossover between 12 and 13 tokens for the tested synthetic shape and A100. Results and caveats are in Sections 16–18.
- A local `--execution adaptive` mode selects small-GEMV for at most 12 tokens and grouped GEMM above 12. The updated 20 KB script was copied successfully to `/scratch/sa9876/moehotspot/` through the DTN, but adaptive execution has not yet been verified on Torch.
- One A100 was observed as `NVIDIA A100-SXM4-80GB`. A two-GPU allocation and the memory of both GPUs have not yet been confirmed.
- The model-level target is Mixtral 8x7B Instruct. No real checkpoint, full Transformer inference, or online serving benchmark has been run yet.

**Next step at that time (superseded):** request two A100s with the active `torch_pr_1048_tandon_priority` account, verify both cards with `nvidia-smi`, then run the adaptive boundary check in Section 22. The user later obtained an H200 allocation and ran the real Mixtral inference documented in the current status and Section 23.

## 11. Revised fixed grouped-GEMM baseline, numerical diagnostics, and A100 runs (2026-11-07)

### What changed in the source

The revised local source file is `moe_fixed_triton_baseline.py`. It remains a fixed-block (`BM=16`) grouped-GEMM baseline, not the adaptive/specialized kernel. PyTorch prepares route IDs, packs token rows by expert, and combines expert outputs; Triton computes the concatenated gate/up projection, SwiGLU, and down projection. The concatenated gate/up weight tensor is now built once during setup, outside the timed invocation.

The script now reports three sets of errors using max absolute error, RMS error, and relative L2 error: Triton BF16 output versus the BF16 PyTorch reference; Triton BF16 output versus an FP32 reference using the same BF16 inputs, weights, route IDs, and gates; and BF16 PyTorch versus that FP32 reference. The assertion remains `atol=2e-2, rtol=2e-2` and is labeled provisional. This diagnostic helps separate Triton implementation error from expected BF16 rounding, but the tolerance still needs justification across more seeds/shapes and should not be called a final numerical standard.

### Transfer and version confirmation

From the Mac, the updated file was copied to Torch's data-transfer node with:

```bash
scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  "<repo>/moe_fixed_triton_baseline.py" \
  sa9876@dtn.torch.hpc.nyu.edu:/scratch/sa9876/moehotspot/
```

The transfer completed at 100%. On Torch, this confirmed that the new FP32 diagnostic was in the copied script:

```bash
grep -n "BF16 Triton vs FP32 reference" /scratch/$USER/moehotspot/moe_fixed_triton_baseline.py
```

It printed line `391` at the time of the check. The local source file is the version of record; if edited again, repeat the transfer before running on Torch.

### Allocation issue and recovery

Slurm job step `22188407.0` on `ga006` was canceled after reaching its time limit. After returning to the login node, the script raised `RuntimeError: This Triton baseline requires a CUDA GPU allocation.` This is expected on a login node: Triton execution requires a GPU allocation. A new interactive A100 allocation was requested and granted as job `22198453` on `ga010`; the successful measurements below were run there. MFA/device PINs are intentionally not recorded in this log.

The allocation command was:

```bash
srun --account=torch_pr_1048_tandon_advanced --gres=gpu:1 --constraint=a100 \
  --cpus-per-task=4 --mem=16G --time=1:00:00 --pty /bin/bash
```

### Environment and commands used on the allocated GPU node

```bash
cd /scratch/$USER/moehotspot
source /scratch/$USER/moehotspot/venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
export TRITON_DEFAULT_FP_FUSION=1
```

The explicit fusion setting preserves the Triton 3.9 behavior used for these runs. Commands for the five reported cases:

```bash
python moe_fixed_triton_baseline.py --tokens 128 --iterations 50 --routing balanced
python moe_fixed_triton_baseline.py --tokens 128 --iterations 50 --routing skewed
python moe_fixed_triton_baseline.py --tokens 128 --iterations 50 --routing random
python moe_fixed_triton_baseline.py --tokens 512 --iterations 50 --routing balanced
python moe_fixed_triton_baseline.py --tokens 512 --iterations 50 --routing skewed
```

All were synthetic BF16 Mixtral-shaped workloads with 8 experts and top-2 routing on an NVIDIA A100-SXM4-80GB. Each run reported a median over 50 measured iterations after warmups. The three controlled profiles use precomputed routes and gates, so their reported timing is the fixed MoE path with routing decisions excluded. The random profile measures the full path, including route calculation. These values are end-to-end script timings (CPU packing/metadata work and synchronization as well as GPU work); they are not isolated kernel-only timings.

### Results

`Max abs / RMS / rel. L2` is the reported error tuple. Counts are packed rows per expert.

| Tokens | Routing | Packed rows per expert | Triton vs BF16 PyTorch | Triton vs FP32 ref. | BF16 PyTorch vs FP32 ref. | Median latency |
| ---: | --- | --- | --- | --- | --- | ---: |
| 128 | balanced | `[32, 32, 32, 32, 32, 32, 32, 32]` | `1.250e-02 / 2.401e-03 / 5.593e-03` | `7.379e-03 / 1.511e-03 / 3.519e-03` | `1.120e-02 / 2.012e-03 / 4.687e-03` | 2.823 ms, precomputed routes |
| 128 | skewed | `[128, 19, 19, 18, 18, 18, 18, 18]` | `1.328e-02 / 2.386e-03 / 5.551e-03` | `7.596e-03 / 1.508e-03 / 3.509e-03` | `1.001e-02 / 2.002e-03 / 4.657e-03` | 2.992 ms, precomputed routes |
| 128 | random | `[34, 34, 41, 32, 28, 32, 32, 23]` | `1.432e-02 / 2.467e-03 / 5.549e-03` | `9.644e-03 / 1.553e-03 / 3.492e-03` | `1.161e-02 / 2.073e-03 / 4.663e-03` | 3.052 ms, full path |
| 512 | balanced | `[128, 128, 128, 128, 128, 128, 128, 128]` | `1.328e-02 / 2.396e-03 / 5.576e-03` | `8.741e-03 / 1.506e-03 / 3.503e-03` | `9.685e-03 / 2.008e-03 / 4.673e-03` | 6.341 ms, precomputed routes |
| 512 | skewed | `[512, 74, 73, 73, 73, 73, 73, 73]` | `1.328e-02 / 2.397e-03 / 5.576e-03` | `8.366e-03 / 1.507e-03 / 3.506e-03` | `1.042e-02 / 2.008e-03 / 4.672e-03` | 7.189 ms, precomputed routes |

All five cases passed the script's provisional BF16 assertion. Triton relative L2 error versus FP32 reference was about `3.49e-3` to `3.52e-3` (0.349%–0.352%) in these runs, while BF16 PyTorch versus FP32 was about `4.66e-3` to `4.69e-3` (0.466%–0.469%). This suggests the Triton output is close to the FP32 reference for these fixed routes; it is not a general accuracy guarantee. Both paths use the same selected routes and gates, so this check evaluates expert computation and output combination, not differences in FP32 router decisions.

At these settings, the skewed controlled cases were slower than balanced by 0.169 ms at 128 tokens and 0.848 ms at 512 tokens. These are single-run-set observations on synthetic inputs, not a statistically established result. The 128-token random full-path latency should not be compared directly with the controlled timings because it also includes router work.

### Interpretation at the time of this baseline run

These fixed grouped-GEMM measurements established a correctness and timing reference for the synthetic layer. They did not establish a speedup or the benefit of adaptivity. The next steps recorded here—adding a small-workload kernel and comparing it with fixed grouped GEMM—were completed in Sections 14–18. The numerical tolerance remains provisional and still needs broader validation across seeds and shapes.

## 12. Compact packing comparison path added

The local `moe_fixed_triton_baseline.py` now accepts `--packing padded` (the existing default) and `--packing compact`. Padded mode reserves complete `BLOCK_M` row tiles for each expert. Compact mode stores only the routed token rows and uses compact per-expert offsets. Both modes still use the same fixed `BLOCK_M=16` grouped Triton GEMM, so this comparison isolates the effect of row storage and packing overhead; it is not yet the specialized small-workload kernel or adaptive dispatch.

At this stage, the next experiment was to transfer the updated script to Torch and compare both packing modes on identical seeded workloads. The command used was:

```bash
for tokens in 16 128 512; do
  for routing in balanced skewed; do
    for packing in padded compact; do
      echo "=== tokens=$tokens routing=$routing packing=$packing ==="
      python moe_fixed_triton_baseline.py --tokens "$tokens" \
        --routing "$routing" --packing "$packing" --iterations 50
    done
  done
done
```

That comparison was completed in Section 13. It found no consistent benefit for compact packing, so padded packing remains the default. The subsequent small-GEMV and adaptive experiments are recorded in Sections 14–19.

## 13. A100 padded-versus-compact packing sweep (2026-11-07)

The user ran the Section 12 sweep on `ga010`. An initial `srun` step was cancelled while the job was already completing, but the subsequent commands ran successfully and every case reported the NVIDIA A100-SXM4-80GB. All 12 runs passed the provisional correctness check. Each latency is the script's median over 50 iterations; routes were precomputed, and timings include host-side Python packing/metadata work and synchronization as well as GPU execution.

| Tokens | Routing | Padded median | Compact median | Compact vs padded |
| ---: | --- | ---: | ---: | ---: |
| 16 | balanced | 2.375 ms | 2.374 ms | 0.04% faster |
| 16 | skewed | 2.384 ms | 2.374 ms | 0.42% faster |
| 128 | balanced | 2.879 ms | 2.873 ms | 0.21% faster |
| 128 | skewed | 3.012 ms | 3.049 ms | 1.23% slower |
| 512 | balanced | 6.968 ms | 6.934 ms | 0.49% faster |
| 512 | skewed | 6.632 ms | 7.225 ms | 8.94% slower |

Interpretation: compact packing does not show a consistent latency benefit in this sweep. The first five differences are small; the 512-token skewed result favors padded packing, but this is a single run set without per-iteration spread or paired-order repetition. Do not claim a speedup or infer that skew itself helps/hurts from these measurements. Both paths use the same BLOCK_M=16 grouped GEMM; compact packing is only a layout/packing comparison, not the proposed specialized small-workload kernel. Keep padded packing as the default for now.

At the time, the planned next step was a genuinely different small-M expert kernel; that kernel and its comparisons are documented in Sections 14–18.

## 14. Experimental small-M GEMV path added locally

The local `moe_fixed_triton_baseline.py` now accepts `--execution small-gemv`. This candidate launches one Triton program for each routed token row and output-feature tile, computes dot products with an FP32 SIMT reduction, and avoids sorting/padding rows by expert. It uses the same routes, gate values, weights, SwiGLU, output accumulation, and correctness diagnostics as the grouped path. The grouped path remains the default and performance reference. The small-GEMV candidate is limited to at most 16 input tokens because its work scales with routed rows and it is intended only for the small-M regime.

When first added, this was an unvalidated research candidate. It trades the grouped path's matrix-multiply reuse for less row sorting and packing. The subsequent A100 smoke run and direct comparisons are recorded in Sections 15–18.

First do a short smoke run on an allocated A100:

```bash
python moe_fixed_triton_baseline.py --tokens 1 --routing balanced --execution small-gemv --iterations 5
```

If it compiles and passes the provisional correctness check, compare both execution paths on identical seeded configurations:

```bash
for tokens in 1 4 16; do
  for routing in balanced skewed; do
    for execution in grouped small-gemv; do
      echo "=== tokens=$tokens routing=$routing execution=$execution ==="
      python moe_fixed_triton_baseline.py --tokens "$tokens" --routing "$routing" --execution "$execution" --iterations 20
    done
  done
done
```

Use the same allocation, environment, and run order for each pair. Record compile/runtime failures and all numerical metrics; the BF16 tolerance remains provisional. The timing is still host wall-clock with synchronization, so it is end-to-end path timing rather than isolated kernel timing.

## 15. Small-M GEMV smoke run passed on A100 (2026-11-07)

The updated script was present on Torch and ran on `ga005` with an NVIDIA A100-SXM4-80GB. Command:

```bash
python moe_fixed_triton_baseline.py --tokens 1 --routing balanced --execution small-gemv --iterations 5
```

It compiled and passed the provisional correctness assertion. With one token and top-2 routing, the two assignments went to different experts. Errors (max absolute / RMS / relative L2) were:

- Small-GEMV vs BF16 PyTorch: `9.375e-03 / 2.356e-03 / 5.779e-03`.
- Small-GEMV vs FP32 reference: `6.121e-03 / 1.469e-03 / 3.602e-03`.
- BF16 PyTorch vs FP32 reference: `6.923e-03 / 2.031e-03 / 4.982e-03`.

The reported median was `0.609 ms` for the precomputed-route MoE path, over only 5 timed iterations after 5 warmups. This is a smoke result, not a performance comparison: a grouped-path run at the same token count and exact seed/routes is still required. The timing uses host wall-clock plus CUDA synchronization, and the tolerance is provisional.

The PASS text in the local script was corrected after this smoke run to name the selected execution path instead of always saying grouped GEMM. This message-only correction does not change kernel behavior; transfer the revised local script before later runs if you want the corrected label in Torch output.

That paired comparison was completed and is recorded in Section 16.

## 16. Initial grouped-versus-small-GEMV comparison (2026-11-07)

The user ran the Section 14 paired sweep on `ga005` (NVIDIA A100-SXM4-80GB). All 12 cases passed the provisional BF16 correctness assertion. The grouped and small-GEMV cases use the same seed, synthetic tensors, controlled routes, and gates for each token-count/routing pair. Each number is a median of 20 host-wall-clock measurements after 5 warmups, including Python work and CUDA synchronization; no per-run spread was captured.

| Tokens | Routing | Grouped path | Small-GEMV path | Faster path |
| ---: | --- | ---: | ---: | --- |
| 1 | balanced | 0.996 ms | 0.601 ms | small-GEMV (39.7% lower) |
| 1 | skewed | 0.999 ms | 0.601 ms | small-GEMV (39.8% lower) |
| 4 | balanced | 2.318 ms | 1.812 ms | small-GEMV (21.8% lower) |
| 4 | skewed | 1.643 ms | 1.270 ms | small-GEMV (22.7% lower) |
| 16 | balanced | 2.322 ms | 2.818 ms | grouped (21.4% lower) |
| 16 | skewed | 2.319 ms | 2.813 ms | grouped (21.3% lower) |

The small-GEMV candidate passed correctness and was faster at 1 and 4 tokens; grouped GEMM was faster at 16 in both tested routing profiles. This suggests a batch-size crossover somewhere between 4 and 16 tokens for these exact synthetic dimensions and this A100. It does not yet justify an adaptive threshold: these are single process-level runs, there is no dispersion/alternating-order analysis, and the timer includes host packing/dispatch work as well as GPU execution. The old Torch copy prints a stale PASS phrase saying grouped GEMM even for small-GEMV; execution mode in the same output confirms which path ran, so this is a label issue, not a correctness failure.

The intermediate-size repeated sweep was completed in Section 17. Its result justified testing the boundary more closely, which was done in Section 18.

## 17. Repeated crossover sweep at 6, 8, and 12 tokens (2026-11-07)

The user ran the intermediate sweep on `ga005` (NVIDIA A100-SXM4-80GB), testing balanced and skewed routing, three repetitions per configuration, and alternating execution order. All 36 invocations passed the provisional BF16 correctness assertion. Timing values below are the arithmetic means of the three process-level medians (each process median is over 20 host-wall-clock measurements after 5 warmups); they are not pooled sample medians or confidence intervals.

| Tokens | Routing | Grouped mean | Small-GEMV mean | Small-GEMV latency reduction |
| ---: | --- | ---: | ---: | ---: |
| 6 | balanced | 2.315 ms | 1.842 ms | 20.4% |
| 6 | skewed | 2.119 ms | 1.634 ms | 22.9% |
| 8 | balanced | 2.306 ms | 1.928 ms | 16.4% |
| 8 | skewed | 2.308 ms | 1.885 ms | 18.3% |
| 12 | balanced | 2.326 ms | 2.222 ms | 4.5% |
| 12 | skewed | 2.325 ms | 2.194 ms | 5.6% |

Small-GEMV won in every repeated case, and the win was consistent across the two routing profiles. Its advantage narrowed substantially at 12 tokens. Combined with the earlier single-run 16-token result, where grouped GEMM was about 21% faster, this places the likely crossover between 12 and 16 tokens for this shape and A100. The current evidence supports testing a provisional dispatch boundary (small-GEMV through 12 tokens, grouped GEMM from 16 upward), but it does not identify the exact crossover or establish generalization beyond this synthetic setup.

The execution order alternated across the three repetitions, which reduces systematic order bias, but the log records only one median per process rather than raw timing samples. The measured path includes Python-side routing/packing and CUDA synchronization with routing decisions precomputed; it is not isolated GPU-kernel latency. Numerical errors remained small and comparable between the implementations (roughly `3.52e-3` to `3.57e-3` relative L2 against the FP32 reference for this sweep), while the `atol=2e-2, rtol=2e-2` assertion remains provisional. The old Torch script's PASS message still says "fixed grouped-GEMM" on small-GEMV runs; the printed execution field identifies the actual path, so this is a stale message label only.

The 13–15-token refinement and provisional dispatcher were completed in Sections 18–19. Validation on Torch and held-out/model-level tests remain open; see the current status in Section 10 and the plan in Section 21.

## 18. Crossover refinement at 13–15 tokens (2026-11-07)

The first pasted Torch session ended with a broken SSH connection during the third repetition at 15 tokens. The user then reran the four missing 15-token cases in a separate logged command (`moe_crossover_15_retry_20261107_183039.log`). All four passed the provisional BF16 check, completing the planned three repetitions for tokens 13, 14, and 15. The first command appears to have had a typo in its initial assignment (`xlog_file` instead of `log_file`); the retry saved its output successfully.

Values are arithmetic means of three process-level medians. Each process median is over 20 host-wall-clock measurements after 5 warmups.

| Tokens | Routing | Grouped mean | Small-GEMV mean | Faster path |
| ---: | --- | ---: | ---: | --- |
| 13 | balanced | 2.322 ms | 2.361 ms | grouped (1.6% lower) |
| 13 | skewed | 2.323 ms | 2.349 ms | grouped (1.1% lower) |
| 14 | balanced | 2.320 ms | 2.486 ms | grouped (6.7% lower) |
| 14 | skewed | 2.323 ms | 2.481 ms | grouped (6.4% lower) |
| 15 | balanced | 2.325 ms | 2.652 ms | grouped (12.3% lower) |
| 15 | skewed | 2.333 ms | 2.647 ms | grouped (11.9% lower) |

The results suggest the crossover falls between 12 and 13 tokens for this synthetic shape on this A100. The 13-token grouped advantage is small, so keep the dispatch boundary at 12 conservatively and validate it with more seeds and input shapes. The 14- and 15-token grouped advantage is larger and consistent across routing profiles. These are host-plus-GPU timings with precomputed routing, not isolated kernel times.

The crossover evidence supports a provisional adaptive dispatcher using small-GEMV for at most 12 tokens and grouped GEMM above 12 for this tested shape and A100. The local source includes `--execution adaptive` with this policy; it was later copied to Torch on 2026-11-09, but the adaptive mode has not yet been run there. Keep the threshold configurable: these experiments use one synthetic shape and one GPU. The measurements are host-plus-GPU timings with precomputed routing rather than isolated kernel times.

## 19. Provisional adaptive dispatch added locally (2026-11-07)

Added `--execution adaptive` to `moe_fixed_triton_baseline.py`. It selects small-GEMV at batch sizes up to 12 tokens and grouped GEMM above 12, based on the repeated A100 sweep. The chosen path appears in the status and PASS lines. Existing `grouped` and `small-gemv` options remain available for direct comparison. This is a batch-size-only policy; it does not inspect expert histogram/skew, and its threshold is specific to the current synthetic shape/GPU evidence.

The source had not been executed when this entry was first written; it was later copied to Torch through the DTN. Current verification status and the command to run are recorded in Sections 10 and 22. Correctness tolerances remain provisional.

## 20. Project plan revised from submission feedback (2026-11-09)

The project will treat GPU memory capacity as available and focus the core contribution on adaptive expert execution and end-to-end inference. Record the actual GPU type/count and model placement in every report; if using the full Mixtral model, confirm the allocated GPU memory and parallelism can hold it. Existing A100 results are only synthetic one-layer microbenchmarks with precomputed routes, so they establish an initial crossover but do not yet demonstrate model-level gains.

### Phase A: establish a trustworthy adaptive baseline

1. The updated script is already on Torch. Verify its `--execution adaptive` path at 12, 13, and 16 tokens, including balanced and skewed routing; confirm path labels and correctness.
2. Keep fixed grouped GEMM as the reference path. Run paired, alternating-order repetitions for a broader batch-size range spanning decode-like small batches and prefill-like larger batches. Keep tensor shapes, seeds, routes, gates, dtype, warmups, and timing boundaries identical within each pair.
3. Record full MoE-layer latency including routing, metadata/packing, expert computation, and weighted output combine. Also measure dispatch, packing, and kernel components separately where timing can be collected without changing the main path. Report medians and dispersion across runs, not one timing per case.

### Phase B: define and validate the dispatch criterion

Start with the measured batch-size threshold: small-GEMV through 12 tokens and grouped GEMM above 12 for the current shape and A100. Treat it as a hypothesis, not a universal constant. Compare the best fixed path with adaptive across all workloads, including dispatch overhead. Because the current dispatcher uses token count known before GPU work, it avoids reading expert counts back to the CPU. Test whether routing imbalance changes the winning path; only add routing-statistics-based dispatch if the statistics can be obtained cheaply enough to preserve the gain. A policy is accepted only when its end-to-end latency beats the best fixed path across repeated trials, including the dispatch and packing work it causes.

### Phase C: model-level evaluation

Integrate the selected expert path into an end-to-end MoE inference run. Evaluate realistic prompt/prefill and autoregressive decode workloads over multiple batch/request sizes. Compare the fixed grouped baseline with adaptive using the same model, weights, precision, prompts, generation settings, and hardware placement. Report end-to-end latency (including time-to-first-token and inter-token latency), throughput, and output quality/numerical agreement. Run enough repeated requests to report medians and tail latency; exclude one-time compilation and model loading from steady-state latency but report startup separately.

### Phase D: report the contribution and limitations

Present the dispatch rule, how its threshold was selected, the full-path overhead breakdown, and model-level latency/throughput results. Include correctness and output-quality checks, hardware/model configuration, and negative results. Do not claim an inference speedup from the synthetic one-layer benchmark alone. All three group members remain jointly responsible for the adaptive algorithm; implementation, measurement, and analysis tasks should be shared, with rotating leads rather than isolated ownership of the core algorithm.

### Immediate next actions

1. Request two A100 GPUs using the active Tandon allocation and confirm each GPU model and memory with `nvidia-smi`.
2. Run the uploaded adaptive script at 12, 13, and 16 tokens for balanced and skewed routes.
3. Integrate the custom path into one real Mixtral MoE layer and compare its output to the standard implementation.
4. If layer-level correctness holds, evaluate full Mixtral on interactive serving workloads: prefill prompts of 128, 512, and 2048 tokens with 1 or 4 concurrent requests; decode with 1, 4, 8, 12, and 16 active requests; then a mixed staggered-arrival workload. Record the actual per-layer token-row count `T` because continuous batching and chunked prefill mean T is not always the number of requests.
5. Compare fixed grouped GEMM with adaptive under identical model, prompts, precision, GPU placement, and scheduler settings. Report TTFT, inter-token latency/TPOT, request and output-token throughput, p50/p95 latency, correctness/output agreement, and peak memory. Keep the threshold provisional until these end-to-end results support it.

## 21. Resource and model choice confirmed (2026-11-09)

This section records the plan as of 2026-11-09. Its two-A100 resource recommendation was superseded on 2026-11-10 when the user successfully loaded the BF16 Mixtral checkpoint on a single H200; see the current status and Section 23.

The user confirmed access to 80-GB A100 GPUs. The earlier Torch run reported `NVIDIA A100-SXM4-80GB`, and the latest local adaptive script was successfully copied to `/scratch/sa9876/moehotspot/` through the DTN. Plan for a two-GPU allocation, then verify both devices with `nvidia-smi`; available A100 cards must be checked individually because the public cluster resource list does not state per-card VRAM for every A100.

Primary model-level target: `mistralai/Mixtral-8x7B-Instruct-v0.1`. Its published architecture matches the synthetic prototype dimensions (8 experts, top-2 routing, hidden size 4096, intermediate size 14336), minimizing changes needed to validate the kernel in a real MoE layer. Mistral lists about 94 GB of BF16 weights, so two 80-GB A100 GPUs should provide sufficient aggregate memory, subject to per-GPU placement, runtime overhead, context length, and batch size.

The immediate actions and realistic prefill/decode workload matrix are maintained in Section 20 to avoid duplicating the live checklist here.

## 22. Experiment rationale, code behavior, commands, and interpretation

This section connects the experiment tables above to the question each experiment was designed to answer. It is intended as a readable explanation of the work, not just a run log.

### Project hypothesis

For an MoE layer, each token is routed to only a subset of experts. With 8 experts and top-2 routing, a batch of `T` input tokens creates `2T` token-to-expert assignments. If an expert receives `M_e` rows, its gate/up computation is approximately a matrix multiply of shape `[M_e, 4096] x [4096, 14336]`; the down projection maps `[M_e, 14336] x [14336, 4096]` back to the hidden width. The sum of all expert row counts is `2T`, but their distribution can be balanced or skewed.

The key hypothesis is about `M_e`, the number of rows an expert processes. Grouped matrix-matrix multiplication (GEMM) should use the GPU efficiently when there are enough rows to amortize packing and setup. When each expert sees only a few rows, sorting and packing may cost more than they save, and a small-M matrix-vector-style (GEMV) kernel may be better. The crossover can depend on token count, number of experts, top-k, feature widths, routing imbalance, GPU, and the overhead of dispatching and packing.

### Original Mixtral inference flow

Mixtral is a decoder-only Transformer. Each transformer block performs causal self-attention and then a sparse MoE feed-forward block, with normalization and residual additions around the sublayers. The MoE routing occurs inside each layer; it is not a single global choice for the whole model. The original paper describes 8 feed-forward experts per layer and top-2 routing per token at each layer. The two selected expert outputs are combined using the router's selected weights. See the [Mixtral of Experts paper](https://arxiv.org/abs/2401.04088) and [Hugging Face Mixtral model documentation](https://huggingface.co/docs/transformers/en/model_doc/mixtral).

```mermaid
flowchart TD
    A[Prompt text] --> B[Tokenizer produces token IDs]
    B --> C[Token embeddings become hidden vectors]
    C --> D
    subgraph D[Repeat for each Transformer block]
        E[Normalize hidden vectors] --> F[Causal self-attention]
        F --> G[Add attention output to residual stream]
        G --> H[Normalize hidden vectors]
        H --> I[Router scores 8 experts per token]
        I --> J[Select top 2 experts and their gate weights]
        J --> K[Send each token vector to its 2 selected experts]
        K --> L1[Expert A SwiGLU feed-forward network]
        K --> L2[Expert B SwiGLU feed-forward network]
        L1 --> M[Weight and sum the two expert outputs]
        L2 --> M
        M --> N[Add MoE output to residual stream]
    end
    D --> O[Final normalization and language-model head]
    O --> P[Next-token scores]
    P --> Q[Select or sample next token]
    Q --> R{More tokens to generate?}
    R -- Yes --> C
    R -- No --> S[Generated text]
```

For a single token, the router computes 8 scores, keeps the top 2, and normalizes the selected scores into gate weights. If the selected experts produce outputs `y1` and `y2`, the MoE output is `g1*y1 + g2*y2`. Each expert uses its own feed-forward weights. In the Mixtral-shaped dimensions used in the prototype, an expert maps a token from 4096 features to 14336 intermediate features and back to 4096.

During **prefill**, the model processes the prompt tokens and routes each token through two experts at each MoE layer. During **decode**, it processes newly generated tokens step by step and reuses the attention KV cache for the earlier context. The number of rows arriving at each expert depends on the router's decisions and the batch/sequence workload.

Important distinction for this project: Mixtral's router makes content-dependent expert choices, but our current adaptive-kernel mode does not change those choices or gate weights. It selects the execution implementation (small-GEMV or grouped GEMM) using the known token count. The present prototype exercises one synthetic Mixtral-shaped MoE layer; it does not yet implement Mixtral's tokenizer, attention, residual Transformer stack, KV cache, language-model head, or text generation.

### What the names mean in this code

- **Fixed grouped-GEMM path:** the existing Triton baseline always takes the grouped expert route. “Fixed” means no path-selection decision is made; “grouped GEMM” is the execution strategy. It is a common MoE implementation pattern, while these particular Triton kernels and packing choices are our prototype.
- **Padded packing:** PyTorch sorts routed rows by expert and reserves whole row tiles (the baseline uses `BLOCK_M=16`). This may include unused/padded rows but keeps the grouped kernel layout regular.
- **Compact packing:** stores only routed rows and adjusts per-expert offsets. It saves some padded storage/work but adds a different packing layout; the measurements did not show a consistent benefit.
- **Small-GEMV path:** skips sorting/padding rows by expert and launches Triton work per routed token row and output-feature tile. It uses SIMT reductions rather than grouped Tensor Core GEMM reuse and is restricted to at most 16 input tokens in this prototype.
- **Adaptive path:** a Python-level choice based on the known input token count. The current candidate rule selects small-GEMV for `T <= 12` and grouped GEMM for `T > 12`. It does not inspect expert counts or skew. Using only `T` avoids copying GPU routing statistics back to the CPU just to make a dispatch decision.

### Experiment sequence and why we ran it

- **Tiny correctness smoke test.** The first script compared a simple token-by-token PyTorch reference with a packed per-expert implementation on a small 4-expert example. It tested routing, gate weights, expert math, and output combine. It passed with max absolute error `6.104e-05`. This established the basic MoE data flow before using large weights; it was not a speed test.
- **Mixtral-shaped correctness test.** A synthetic BF16 layer with 8 experts, top-2, hidden 4096, intermediate 14336, and 16 tokens passed with max absolute error `0.000e+00` against the corresponding reference in that check. This confirmed the larger shapes and code path, but still used synthetic weights.
- **Fixed grouped-GEMM baseline.** We ran multiple token counts and routing distributions to confirm the Triton path worked and to make a performance reference. Triton cache was moved to scratch after `/home/sa9876/.triton` hit a disk quota error. The setup and baseline command were:

```bash
cd /scratch/$USER/moehotspot
source /scratch/$USER/moehotspot/venv/bin/activate
mkdir -p /scratch/$USER/moehotspot/triton_cache
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
export TRITON_DEFAULT_FP_FUSION=1
python moe_fixed_triton_baseline.py --tokens 16 --iterations 20
```

- A five-size random-routing sweep (`1, 4, 16, 64, 256` tokens) passed the provisional check. Its medians were 3.169, 4.140, 4.356, 4.593, and 6.194 ms. Those early measurements established that the path ran across sizes; they were not used to claim an adaptive speedup because they were random-route single runs and did not compare another kernel on identical routes.
- **Controlled routes and numerical diagnostics.** Balanced and skewed route profiles were added so that both kernel candidates could receive the same route IDs and gate weights. The latest diagnostic compared Triton BF16 to BF16 PyTorch, Triton BF16 to an FP32 reference, and BF16 PyTorch to FP32. On the reported 128/512-token cases, all five runs passed the provisional assertion; Triton relative L2 error versus FP32 was about `3.49e-3` to `3.52e-3`. The comparison isolates expert execution/combine on the supplied routes; controlled-path timings omit router score computation and top-k selection.
- **Padded versus compact packing.** The question was whether padded rows were wasting enough work to justify a more complicated layout. The 12-run sweep at 16/128/512 tokens found only tiny differences in most cases, and compact was 8.94% slower at 512 skewed tokens. We kept padded packing and moved on to a genuinely different kernel instead of treating compact packing as the adaptive solution.
- **Small-GEMV smoke and paired path comparison.** The one-token smoke passed. Then both explicit paths were run on the same seeded tensors/routes at 1/4/16 tokens. Small-GEMV won at 1 and 4; grouped GEMM won at 16. That established a possible crossover but only from one process run per case.
- **Repeated crossover sweeps.** At 6/8/12 tokens we ran three process repetitions, alternating execution order, for both routing profiles. Small-GEMV won every comparison, with advantage narrowing to 4.5–5.6% at 12. We then ran 13/14/15 tokens with three repetitions; the first session disconnected near its end, and a four-case retry completed the third 15-token repetition. Grouped GEMM won all 13–15 comparisons, by 1–2% at 13, about 6% at 14, and about 12% at 15. Every completed comparison passed the provisional BF16 check. This is why the current threshold is 12, but the 13-token difference is small and the threshold remains provisional.

The repeated sweep command pattern used on the allocated A100 was:

```bash
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
export TRITON_DEFAULT_FP_FUSION=1

log_file="moe_crossover_$(date +%Y%m%d_%H%M%S).log"
for rep in 1 2 3; do
  if (( rep % 2 == 1 )); then
    executions=(grouped small-gemv)
  else
    executions=(small-gemv grouped)
  fi
  for tokens in 6 8 12; do
    for routing in balanced skewed; do
      for execution in "${executions[@]}"; do
        echo "=== repeat=$rep tokens=$tokens routing=$routing execution=$execution ==="
        python moe_fixed_triton_baseline.py \
          --tokens "$tokens" --routing "$routing" \
          --execution "$execution" --iterations 20
      done
    done
  done
done | tee "$log_file"
```

For the 13–15 sweep, the same loop was used with `for tokens in 13 14 15`. The first submitted version accidentally typed `xlog_file=...` while using `$log_file` in `tee`; a later retry used a correct `log_file` variable and saved `moe_crossover_15_retry_20261107_183039.log`.

### How to read the results

- **Correctness PASS** means the output met the current `torch.testing.assert_close` threshold (`atol=2e-2`, `rtol=2e-2`) against the BF16 PyTorch reference. It does not certify the tolerance as a standard or prove correctness for unseen shapes/routes.
- **Relative L2 error versus FP32** gives a scale-aware measure of overall difference from higher-precision arithmetic. BF16 PyTorch also differs from FP32 because BF16 rounds values; this is why both Triton-versus-FP32 and PyTorch-versus-FP32 were reported.
- **Latency medians** in the controlled sweeps are host wall-clock with CUDA synchronization. They include PyTorch preparation and the selected MoE path, not only Triton kernel time. They exclude top-k routing decisions when routes are forced/precomputed. For the repeated sweeps, each displayed mean is computed from three per-process medians; raw sample distributions and confidence intervals were not retained.
- **Balanced/skewed agreement** means both route profiles selected the same winning implementation in these tests. It does not prove that route imbalance never matters; we tested only two controlled distributions at one fixed model shape.
- **Crossover interpretation** is local to the tested GPU, dimensions, precision, code, and timing boundary. The candidate dispatcher is based on token count and the measured crossover, not on a general learned cost model.

### Code and remote-copy status as of 2026-11-09

The local `moe_fixed_triton_baseline.py` contains three modes: `grouped`, `small-gemv`, and `adaptive`. The adaptive rule is currently `small-gemv` for at most 12 tokens and grouped GEMM above 12. The script was copied successfully from the Mac to `/scratch/sa9876/moehotspot/` through the Torch DTN (the terminal showed a completed 20 KB transfer). The adaptive mode has not yet been run on Torch; the next runtime check must confirm the selected-path text and correctness at 12, 13, and 16 tokens.

To repeat that adaptive verification on an allocated A100 GPU node:

```bash
cd /scratch/$USER/moehotspot
source /scratch/$USER/moehotspot/venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
export TRITON_DEFAULT_FP_FUSION=1

for tokens in 12 13 16; do
  for routing in balanced skewed; do
    python moe_fixed_triton_baseline.py \
      --tokens "$tokens" --routing "$routing" \
      --execution adaptive --iterations 20
  done
done
```

Expected selection: `small-gemv` at 12 tokens, `grouped` at 13 and 16. After this check, the larger goal is to integrate the path into a real Mixtral MoE layer, compare outputs with the standard model implementation, and then compare full-model prefill/decode latency and throughput. Until that model-level experiment is complete, the evidence supports only a synthetic-layer crossover—not an end-to-end inference improvement.

## 23. First real Mixtral inference and repeated batch-1 timing on H200 (2026-11-10)

### Model setup and allocation

The real checkpoint `mistralai/Mixtral-8x7B-Instruct-v0.1` was downloaded with the Hugging Face CLI to:

```text
/scratch/sa9876/models/Mixtral-8x7B-Instruct-v0.1
```

The Hub reported `190 GB / 190 GB` reconstructed on scratch. This is checkpoint storage size and should not be confused with GPU memory use. The virtual environment at `/scratch/sa9876/moehotspot/venv` was extended with `transformers`, `accelerate`, `huggingface_hub`, and `safetensors`; PyTorch was already installed.

An interactive one-H200 job was requested with account `torch_pr_1048_tandon_priority`, 8 CPUs, 64 GB host RAM, and a two-hour limit. The first interactive request (job `22600157`) lost its SSH connection and ended in `FAILED` / `CANCELLED+` with exit code `0:9`; no model inference was run in that job. A second request (job `22606439`) was started inside a `tmux` session and was allocated on `gh109`. `nvidia-smi` identified an NVIDIA H200 with 143771 MiB total GPU memory.

### Real-model smoke inference

The checkpoint was loaded through the default Hugging Face Transformers Mixtral implementation with `dtype=torch.bfloat16`, `device_map="auto"`, `low_cpu_mem_usage=True`, and `local_files_only=True`. Model loading took approximately 2 minutes 57 seconds. A 20-token prompt was used; a 4-token warm-up was excluded from timing, then a greedy generation requested 32 new tokens.

The first timed run completed successfully:

```text
GPU: NVIDIA H200
Prompt tokens: 20
Generated tokens: 32
Generation time: 10.867 seconds
Throughput: 2.94 tokens/second
Peak GPU memory: 87.65 GiB
```

This established that the actual model loads and generates on one H200. The initial timing was later superseded by repeated measurements because it captured the first full-length generation after only a short warm-up.

### Five repeated batch-1 generations

The same model and prompt were loaded in a fresh Python process. After a 4-token warm-up, five timed generations each requested 32 new tokens. Each timed call included processing the 20-token prompt and generating the response; model loading and the short warm-up were outside the timer.

Observed output:

```text
Run 1: 10.816 s
Run 2: 0.763 s
Run 3: 0.766 s
Run 4: 0.773 s
Run 5: 0.767 s
Prompt tokens: 20
Generated tokens per run: 32
Median generation time: 0.767 s
Median throughput: 41.70 tokens/second
Peak GPU memory: 88.74 GiB
```

The arithmetic is `32 / 0.767 = 41.72` tokens/s (the displayed `41.70` results from the script's unrounded median value). The first timed call is a pronounced outlier: it took about 10.8 s, while runs 2–5 clustered between 0.763 and 0.773 s. Its cause has not been isolated; first-call initialization or warm-up effects are possible, so the outlier should be investigated rather than silently discarded. Report both the first-run behavior and the steady-state median. A better repeat protocol should perform an unmeasured 32-token generation before collecting timed samples.

The `2.94 tokens/s` one-shot figure and the repeated-run `41.70 tokens/s` median are not conflicting measures of the same steady-state condition: both first full-length timed calls took about 10.8 s, whereas later identical calls were about 0.77 s. For now, use `41.70 tokens/s` only as a preliminary warm steady-state batch-1 result for this exact short prompt/workload. It is not a general model throughput result.

### Full-length warm-up confirmation

To check whether the first timed 32-token generation was unusually slow because only a 4-token warm-up had been used, the test was repeated with an unmeasured 32-token generation before five timed runs. The model, prompt, batch size, BF16 precision, greedy decoding, and output cap were unchanged.

Observed output:

```text
Loading weights: 291/291 [03:02]
Run 1: 0.811 s
Run 2: 0.805 s
Run 3: 0.800 s
Run 4: 0.774 s
Run 5: 0.772 s
Prompt tokens: 20
Generated tokens per run: 32
Median generation time: 0.800 s
Median throughput: 40.01 tokens/second
Peak GPU memory: 87.65 GiB
```

The five timings range from 0.772 to 0.811 seconds (about a 5% range relative to the median), with no 10.8-second outlier after the full-length warm-up. This supports treating the earlier slow first full-length call as a warm-up/initialization effect, although its precise cause was not isolated. Use `40.01 tokens/s` as the current batch-1 steady-state reference; the `41.70 tokens/s` result from the previous short-warm-up run remains a historical measurement, not the preferred current number. Model loading (`3:02`) is startup time and is excluded from generation latency.

### Scope and interpretation

- This is actual Mixtral inference using learned weights, not the prior synthetic one-layer Triton benchmark.
- The run used the default Transformers execution path. The MoEHotspot adaptive Triton kernel has **not** been integrated into the real Mixtral model, so this result is not an adaptive-kernel speedup.
- The reported throughput is generated output tokens divided by the complete timed `generate()` call. The timer includes prompt prefill and autoregressive decode; the numerator counts only the 32 generated tokens. The earlier 4-token warm-up is excluded.
- `Peak GPU memory` is PyTorch's peak allocated memory during the measured process, not total H200 memory use from `nvidia-smi`.
- The benchmark used one 20-token prompt, batch size 1, greedy decoding, and 32 output tokens. It does not yet characterize larger batches, longer prompts, time-to-first-token separately, per-token decode latency, request concurrency, or per-expert token counts.
- The package installation and model download succeeded without Hugging Face authentication. No Hugging Face token is recorded in this log.

### Updated next steps

1. The initial batch-size sweep is now complete; see Section 24. It measures full `generate()` time, not TTFT and TPOT separately, so add phase-separated measurements in a later pass.
2. Record actual per-layer routing during real Mixtral inference. In autoregressive decode, `B` active requests produce `B` input token rows per layer and up to `2B` token-to-expert assignments under top-2 routing; prefill processes the prompt rows together.
3. Integrate the Triton small-GEMV/grouped-GEMM alternatives into the real Mixtral expert path without changing the router or model parameters. For layer-level correctness, replay identical top-2 IDs and gate weights into both paths and compare outputs.
4. Re-measure the dispatch threshold on H200, including routing/packing/dispatch overhead, and compare the best fixed path with adaptive on identical real-model workloads. Keep the earlier A100 synthetic `T <= 12` threshold provisional until this is complete.

## 24. Real Mixtral batch-size baseline on H200 (2026-11-10)

### Workload and method

The user ran `mixtral_batch_baseline.py` on one NVIDIA H200 (`gh109`) using the real Mixtral-8x7B-Instruct checkpoint, BF16 precision, and the standard Hugging Face Transformers implementation. This is a model-level baseline; it does not call the custom MoEHotspot Triton kernels. The script loads the checkpoint once, then measures each batch size after one unmeasured full-length warm-up. Each batch size has five timed `generate()` repetitions. Decoding is greedy, with 32 new tokens requested for every request.

Each request has exactly 32 token IDs. The script begins with distinct short instruction prompts and extends them to the requested token length, so there is no padding in this sweep. For batch size `B`, prefill processes `32B` prompt rows and top-2 routing makes `64B` token-to-expert assignments across the layer's routing input. During each decode step, there are `B` new token rows and up to `2B` assignments per MoE layer. The benchmark times the complete `generate()` call, including prefill and autoregressive decode; it does not separate TTFT from TPOT or record routing histograms.

The CSV was saved on Torch at:

```text
/scratch/sa9876/moehotspot/mixtral_batch_baseline_20261110_203600.csv
```

### Results

Aggregate output throughput is computed as `(batch size × 32 generated tokens) / median batch latency`. Latency is for the entire concurrent batch, not an individual decode step.

| Batch size | Prompt tokens/request | Total prompt tokens | Output tokens/request | Median batch latency | Aggregate output throughput | Peak PyTorch GPU memory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 32 | 32 | 0.775630 s | 41.256796 tokens/s | 87.655 GiB |
| 4 | 32 | 128 | 32 | 2.092248 s | 61.178224 tokens/s | 89.648 GiB |
| 8 | 32 | 256 | 32 | 3.869023 s | 66.166574 tokens/s | 92.305 GiB |
| 12 | 32 | 384 | 32 | 5.756280 s | 66.709745 tokens/s | 94.969 GiB |
| 16 | 32 | 512 | 32 | 7.474985 s | 68.495116 tokens/s | 97.621 GiB |

The five repetitions were tightly grouped at every batch size. Aggregate throughput increases with batching, but with diminishing returns: it rises about 3.5% from batch 8 to batch 16 while batch latency nearly doubles (3.869 to 7.475 seconds). Across batch 1 to 16, aggregate throughput rises by about 66%, while the complete batch latency rises by about 9.6 times. Peak PyTorch allocated memory increases by about 10 GiB across the sweep; every tested batch fit on the H200.

This demonstrates a throughput/latency tradeoff in the standard Transformers implementation. It does **not** establish an adaptive-kernel benefit, because no custom expert path was active. The batch-size sweep also does not establish the Triton dispatch crossover: a request batch size is not necessarily the per-layer routed-row count during prefill, and full generation combines prefill and decode phases.

### Next experiment

Inspect the installed Transformers Mixtral sparse MoE block and identify its router, expert modules, and forward output structure. Then capture a real layer input plus the original top-2 expert IDs and gate weights. Feed the same values and unchanged expert weights to the PyTorch reference and Triton implementation for a route-locked correctness comparison. Only after that passes should the custom execution be connected to full-model inference and benchmarked against the standard path.

## 25. Real-weight, route-locked Mixtral layer check prepared (2026-11-10)

The upstream Transformers [`modeling_mixtral.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/mixtral/modeling_mixtral.py) places the replaceable computation in `MixtralSparseMoeBlock.forward`: it calls the original `self.gate(hidden_states)` to obtain `top_k_weights` and `top_k_index`, then calls `self.experts(hidden_states, top_k_index, top_k_weights)`. `MixtralExperts` stores `gate_up_proj` as `[experts, 2 * intermediate, hidden]` and `down_proj` as `[experts, hidden, intermediate]`. The user's pasted source from the installed HPC environment has this same structure.

The local `tools/diagnostics/mixtral_real_layer_triton_check.py` harness was created and syntax-checked. It loads the actual checkpoint, captures the input to the first MoE block during a normal model forward, asks the unchanged router for top-2 IDs and gate weights, and compares the standard Transformers expert output against the existing Triton `grouped` and `small-gemv` paths. It supplies the original stacked model weights directly, slicing gate/up as views and passing the combined parameter to avoid making a full extra copy. It does not modify model code or patch full-model inference. The test defaults to 8 token rows so both current Triton paths can be tested.

First H200 attempt (job active on `gh109`, user command `python tools/diagnostics/mixtral_real_layer_triton_check.py --tokens 8`): the normal model forward captured 8 rows of width 4096; router top-2 expert IDs were `[[5,1],[5,2],[6,3],[4,1],[6,2],[3,2],[5,3],[7,3]]`. Counts `[0,2,3,4,1,3,2,1]` matched in the original router and grouped Triton result (16 assignments total). Grouped Triton-versus-Transformers raw output diagnostics were max abs `2.268553e-03`, RMS `1.198842e-04`, relative L2 `1.983829e-03`. The run then stopped because `torch.testing.assert_close` defaults to requiring equal dtypes: the custom prototype returns an FP32 accumulator while Transformers returns BF16. This was a dtype-check failure, not a reported closeness failure. The small-GEMV case did not run because the process stopped at the grouped assertion.

The local harness was patched to cast the Triton result to the reference/model-boundary dtype before computing comparison diagnostics and asserting. This matches the BF16 output boundary expected in `MixtralExperts`. The corrected script was copied to Torch and rerun on an H200 (`gh110`).

Corrected route-locked results:

```text
First MoE layer: tokens=8, hidden=4096, intermediate=14336, experts=8, top_k=2
Real router expert IDs: [[5,1],[5,2],[6,3],[4,1],[6,2],[3,2],[5,3],[7,3]]
Real route rows per expert: [0,2,3,4,1,3,2,1]

grouped:   max abs=1.953125e-03, RMS=8.258450e-05, relative L2=1.366598e-03; PASS
small-gemv: max abs=1.953125e-03, RMS=8.361164e-05, relative L2=1.383595e-03; PASS
```

Both implementations returned the exact top-2 IDs and gate weights supplied by the unchanged real router. The count total is 16 assignments for 8 input rows with top-2 routing. The reported errors are after casting the Triton FP32 accumulator to the model's BF16 boundary dtype. Both paths passed the existing provisional `atol=2e-2, rtol=2e-2` assertion on this one layer/input/routes case. This establishes a useful real-weight correctness point, not a general guarantee across all layers, token counts, routes, or the whole network.

The next task is a one-block integration check: keep Mixtral's router call intact, replace only the first block's expert computation with the selected Triton path, and compare full-forward logits plus per-layer route IDs against the standard model. Later-layer router choices may change if small numeric differences propagate, so record rather than assume route identity. Do not claim end-to-end speedup yet; full-model adaptive dispatch and H200 crossover are still unmeasured.

## 26. One-block full-forward integration check prepared (2026-11-11)

The local `tools/diagnostics/mixtral_one_block_forward_check.py` script was created and syntax-checked. It loads the real model, records the standard full-forward logits and router IDs/gates for every Mixtral layer, then replaces only the first layer's `experts.forward` for a second full forward. The router module, checkpoint parameters, and all later expert blocks remain unchanged. The replacement calls `fixed_grouped_moe` with the original layer's stacked `gate_up_proj` / `down_proj` parameters and the top-2 IDs/gates supplied by Mixtral's router, then casts the FP32 accumulation to the layer input dtype. It reports full-logit error and per-layer route/gate agreement; later routing is measured, not assumed to remain identical.

The script accepts `--execution grouped` or `--execution small-gemv` and defaults to 8 input tokens so both existing candidate paths can be tested. It performs two full model forwards and is a correctness/integration check, not a generation or latency benchmark. It uses the provisional `atol=2e-2, rtol=2e-2` only as a diagnostic threshold. The grouped run has now been executed on H200 (`gh110`).

### Grouped one-block full-forward result

The standard model and the first-layer-grouped-Triton model were run on the same 8-token prompt with identical checkpoint weights. Only the first MoE layer's expert computation was replaced; its original router and all later layers' standard expert code remained in use.

Observed:

```text
output logits shape: (1, 8, 32000)
layer 0: IDs same=True, gates close=True, changed expert rows=0
layers 1..31: IDs same=True, gates close=False, changed expert rows=0
Full-model logits max abs / RMS / relative L2: 2.500000e-01 / 2.988873e-02 / 6.040270e-03
Provisional torch.testing.assert_close(atol=2e-2, rtol=2e-2): FAIL
```

Interpretation: the first-layer router received the same hidden states and made the same top-2 decisions/gates. At later layers, selected expert IDs remained identical for this prompt, but gate weights were not equal within the hook's tight `atol=1e-6, rtol=1e-6` check. This is consistent with small first-layer numerical differences propagating into later hidden states and router probabilities; the printed boolean does not quantify how large those gate differences are. No expert-ID changes were observed in this 8-token test.

The final logits have relative L2 difference about `0.00604` (0.604%) and RMS difference about `0.0299`, but max absolute difference `0.25`; the elementwise assertion therefore failed. The threshold was provisional and calibrated for layer-output diagnostics, not justified for full-vocabulary logits. This failure must not be hidden by simply relaxing tolerance. The run is a full-model forward over 8 teacher-forced input positions, not autoregressive generation, and reports no speedup. It does not yet establish whether next-token predictions or sequence behavior change.

### Follow-up before accepting the integration

1. Update the diagnostic to print per-layer maximum gate-weight deltas (rather than only a `1e-6` boolean), logit top-1 agreement by input position, and probability-distribution divergence (for example, KL after softmax with a stable temperature/precision).
2. Confirm the standard and patched first-layer outputs in the full-forward harness match the route-locked per-layer comparison after casting at the same model boundary.
3. Inspect whether later gate deltas are small and all 8 positions preserve next-token argmax. If prediction changes occur, investigate numeric semantics, including when BF16 casts happen during weighted expert accumulation, before proceeding to generation benchmarks.
4. Run the same full-forward diagnostic for small-GEMV only after understanding the grouped result. Keep the dispatch threshold and speed claims unvalidated until numerical behavior is acceptable across more prompts/token counts.

The original H200 allocation, job `22606439`, later ended with Slurm state `TIMEOUT` after `02:00:27` against a `02:00:00` limit (`gh109`, allocation exit `0:0`; interactive step canceled by Slurm with `0:9`). This is the expected allocation timeout, not a model or kernel crash. The corrected route-locked check must be run in a new H200 allocation. The checkpoint, virtual environment, batch CSV, and project scripts are on `/scratch` and remain available.

## 26. New H200 allocation for corrected real-layer error check (2026-11-11)

The user obtained a new interactive H200 allocation: Slurm job `22721431`, node `gh110`, account `torch_pr_1048_tandon_priority`, requested as one H200 for 3 hours with 8 CPUs and 64 GB host RAM. The user is now at the compute-node shell. This is the correct resource to rerun the real-weight route-locked check, rather than the synthetic adaptive sweep.

The corrected local `tools/diagnostics/mixtral_real_layer_triton_check.py` has not yet been transferred to Torch. Upload that file to `/scratch/sa9876/moehotspot/` through the DTN, then on `gh110` check `nvidia-smi`, activate the project virtual environment, set the Triton cache, and run:

```bash
cd /scratch/$USER/moehotspot
source /scratch/$USER/moehotspot/venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
export TRITON_DEFAULT_FP_FUSION=1
python tools/diagnostics/mixtral_real_layer_triton_check.py --tokens 8
```

The corrected harness compares both grouped and small-GEMV against the standard Transformers expert output using the real model's original route IDs, gate weights, and expert weights. It casts the Triton result to the BF16 model-boundary dtype before `assert_close`, addressing the prior dtype-only assertion failure. Capture the raw max-absolute, RMS, and relative-L2 errors for both paths and whether each passes the provisional `atol=2e-2, rtol=2e-2` check. No result from job `22721431` has been received yet; do not record a pass until the pasted output confirms it.

## 27. Full-forward mismatch diagnostics expanded (2026-11-11)

Updated local `tools/diagnostics/mixtral_one_block_forward_check.py` to gather information missing from the first grouped integration run:

- Compare the first MoE expert-module output directly between standard Transformers and Triton.
- Compare hidden states after each transformer layer using max absolute, RMS, and relative-L2 error. This locates where an initial numerical difference grows.
- Print numeric maximum absolute and RMS router-gate deltas per layer alongside the existing strict `1e-6` closeness flag and expert-ID changes.
- Report next-token argmax agreement for each teacher-forced input position and mean per-position KL divergence between standard and patched next-token distributions.

These are diagnostics only: they do not change the Triton kernel, route selection, model weights, or provisional assertion threshold. BF16 accumulation/cast order remains a hypothesis until the results identify the first point of divergence.

The updated local script has not yet been copied to Torch or run on an H200. After transfer, run `python tools/diagnostics/mixtral_one_block_forward_check.py --tokens 8 --execution grouped` in an allocated H200 job and retain the full output. Use the layer-0 expert output and per-layer hidden-state deltas to decide whether BF16 accumulation semantics need to be changed. Do not infer a speedup or loosen the tolerance from this diagnostic run.

## 28. Expanded grouped full-forward diagnostics and BF16 combine experiment (2026-11-11)

The user ran the expanded diagnostic on H200 (`gh110`) for 8 input token rows, replacing only layer 0 expert execution with grouped Triton. Reported results:

```text
Expert IDs: unchanged in every layer; no input rows changed expert IDs.
Next-token argmax: same at all 8 input positions.
Mean KL(reference || patched): 7.956777e-04.
Layer 0 hidden error: max abs 1.953125e-03; RMS 8.732617e-05; relative L2 1.336837e-03.
Layer 31 hidden error: max abs 8.0; RMS 1.113292e-01; relative L2 7.151016e-03.
Final logits: max abs 2.5e-01; RMS 2.988873e-02; relative L2 6.040270e-03.
Provisional elementwise assert_close: FAIL.
```

The output confirms that the first layer introduces a small difference and the relative-L2 error grows gradually through the remaining layers. For these 8 teacher-forced positions the next-token argmax remains unchanged and mean KL is small, but that is not a general sequence-equivalence guarantee. The model's later expert IDs remain the same while their gate weights differ because later routers see slightly different hidden states. The pasted excerpt includes late-layer gate deltas, including max absolute gate difference 1.076743e-02 at layer 28. The logit assertion still fails, so tolerance is not being relaxed. The pasted output did not include the printed direct layer-0 expert-output metrics; those should be retained in the next run if available.

Inspection of local `fixed_grouped_moe` confirms the current combine path accumulates all weighted routes into an FP32 output and casts once at the model boundary. The supplied Transformers `MixtralExperts.forward` code instead creates an activation-dtype output buffer, casts each weighted expert contribution to that dtype, and `index_add_` accumulates into that buffer while iterating experts. This makes BF16 combine rounding/order a concrete difference to test, though it is not yet proven to explain the full accumulated drift.

Added an experimental `combine_mode="bf16-ordered"` to the local Triton wrapper and `--combine-mode bf16-ordered` to the full-forward harness. This mode casts each custom expert output to BF16, applies the FP32 gate, casts each contribution to BF16, orders routes by expert ID, and accumulates into a BF16 buffer. The default `fp32` path is unchanged. This is an approximation of Transformers' combine semantics for isolating that specific effect; it does not force the underlying Triton GEMMs/activation to match every intermediate Transformers BF16 operation, so it is a diagnostic variant rather than a claim of exact emulation.

The new combine variant has not been copied to Torch or run. Transfer both updated files, then run the same grouped 8-token check twice—once with `--combine-mode fp32` and once with `--combine-mode bf16-ordered`—on the same H200 allocation. Compare layer-0 expert output, per-layer hidden errors, later gate deltas, logits, argmax, and KL. If BF16-ordered combine materially reduces early error, proceed to matching intermediate rounding; if not, investigate GEMM/activation accumulation and ordering next. No speedup is established by these correctness diagnostics.

### Paired H200 combine-mode result

The user reran both modes on H200 (`gh110`) with the same 8-token full-forward check. The `fp32` run reproduced the prior output (logits relative L2 `6.040270e-03`, KL `7.956777e-04`, all 8 argmax predictions same). The `bf16-ordered` run reported:

```text
Layer 0 hidden: max abs 3.906250e-03; RMS 1.895790e-04; relative L2 2.902180e-03.
Layer 17 hidden: max abs 7.343750e-01; RMS 6.167951e-02; relative L2 3.859158e-03.
Layer 31 hidden: max abs 8.0; RMS 3.421704e-01; relative L2 2.197865e-02.
Final logits: max abs 1.125; RMS 9.170288e-02; relative L2 1.853241e-02.
Mean per-position KL(reference || patched): 3.787275e-03.
Next-token argmax: same at all 8 input positions.
Provisional elementwise assert_close: FAIL.
```

Compared with the FP32-combine run, the BF16-ordered experiment approximately doubles layer-0 relative error and increases final-logit relative L2 from `0.00604` to `0.01853` (about 3.1x), with KL increasing from `7.96e-4` to `3.79e-3` (about 4.8x). Thus this particular BF16 combine implementation makes parity worse; do not adopt it as the default or interpret the result as proof that BF16 accumulation itself is incorrect. It only tests one approximation of reference rounding/order and the output still differs at earlier computation stages.

Next isolate the first layer *before route combination*: capture the original hidden rows and routes, then compare per-expert gate/up projection, SwiGLU activation, down projection, and weighted contributions between Transformers and Triton. That will reveal whether the dominant first difference occurs in the matmul, activation, or combine stage. Keep the FP32-combine path as the current better diagnostic result, do not relax tolerance, and do not claim a performance gain. The `bf16-ordered` option remains available only for this experiment.

## 29. Real Mixtral per-stage parity diagnostic prepared (2026-11-11)

Created local `tools/diagnostics/mixtral_stage_parity_check.py`. It loads the local Mixtral checkpoint, captures the first MoE block's actual hidden rows and router outputs from an unchanged full-model forward, then feeds those same rows, expert IDs, gates, and checkpoint weights through the grouped Triton projections and SwiGLU kernel. It separately computes Transformers/PyTorch per-expert gate+up `F.linear`, `F.silu(gate) * up`, and down `F.linear` outputs on the identical routed rows. It compares each stage and weighted per-route contributions after BF16 conversion, then compares the BF16 combine. The check is a real-weight, route-locked single-layer numerical diagnostic, not a performance benchmark.

The first run was made on H200 job `22743635` (`gh109`), but its stage error metrics are invalid due to a reference-row indexing bug discovered after the run; see Section 30. The corrected script has not yet been copied to Torch or rerun. Do not interpret the first run's large reported stage errors as a Triton failure.

## 30. Stage diagnostic indexing bug found and corrected (2026-11-11)

The first H200 run of `tools/diagnostics/mixtral_stage_parity_check.py` reported very large projection-stage errors (for example gate/up relative L2 `3.989`) and combined-output relative L2 `89.07`. Inspection found a bug in the diagnostic, not evidence of a kernel defect: Triton intermediates were stored in padded expert segments, while the PyTorch reference intermediates were filled at compact route indices. The comparison then indexed both sides with padded physical row positions, which selected mismatched/zero reference rows.

Corrected the script so PyTorch reference stages are stored compactly in sorted route order and compared against `Triton[valid_positions]`. Route weights and token IDs remain in the same stable expert-sorted order. The prior run's printed stage metrics must be discarded. No conclusion about which kernel stage diverges can be drawn from that run.

The corrected script was transferred and rerun on H200. Valid corrected results:

```text
Gate+up projection: max abs=0; RMS=0; relative L2=0.
SwiGLU: max abs=7.812500e-03; RMS=4.421740e-05; relative L2=6.553560e-04.
Down projection: max abs=7.812500e-03; RMS=9.646154e-05; relative L2=5.635908e-04.
Per-route weighted contribution: max abs=1.953125e-03; RMS=4.847475e-05; relative L2=1.168853e-03.
Combined BF16 expert-order sum: max abs=3.906250e-03; RMS=8.327612e-05; relative L2=1.386986e-03.
```

With route rows correctly aligned, the grouped Triton gate+up projection matches Transformers exactly for this input. The first measured difference appears at SwiGLU and remains small through down projection and route combination. This is consistent with rounding/evaluation differences in the activation, but the first run alone does not prove the exact cause.

## 31. SwiGLU BF16 rounding variant prepared (2026-11-11)

Added an experimental `swiglu_kernel_bf16_silu_round` to the local baseline source. It rounds the computed SiLU intermediate to BF16 before multiplying by the BF16 up branch, then stores the product as BF16. The stage diagnostic now reports both the existing SwiGLU path and this candidate, with downstream down-projection, weighted-contribution, and combined-output metrics for each. This isolates whether reproducing the PyTorch BF16 intermediate rounding reduces the activation-stage difference.

The kernel variant and diagnostic edits were transferred and run on H200; measured results are recorded below. The full-forward integration option is now prepared locally but has not yet been transferred or run.

### H200 candidate result

The user ran the updated stage checker on H200 with the original real routes. Observed:

```text
Gate+up projection: exact match (all reported errors 0).
Current SwiGLU relative L2: 6.553560e-04.
BF16-rounded-SiLU candidate: exact match (all reported errors 0).
Down projection relative L2: current 5.635908e-04; candidate 3.056223e-04.
Weighted route contribution relative L2: current 1.168853e-03; candidate 3.151947e-04.
Combined BF16 expert-order sum relative L2: current 1.386986e-03; candidate 3.212818e-04.
```

For this single layer/input, rounding SiLU to BF16 before multiplying by the up branch exactly matched the PyTorch SwiGLU activation tensor. The candidate reduced combined-layer relative L2 error by about 4.3x and halved maximum absolute combined error (`3.90625e-03` to `1.953125e-03`). This identifies the first measured numeric difference and supports using this activation order in the next integration experiment. It does not establish full-model correctness or cover other inputs.

Added `--activation-mode current|bf16-silu` to local `tools/diagnostics/mixtral_one_block_forward_check.py` and `activation_mode` selection in `fixed_grouped_moe`; the default remains `current`. Next, transfer the updated `moe_fixed_triton_baseline.py` and `tools/diagnostics/mixtral_one_block_forward_check.py`, then run the 8-token grouped full-forward comparison with `--activation-mode bf16-silu --combine-mode fp32`. Compare layer-0 expert output, per-layer hidden errors, gate deltas, logits, argmax agreement, and KL against the prior FP32-combine/current-activation result. Do not switch defaults or claim a speedup until the full-forward comparison improves and is repeated on additional inputs.

### H200 one-block full-forward result with BF16-rounded SiLU

The user pasted the comparison output after running the updated full-forward harness. The reported values are exactly zero for every layer's hidden-state error, every layer's gate-weight delta, and the final logits; the expert IDs are unchanged at every layer. The full model's next-token argmax matches at all eight prompt positions, mean KL is zero, and the provisional assert passes. This means the first-layer Triton path produced bitwise-identical observed model-boundary outputs for this tested 8-token input, so all subsequent layers also remained identical. Only layer 0 expert execution used Triton; this is still a teacher-forced full forward, not autoregressive generation or a timing result.

The run mode was subsequently confirmed from the saved H200 log: `execution: grouped; combine mode: fp32; activation mode: bf16-silu`. The user also extracted the line following `First MoE expert output`, confirming max absolute, RMS, and relative-L2 errors are all exactly zero. Full-model logits, all layer hidden states, all router gate weights, and expert IDs likewise match exactly for this 8-token input. This is strong correctness evidence for the fix on one input. Next repeat the same activation path at token counts 1, 4, and 16, preserving full logs. If those also match, proceed to controlled layer-level and end-to-end performance timing; do not infer speedup from parity alone.

### Additional token-count checks

The user subsequently ran the BF16-rounded-SiLU grouped full-forward check at token counts 1 and 16. Both pasted outputs report exact zero hidden-state error after every one of the 32 layers, exact router gate/ID agreement, exact final logits (max abs/RMS/relative L2 all zero), same next-token argmax at every input position, zero mean KL, and PASS. The 16-token output listed 16 argmax matches. The user then checked the saved 4-token log: input shape `(1, 4, 32000)`, final logits errors all zero, assert PASS, and all-layer routes/gates unchanged. Thus exact full-forward parity is now observed at token counts 1, 4, 8, and 16 for the same prompt prefix. These remain teacher-forced tests with only layer 0 expert execution patched; they are not generation or speed measurements.

## 32. All-layer Triton integration check prepared (2026-11-13)

Added `--patch-scope first|all` to local `tools/diagnostics/mixtral_one_block_forward_check.py`. The default preserves the prior layer-0-only check. `--patch-scope all` temporarily replaces expert execution in all 32 Mixtral layers with the selected Triton grouped path while leaving each layer's original router and weights intact. The existing route/gate hooks and hidden-state/logit diagnostics then verify whether exact agreement holds when small numeric differences can accumulate across Triton execution in every layer. The `finally` block restores every original experts `forward` method.

At preparation time, this edit was local and untested; it was subsequently transferred and run on H200. The confirmed result is recorded below.

### H200 all-layer result

The user ran the all-layer grouped Triton check at 8 tokens with BF16-rounded SiLU and FP32 combine. Reported hidden-state errors after all 32 layers are exactly zero; full logits max-absolute/RMS/relative-L2 errors are all zero; next-token argmax matches at all 8 positions; mean KL is zero; and both first-layer and all-layer routes/gates are unchanged. The harness confirms Triton expert execution was used in all 32 MoE layers. This establishes exact teacher-forced full-forward parity for the tested prompt and 8-token input. It is not autoregressive generation or a speed measurement.

Next validate all-layer execution at 1, 4, and 16 tokens, and ideally one or more different prompts, preserving full logs. If those pass, benchmark stock Transformers against the all-layer Triton implementation under identical H200 conditions, reporting both prefill latency and fixed-token generation latency/throughput. Keep correctness and performance claims separate.

### H200 all-layer 16-token result

The user later pasted an all-layer output with 16 next-token argmax positions. All 32 post-layer hidden-state errors are exactly zero; final-logit max abs, RMS, and relative-L2 errors are all zero; all 16 argmaxes match; mean KL is zero; the assertion passes; and all-layer routes/gates are unchanged. This confirms exact full-forward parity for the 16-token input under Triton expert execution in all 32 layers. The 1- and 4-token all-layer log files remain to be checked, and correctness still has not established a speedup.

The user then checked the all-layer log files for token counts 1 and 4. Both have exact zero final-logit errors, PASS, and all-layer routes/gates unchanged. Together with the already recorded 8- and 16-token runs, all-layer exact full-forward parity is now confirmed for 1, 4, 8, and 16 token rows for the current prompt. The earlier pending-1/4 note is resolved. This still does not test autoregressive generation or performance.

## 33. Paired end-to-end generation benchmark prepared (2026-11-13)

Created local `mixtral_triton_generation_benchmark.py` to compare stock Transformers with the all-layer Triton grouped path using the same Mixtral checkpoint, prompt token IDs, greedy decoding, prompt/output lengths, warmup, and timed repeats. Defaults match the saved stock benchmark protocol: batch sizes 1/4/8/12/16, prompt length 32, 32 generated tokens, five timed repeats. The script measures complete `generate()` wall time with CUDA synchronization, so it includes host-side route packing/dispatch and kernel execution; it also records allocated GPU-memory peak and throughput.

For each batch size, it times stock Transformers first, captures reference generated token IDs and every layer's router IDs/gates, installs the Triton expert forward in all 32 layers, then requires exact generation-token and route/gate agreement before timing Triton. It restores the original expert forwards after each paired workload. At preparation time, the script had not yet been run; its first H200 result is recorded below. This was the first actual full-generation correctness/performance comparison; earlier full-model parity checks were teacher-forced forward only.

### H200 batch-1 generation result (grouped Triton)

The user ran the first paired autoregressive test on H200 with batch size 1, 32 prompt tokens, 32 generated tokens, and five timed repeats. Stock Transformers median was `0.8000 s` (`40.00` aggregate output tokens/s, `87.66 GiB` peak allocated). All-layer grouped Triton median was `1.4681 s` (`21.80` tokens/s, `87.03 GiB` peak allocated). Triton latency is about `1.84x` stock; throughput is about `45.5%` of stock. The exact greedy output token IDs matched, and all `1024` router ID/gate records across layer-forwards matched exactly. This is a correct but slower first performance result, especially relevant to small decode M. It does not mean all Triton modes are slower or establish a batched crossover.

Added `--execution grouped|small-gemv|adaptive` to the local generation benchmark. The adaptive path uses the existing provisional threshold (`M<=12` small-GEMV, otherwise grouped); this threshold came from an A100 synthetic sweep and is not presumed optimal on H200. Next transfer the updated benchmark and compare `--execution adaptive --batch-sizes 1` under the same 32/32 workload; exact token/router validation runs before timing. Then measure the full batch sweep (and optionally small-GEMV) to find whether/where H200 performance crosses over. Do not claim a speedup until measured.

### H200 adaptive batch-1 validation result

The user ran adaptive generation with batch 1, 32 prompt tokens, 32 generated tokens, and five stock repeats. Stock median was `0.7666 s` (`41.74` aggregate output tokens/s; peak `87.66 GiB`). The all-layer adaptive candidate generated exactly the same greedy token IDs as stock. Route/gate comparison stopped before timing at the first exact gate-weight mismatch: `layer 1, forward 1`; the comparison checks router IDs first and then gate tensors with exact equality. Thus no adaptive Triton timing was collected, and route equality after that first gate mismatch was not fully checked by this run. Given execution order, forward 0 is prompt prefill and forward 1 is the first decode step; adaptive selects grouped for M=32 prefill and small-GEMV for M=1 decode. This makes the decode small-GEMV path the likely source of small numerical drift, but the drift magnitude is not yet known.

Next run the existing full-forward checker with `--patch-scope all --execution small-gemv --activation-mode bf16-silu --combine-mode fp32 --tokens 1`. Record all-layer gate max/RMS deltas, expert-ID changes, hidden errors, and logits. Do not infer an adaptive speedup or relax comparison based only on token-ID equality. If expert IDs remain unchanged and gate/output errors are small, adjust the benchmark to report numeric gate drift and continue timing only under a stated correctness criterion; otherwise improve the small-GEMV arithmetic first.

### H200 all-layer small-GEMV decode numerical result

The user ran that one-token forward check. Every layer retained the same selected expert IDs (`rows with changed expert=0` throughout). Some gate weights differed after numerical drift began; maximum absolute gate delta was about `9.49e-4` (layer 28). Final hidden relative-L2 error reached `1.349249e-03` by layer 31. Final logits had max abs `0.25`, RMS `1.210037e-02`, relative L2 `2.573455e-03`; the one-position next-token argmax matched and mean KL was `2.240571e-06`. The provisional elementwise assertion failed on max error. This shows stable top-k expert choices and next-token argmax for this input, with small but nonzero numeric drift; it is not bitwise equivalence. The adaptive generation benchmark had stopped earlier only because it required exact gate tensor equality. Update the benchmark to require identical generated token IDs and expert IDs, while recording exact-gate status and max/RMS/relative gate deltas. Do not hide gate drift or label the run bitwise-correct.

### Detailed gate and hidden-state diagnostics from the pasted H200 run

The full per-layer report confirms that all 32 layers selected the same expert IDs (`rows with changed expert=0` for every layer). Gate values were exactly equal or differed only at floating-point scale in most layers; the largest gate max-absolute delta was `9.492636e-04` at layer 28. Other visible larger deltas were `2.441406e-04` at layers 21, 24, and 25, and `3.972650e-05` at layer 16. `gates close=False` means the checker’s numerical tolerance was exceeded for that layer; it does not mean the top-k expert assignment changed. Hidden-state relative-L2 error grows from `3.668375e-04` after layer 0 to `1.349249e-03` after layer 31. Final logits have relative-L2 error `2.573455e-03`; the one-position next-token argmax is still the same and mean KL is `2.240571e-06`. The provisional elementwise `assert_close` still fails because the maximum absolute logit error (`0.25`) exceeds its allowed per-element bound. Treat the model output as numerically close for this sample, not exact or fully validated.

Updated local `mixtral_triton_generation_benchmark.py` so route validation reports expert-ID agreement separately from gate exactness and computes aggregate gate max-absolute, RMS, and relative-L2 errors across route records. The benchmark now stops before timing if generated token IDs or selected expert IDs change, but it can time a run with gate-value drift while printing and recording that drift in CSV. This makes the performance comparison observable without calling it bitwise parity. The modified benchmark has not yet been transferred or run on H200. Keep the provisional logits assertion failure and gate drift visible in the report; do not claim exact numerical equivalence.

### H200 adaptive autoregressive check: expert assignments diverged during decode

The user transferred and ran the updated benchmark for batch 1, 32 prompt tokens, and 32 generated tokens. Stock Transformers median was `0.7724 s` (`41.43` aggregate output tokens/s; peak `87.66 GiB`). The adaptive candidate generated the same final greedy token IDs for this one workload, but router validation found `expert IDs same=False`; gate max-absolute delta was `0.1744872`, RMS `0.007866073`, and relative L2 `0.01421079`. The first difference appeared at layer 1, forward 1. The benchmark correctly stopped before timing. Since adaptive uses grouped execution for the 32-row prefill and small-GEMV for one-row decode, the first decode is where the numerical path changes; the previous teacher-forced one-token check showed small-GEMV can perturb later router gates. The generated tokens matching on this one sample does not repair the expert-route mismatch or establish correctness.

Updated the local benchmark again to report the number of token rows whose selected expert IDs changed and the first mismatch (layer, generation forward, row, reference IDs, candidate IDs), in addition to gate drift. This code has not yet been transferred/run. Next copy it to the cluster and rerun the same batch-1 adaptive case to localize the route flip. Do not collect or present adaptive performance until the selected expert IDs match; compare grouped execution as a known-correct but slower control, then investigate the small-GEMV decode arithmetic around the first divergent layer.

### H200 adaptive rerun with expert-row diagnostics

The user confirmed the updated diagnostic was present on the cluster and reran batch 1, prompt length 32, and 32 generated tokens. Stock Transformers median was `0.8203 s` (`39.01` aggregate output tokens/s; peak `87.66 GiB`). Adaptive generation again produced the same output token IDs for this one prompt, but expert IDs differed in `17` routed token rows across the `1024` layer/forward route records. Aggregate gate error was max abs `0.1744872`, RMS `0.007866073`, relative L2 `0.01421079`. The first gate-value mismatch was layer 1, forward 1; the first top-k expert-ID mismatch was layer 15, forward 3, token row 0 (`[5, 0]` in stock vs `[5, 2]` in Triton). The run stopped before Triton timing, as intended. This confirms small-GEMV decode drift accumulates enough to flip expert selection later in the sequence. Matching generated IDs on this particular prompt does not satisfy the project’s same-router requirement.

Next isolate the first divergence at layer 1, decode forward 1: compare the routed hidden input and per-expert outputs for stock versus Triton at layer 0 for that decode call, then compare gate logits/weights at layer 1. This should determine whether the initial discrepancy comes from the layer-0 small-GEMV expert output or from a difference already present in the hidden input before expert execution. Keep grouped generation as the correct baseline, and do not report adaptive latency until route IDs match.

The rerun's measurements are a reproducibility confirmation, not a new performance result: the router mismatch occurred again and the candidate still stopped before Triton timing. Stock timing varied to `0.8203 s`, which is ordinary run-to-run baseline variation and does not compare against an adaptive time.

Prepared a local diagnostic extension to the generation benchmark that captures each layer's input to the router and output from expert execution during the correctness pass. It will print the earliest router-input difference and earliest expert-output difference, with max-absolute, RMS, and relative-L2 error. This is intended to distinguish a small-GEMV expert-output mismatch at layer 0 from a discrepancy already present before that layer's expert computation. It is local and has not yet been transferred or run; it adds no timing claim.

### Decode trace localizes the first numerical drift

The user transferred and ran the trace-enabled adaptive benchmark. Stock median was `0.7877 s` (`40.63` aggregate output tokens/s; peak `87.66 GiB`). Adaptive again generated the same token IDs on this prompt but changed expert IDs in `17` routed rows. The first expert-output difference was at layer 0, forward 1 (first decode), with max abs `2.441406e-04`, RMS `8.395155e-06`, relative L2 `5.072442e-04`. The first router-input difference was layer 1, forward 1, with max abs `7.812500e-03`, RMS `4.620160e-04`, relative L2 `2.652658e-03`. The first top-k expert mismatch remained later at layer 15, forward 3, token row 0 (`[5, 0]` vs `[5, 2]`). This narrows the initial discrepancy to layer-0 small-GEMV expert execution during decode; a small layer-0 output difference is visible in the hidden input to layer 1 before the later top-k switch. It is not a router implementation change. The benchmark stopped before adaptive timing. Slurm terminated the interactive step after the run exited with its expected validation error, so the user returned to the login node.

Updated the local generation benchmark to replay the *same captured stock layer-0 first-decode input, routes, and gates* through both Triton grouped and small-GEMV implementations, then compare each output with the stock expert output. This controlled replay will isolate whether the small-GEMV arithmetic itself causes the observed `5.07e-4` relative-L2 expert-output difference while grouped remains an exact control. This latest replay addition has not yet been transferred or run on H200. Next transfer the script, obtain a new H200 allocation, and rerun the same adaptive batch-1 check; inspect the two `Replay stock layer-0 first-decode input` lines before considering kernel changes. Do not report adaptive speed yet.

### Small-GEMV replay confirms the source and prepares stage isolation

The user ran that captured-input replay on H200. On the same stock layer-0 first-decode hidden input, routes, gates, and weights, grouped Triton matched the stock expert output exactly (max abs/RMS/relative-L2 all zero), while small-GEMV reproduced the mismatch (max abs `2.441406e-04`, RMS `8.395155e-06`, relative L2 `5.072442e-04`). The adaptive route comparison again found 17 changed expert rows and stopped before timing. This controlled comparison isolates the initial error to the small-GEMV execution path, rather than changed inputs, routes, gates, weights, or the grouped path.

Added stage-level diagnostics locally for the same captured first-decode call: compare small-GEMV gate+up projection, BF16-rounded-SiLU activation, down projection, and weighted combine against per-route PyTorch `F.linear` references. This is intended to identify which projection first differs. The new stage report has not yet been transferred or run on H200; no tests were run locally. Next transfer the updated script and rerun the adaptive batch-1 diagnostic. Do not tune tolerances or claim an adaptive performance improvement until selected expert IDs are preserved.

### H200 small-GEMV stage breakdown

The user ran the stage-enabled adaptive check on H200 for batch 1, prompt length 32, and 32 generated tokens. Stock median was `0.8129 s` (`39.36` aggregate output tokens/s; peak `87.66 GiB`). On the exact captured stock layer-0 first-decode input/routes/gates, the small-GEMV stage errors were:

```text
Gate+up projection: max abs 9.765625e-04; RMS 1.337962e-05; relative L2 1.301962e-04.
SwiGLU: max abs 1.220703e-04; RMS 1.087883e-06; relative L2 1.364443e-04.
Down projection: max abs 2.441406e-04; RMS 8.428984e-06; relative L2 4.918251e-04.
Weighted combine at BF16 boundary: max abs 2.441406e-04; RMS 8.502382e-06; relative L2 5.137222e-04.
```

The grouped replay remains exact (all errors zero); the full small-GEMV replay has relative-L2 error `5.072442e-04`. The first measured discrepancy appears in gate+up projection; the down projection increases the relative error, while SwiGLU contributes a smaller difference. A plausible cause is different accumulation/reduction behavior between the experimental SIMT small-GEMV and the grouped `tl.dot` path, but that exact arithmetic cause is not yet proven. Full adaptive validation again generated matching token IDs on this prompt but changed 17 routed rows; the first top-k mismatch was layer 15, forward 3, row 0 (`[5, 0]` vs `[5, 2]`). No adaptive timing was collected. Next design a Tensor Core small-M projection path that follows grouped projection arithmetic, compare it stage-by-stage on this captured input, and rerun generation route validation before measuring performance.

## 34. Experimental Tensor Core small-M path prepared (2026-11-30)

The latest H200 stage breakdown found that small-GEMV first differs in gate+up projection (relative L2 `1.301962e-04`), with down projection increasing the combined relative error to about `5.1e-04`. The existing SIMT small-GEMV kernel reduces products with `tl.sum`; grouped GEMM uses `tl.dot`. This makes matching grouped's BF16 Tensor Core arithmetic the next controlled experiment.

Added an experimental `small_m_tc` projection kernel to `moe_fixed_triton_baseline.py`. It handles one routed row per program, pads its M tile to 16, and uses the same `tl.dot` tile sizes as the grouped path (M=16, N=64, K=64). It adds `small-tc` and `adaptive-tc` execution choices while leaving existing grouped and SIMT GEMV behavior intact. The generation diagnostic now reports gate+up, SwiGLU, down, and combine parity for both small-GEMV and small-TC, and replays the full MoE output for grouped, small-GEMV, and small-TC on the captured stock decode input. This is a numerical experiment, not yet validated or benchmarked on H200. The local edits have not been transferred or tested.

Next transfer both updated Python files to the HPC scratch directory, then run `--execution adaptive-tc --batch-sizes 1 --prompt-length 32 --new-tokens 32 --repeats 5`. First inspect whether `small-tc` matches the captured stock stage outputs and whether all generation-time expert IDs match; only if correctness holds should its latency be considered. The M<=12 threshold remains provisional and was not derived from H200 data.

## 35. H200 adaptive Tensor Core small-M result (2026-11-30)

The user ran `--execution adaptive-tc --batch-sizes 1 --prompt-length 32 --new-tokens 32 --repeats 5` on H200 using the new `small-tc` projection for decode (grouped projection remains selected for the 32-row prefill). The experimental kernel compiled and ran. Results:

```text
Stock median: 0.8273 s; aggregate output throughput 38.68 tokens/s; peak allocated 87.66 GiB.
Adaptive-TC median: 1.1535 s; aggregate output throughput 27.74 tokens/s; peak allocated 87.03 GiB.
Generated token IDs: exact match.
Router ID/gate records: exact match across all 1024 layer/forward records; 0 changed expert rows.
Captured router inputs and expert outputs: exact match across all 1024 records.
```

For this one prompt/workload, adaptive-TC passed the existing token and route validation and the benchmark proceeded to timing. It is still slower than stock by about 39% in latency (throughput about 28% lower), so there is no stock speedup yet. Against the earlier all-grouped Triton batch-1 result (`1.4681 s`, `21.80` tokens/s), this run is about 21% lower latency and 27% higher throughput; this is a cross-run comparison, not a paired same-session grouped-vs-adaptive measurement.

On the captured first-decode layer-0 replay, grouped matched stock exactly. Small-TC gate+up and SwiGLU stage tensors also matched the PyTorch references exactly; down projection differed slightly (relative L2 `1.334335e-04`), and the manually accumulated BF16-boundary combine showed relative L2 `8.658282e-05`. Despite those stage-level down/combine deltas, the complete small-TC replay output matched the captured stock expert output exactly at the model boundary. By contrast, SIMT small-GEMV retained its prior combined relative-L2 error of about `5.07e-04`.

This is the first positive correctness result for the adaptive decode idea and verifies that the new Tensor Core path runs on H200. It does not prove parity for other prompts, batches, or model outputs/logits, nor a speedup over stock. Next run correctness/performance at batch sizes 4, 8, and 12 (which also exercises multiple prompts), then 16 (where adaptive-TC selects grouped at decode under the provisional threshold). Repeat promising batch measurements and compare paired results against stock and grouped. Keep the M<=12 threshold provisional until H200 results support it.

## 36. H200 adaptive-TC batch sweep: first speedups over stock (2026-11-30)

The user ran the paired end-to-end generation benchmark for batch sizes 4, 8, 12, and 16 on H200, with 32 prompt tokens, 32 generated tokens, greedy decoding, BF16 weights, and five timed repetitions per implementation. For every batch, generated IDs matched stock, all 1,024 route records matched exactly (IDs and gates; zero changed rows), and all captured router inputs and expert outputs matched exactly. The route-locked layer-0 replay also found the small-TC full expert output exactly matched stock at the model boundary for every batch. Small-TC gate+up and SwiGLU tensors matched exactly; the down-projection diagnostic had small floating-point differences but did not produce a model-boundary difference in these captured replay outputs.

| Batch | Stock median (s) | Adaptive-TC median (s) | Stock tok/s | Adaptive-TC tok/s | Latency reduction | Throughput gain |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2.1096 | 1.4314 | 60.67 | 89.42 | 32.2% | 47.4% |
| 8 | 3.9125 | 1.7293 | 65.43 | 148.04 | 55.8% | 126.3% |
| 12 | 5.8055 | 2.0082 | 66.14 | 191.22 | 65.4% | 189.1% |
| 16 | 7.5463 | 1.7448 | 67.85 | 293.44 | 76.9% | 332.4% |

These are the first measured end-to-end speedups over stock for the tested batch-4 through batch-16 workloads. Batch 1 remains slower: prior adaptive-TC median `1.1535 s` versus stock `0.8273 s` (about 39% slower). The apparent crossover lies between batch 1 and batch 4; test batch 2 and 3 to locate it. The batch-16 adaptive-TC selection uses grouped execution at both prefill and decode because its token-row count exceeds the provisional threshold; its strong result shows grouped execution benefits from larger batches. Results are five-repeat medians from a single H200 session and the current prompt set, so repeat the sweep and test additional prompt/output lengths before making a broad performance claim. The CSV was saved by the user at `/scratch/sa9876/moehotspot/mixtral_triton_generation_20261130_180947.csv`.

Next: run batches 2 and 3 with the same 32/32 workload to locate the crossover; repeat the successful batch sweep to check stability; then test longer prompts/outputs and varied prompts. Keep correctness checks enabled. Do not claim that batch 1 is accelerated; report the observed per-batch tradeoff.

## 37. H200 adaptive-TC crossover check at batches 2 and 3 (2026-11-30)

The user ran the paired benchmark for batch sizes 2 and 3, with prompt length 32, 32 generated tokens, BF16 greedy decoding, and five repetitions. Both workloads passed exact generation-token, router-ID, router-gate, router-input, and expert-output comparison checks across all 1,024 route records. The route-locked small-TC layer-0 replay matched stock expert output exactly at the model boundary in both workloads.

| Batch | Stock median (s) | Adaptive-TC median (s) | Stock tok/s | Adaptive-TC tok/s | Result |
|---:|---:|---:|---:|---:|---|
| 2 | 1.2504 | 1.2732 | 51.18 | 50.27 | adaptive-TC 1.8% slower |
| 3 | 1.6887 | 1.3461 | 56.85 | 71.32 | adaptive-TC 20.3% lower latency; 25.5% higher throughput |

The observed crossover is between batch 2 and batch 3 for this H200 Mixtral workload. Combined with the prior results, adaptive-TC is slower than stock at batches 1 and 2, faster at batches 3 through 16, and exact in the tested generation route checks for each. Treat the batch-2 difference as small and confirm it with a paired grouped-path comparison or repeated run before setting a dispatch boundary. Next compare grouped versus adaptive-TC specifically at batch 2, then repeat a representative set (batches 1, 2, 3, 4, 8, 12, 16) with additional prompts or longer lengths. The current `M<=12` small-TC threshold should be revised only after that validation; preserve grouped at larger M.

CSV saved on H200: `/scratch/sa9876/moehotspot/mixtral_triton_generation_20261130_182608.csv`.

## 38. H200 grouped-path control at batch 2 (2026-12-01)

The user ran the same batch-2, prompt-32, output-32, BF16 greedy workload with `--execution grouped`, five repetitions. Generated IDs matched stock, and all 1,024 router records, router inputs, and expert outputs matched exactly. Stock median was `1.2495 s` (`51.22` tokens/s; peak `88.32 GiB`); grouped Triton median was `1.3758 s` (`46.52` tokens/s; peak `87.04 GiB`). Thus grouped was about `10.1%` slower in latency (about `9.2%` lower throughput) than stock at batch 2.

Compare the prior adaptive-TC batch-2 result (`1.2732 s`, `50.27` tokens/s; exact routes) with this grouped control: adaptive-TC was about `7.5%` lower latency and `8.1%` higher throughput than grouped, but remained about `1.9%` slower than stock. These are separate paired-to-stock sessions with very similar stock medians (`1.2504 s` vs `1.2495 s`); still treat the small gap as a near-crossover result and repeat before adopting a dispatch boundary. The practical observed picture is: use stock for batches 1–2 if avoiding regressions is the goal; adaptive-TC has measured gains beginning at batch 3; grouped is the faster custom option at batch 16 among tested paths. Validate with more prompts/lengths and repeated measurements before finalizing.

CSV saved on H200: `/scratch/sa9876/moehotspot/mixtral_triton_generation_20261201_160727.csv`.

## 39. H200 adaptive-TC results at batches 13–15 (2026-12-01)

The user ran adaptive-TC at batch sizes 13, 14, and 15, with prompt/output lengths 32/32 and five timed repetitions. Because these decode batch sizes exceed the current small-TC threshold (12), adaptive-TC selected grouped execution for both prefill and decode. All three workloads matched stock generated IDs, all 1,024 per-layer route records (IDs and gates), router inputs, and expert outputs exactly; changed expert rows were zero.

| Batch | Stock median (s) | Adaptive-TC median (s) | Stock tok/s | Adaptive-TC tok/s | Latency reduction | Throughput speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 13 | 6.1630 | 1.5502 | 67.50 | 268.35 | 74.8% | 3.98x |
| 14 | 6.6689 | 1.5769 | 67.18 | 284.10 | 76.4% | 4.23x |
| 15 | 7.0263 | 1.5776 | 68.32 | 304.26 | 77.5% | 4.45x |

The route-locked first-decode replay again showed exact grouped and small-TC full expert outputs at the BF16 model boundary; the stage-level small-TC down projection had small nonzero FP32-level error, while gate+up and SwiGLU matched exactly. These results extend correct end-to-end speedups through batch 15. At batch 16, adaptive-TC also uses grouped for decode and previously measured `1.7448 s`, `293.44` tokens/s, exact routes. The H200 data now shows substantial gains from grouped at large batch sizes. However, the currently configured threshold sends batch 12 to small-TC (`2.0082 s`, 191.22 tokens/s), while batch 13 switches to grouped (`1.5502 s`, 268.35 tokens/s); batch size itself also changes, so directly compare grouped versus adaptive-TC at batch 12 before moving the threshold. Next run grouped at batch 12, and preferably at batch 8, then repeat successful points for stability and test additional sequence lengths/prompts.

CSV saved on H200: `/scratch/sa9876/moehotspot/mixtral_triton_generation_20261201_191444.csv`.

## 40. H200 grouped-path control at batch 12 (2026-12-01)

The user ran the same batch-12, prompt-32, output-32, BF16 greedy workload with `--execution grouped`, five repetitions. Generated IDs matched stock, and all 1,024 router records (expert IDs and gates), router inputs, and expert outputs matched exactly. Stock median was `5.7624 s` (`66.64` output tokens/s; peak `94.97 GiB`); grouped Triton median was `1.5417 s` (`249.08` tokens/s; peak `87.16 GiB`). Grouped therefore reduced latency by about `73.2%` and delivered about `3.74x` the aggregate output throughput of stock for this run.

This is a direct same-batch control against the earlier adaptive-TC batch-12 result, which selected small-TC for decode: adaptive-TC median `2.0082 s`, `191.22` tokens/s. Grouped at batch 12 was about `23.2%` lower latency and `30.3%` higher throughput than adaptive-TC, with both paths passing exact token and route checks. This shows that the current rule selecting small-TC for decode batch sizes through 12 is not optimal at batch 12. It does not establish the best switch point: the batch-12 result compares the full-generation execution modes, and the small-TC versus grouped decode crossover still needs measurements at intermediate batch sizes (especially 3, 4, and 8) using the same prompt/output lengths.

CSV saved on H200: `/scratch/sa9876/moehotspot/mixtral_triton_generation_20261201_193949.csv`.

Next: compare grouped against adaptive-TC at batch sizes 3, 4, and 8, keeping the five-repeat 32-token prompt/32-token generation workload and exact correctness checks. Then set or retain the decode dispatch threshold from paired results, repeat the selected operating points to assess run-to-run variation, and test at least one longer prompt and output length before making a final speedup claim.

## 41. H200 grouped versus adaptive-TC at batches 3, 4, and 8 (2026-12-01)

The user ran both execution modes on H200 with the same Mixtral model, BF16 precision, greedy decoding, 32 prompt tokens, 32 generated tokens per request, and five timed repetitions. Every tested run passed exact generated-token checks and exact comparison of all 1,024 router records, router inputs, and expert outputs.

| Batch | Stock median (s) | Grouped median (s) | Adaptive-TC median (s) | Grouped tok/s | Adaptive-TC tok/s | Faster custom path |
|---:|---:|---:|---:|---:|---:|---|
| 3 | 1.6818 | 1.5389 | 1.3168 | 62.38 | 72.90 | Adaptive-TC (14.4% lower latency) |
| 4 | 2.0979 | 1.5803 | 1.3876 | 81.00 | 92.24 | Adaptive-TC (12.2% lower latency) |
| 8 | 3.8712 | 1.6297 | 1.6773 | 157.09 | 152.63 | Grouped (2.8% lower latency) |

Both custom modes beat stock at all three batch sizes. At batches 3 and 4, Adaptive-TC's small-TC decode is faster than grouped; by batch 8 grouped is slightly faster. Together with the batch-12 control, where grouped was 23.2% faster than Adaptive-TC, the observed custom-kernel crossover is between batches 4 and 8 for this 32/32 workload. The 2.8% batch-8 difference is small and should be repeated before choosing the switch point. For now, the evidence supports small-TC for very small decode batches and grouped for larger ones, but does not yet justify an exact cutoff.

CSV files: grouped `/scratch/sa9876/moehotspot/mixtral_triton_generation_20261201_223820.csv`; adaptive-TC `/scratch/sa9876/moehotspot/mixtral_triton_generation_20261201_224431.csv`.

Next: measure grouped and Adaptive-TC at batches 5, 6, and 7 with the same workload, then repeat batches 4, 6, 8, and 12 to check run-to-run stability. Use those paired measurements to select the decode dispatch threshold; afterward validate it on another prompt/output length.

## 42. H200 grouped versus adaptive-TC at batches 5–7 (2026-12-01)

The user extended the same H200 comparison to batches 5, 6, and 7 (BF16 greedy generation, prompt length 32, 32 generated tokens per request, five timed repetitions). Each run passed exact generated-token validation and exact comparison of all 1,024 route records, router inputs, and expert outputs.

| Batch | Stock median (s) | Grouped median (s) | Adaptive-TC median (s) | Grouped tok/s | Adaptive-TC tok/s | Faster custom path |
|---:|---:|---:|---:|---:|---:|---|
| 5 | 2.5953 | 1.5677 | 1.4564 | 102.06 | 109.86 | Adaptive-TC (7.1% lower latency) |
| 6 | 3.0177 | 1.5828 | 1.5229 | 121.31 | 126.07 | Adaptive-TC (3.8% lower latency) |
| 7 | 3.4620 | 1.5990 | 1.6102 | 140.09 | 139.11 | Grouped (0.7% lower latency) |

The observed crossover is now narrowed to between batches 6 and 7 for this exact workload: small-TC decode is faster at batches 5–6, while grouped is marginally faster at 7. The batch-7 gap is only `0.7%`, so it may be measurement noise; do not lock the dispatch cutoff to 6 without repeating grouped and Adaptive-TC at batches 6–8, ideally in the same allocation. Both execution modes still beat stock at all three batch sizes and preserve exact outputs and routes.

CSV files: grouped `/scratch/sa9876/moehotspot/mixtral_triton_generation_20261201_230523.csv`; adaptive-TC `/scratch/sa9876/moehotspot/mixtral_triton_generation_20261201_231206.csv`.

Next: repeat grouped and Adaptive-TC at batches 6, 7, and 8, then compare the variation across the five individual timings as well as their medians. If grouped consistently wins at 7, set the small-TC decode threshold to 6 for this workload; then validate the dispatch at another prompt/output length and with multiple prompt sets before making a general claim.

## 43. H200 repeat of grouped versus adaptive-TC at batches 6–8 (2026-12-01)

The user repeated the batch-6/7/8 comparison in the same setup: H200, BF16 greedy decoding, prompt length 32, 32 generated tokens per request, and five timed repetitions. Both implementations passed exact generated-token, router-ID/gate, router-input, and expert-output comparisons in all three batches.

| Batch | Stock median (s) | Grouped median (s) | Adaptive-TC median (s) | Grouped tok/s | Adaptive-TC tok/s | Faster in this repeat |
|---:|---:|---:|---:|---:|---:|---|
| 6 | 3.0183 | 1.6321 | 1.5174 | 117.64 | 126.54 | Adaptive-TC (7.0% lower latency) |
| 7 | 3.4640 | 1.6459 | 1.5964 | 136.09 | 140.32 | Adaptive-TC (3.0% lower latency) |
| 8 | 3.8695 | 1.6518 | 1.6655 | 154.98 | 153.71 | Grouped (0.8% lower latency) |

This repeat reverses the first run's tiny batch-7 result: Adaptive-TC now wins at 7, while grouped remains slightly faster at 8 in both runs. Taken together, batch 6 favors Adaptive-TC in both runs; batch 7 is effectively near the crossover (the winner changes between runs); batch 8 slightly favors grouped in both. A practical candidate for this tested 32/32 workload is therefore small-TC through batch 7 and grouped from batch 8, but the batch-7 distinction is not robust enough to claim a material advantage. Keep the threshold provisional and validate with longer prompts and outputs. Both modes beat stock at every measured point here.

CSV files: grouped `/scratch/sa9876/moehotspot/mixtral_triton_generation_20261201_232032.csv`; adaptive-TC `/scratch/sa9876/moehotspot/mixtral_triton_generation_20261201_232741.csv`.

Next: the short-prompt crossover is characterized well enough to move to workload realism. Add or run prefill/decode-separated measurements, then test prompt lengths such as 32, 512, and 2,048 tokens at representative batches. Report time-to-first-token/prefill latency and decode tokens/s separately. Preserve the correctness checks. Use the crossovers to revise the current M<=12 rule only after seeing those longer-context results.

## 44. Long-prompt generation sweep exposes route-parity failures (2026-12-02)

The user ran grouped and adaptive-TC on H200 for prompt lengths 32, 512, and 2,048 tokens, with batches 1, 4, and 8 and 32 generated tokens per request. At prompt length 32, both modes completed all three batches. Generated IDs and all 1,024 route, router-input, and expert-output records matched exactly. Stock/grouped/adaptive-TC medians and aggregate output throughput were:

| Batch | Stock (s / tok/s) | Grouped (s / tok/s) | Adaptive-TC (s / tok/s) |
|---:|---:|---:|---:|
| 1 | 0.8015 / 39.92 | 1.4824 / 21.59 | 1.1273 / 28.39 |
| 4 | 2.0959 / 61.07 | 1.5652 / 81.78 | 1.3948 / 91.77 |
| 8 | 3.8711 / 66.13 | 1.6271 / 157.34 | 1.6873 / 151.72 |

These repeat the previous short-prompt pattern: custom execution loses at batch 1, while both Triton paths beat stock at batches 4 and 8. Adaptive-TC is faster at batch 4; grouped is slightly faster at batch 8.

Longer prompts did not pass the strict route checks consistently, so their timing comparisons are incomplete or invalid for the project's same-router criterion:

| Prompt | Mode / batch | Correctness finding | Timing status |
|---:|---|---|---|
| 512 | Grouped / 1 | Generated IDs matched, but 7 expert rows changed; first route-ID mismatch at layer 30, forward 7. | Stopped before Triton timing. |
| 512 | Adaptive-TC / 1 | Generated IDs and selected expert IDs matched; gate tensors were not exact. First gate drift at layer 23, forward 28; first router-input drift at layer 22, forward 28. | Timed at 1.2229 s (26.17 tok/s) vs stock 0.8316 s (38.48 tok/s), but it fails exact gate parity and is about 47% slower by latency. |
| 512 | Adaptive-TC / 4 | Generated IDs matched, but 27 expert rows changed; first route mismatch at layer 30, forward 7. | Stopped before Triton timing. |
| 2,048 | Grouped / 1 | Generated IDs matched, but 6 expert rows changed; first route mismatch at layer 27, forward 10. | Stopped before Triton timing. |
| 2,048 | Adaptive-TC / 1 | Generated IDs matched, but 22 expert rows changed; first route mismatch at layer 10, forward 7. | Stopped before Triton timing. |

The run therefore does not establish long-context speedups. It shows that matching generated text alone is insufficient: even when the same output token sequence appears, router gates or selected experts can differ. The small-TC captured first-decode replay remained exact, but the full autoregressive trajectory at longer contexts diverged later. The first observed drift locations are diagnostics, not proof of the underlying cause. The 512-token runs at batch 8 and the 2,048-token runs at batches 4 and 8 did not complete because validation aborts each process at its first route mismatch.

Next: stop the broad long-context speed sweep until parity is understood. Reproduce the earliest drift with a fixed long-prompt input and compare stock versus Triton layer outputs, router inputs, and gates stage by stage; investigate BF16 accumulation/combine ordering and full prefill outputs. Only benchmark long-context performance after exact route IDs are preserved and gate differences are characterized. Keep the short-prompt results reported separately.

## 45. Evaluation target updated: real-time Mixtral serving (2026-12-02)

The project target is interactive, real-time Mixtral inference, not only fixed-batch offline generation throughput. The current benchmark is a useful kernel/full-model comparison, but it has fixed prompts and batch sizes, no client request arrivals or queueing, and reports one total `generate()` latency plus aggregate output tokens/s. It does not report time-to-first-token (TTFT), time-per-output-token (TPOT), inter-token latency (ITL), or tail percentiles. Therefore the existing results are preliminary and should not be presented as a real-time serving result.

Research and evaluation references consulted:

- MoE-Gen studies single-GPU MoE throughput and module-based batching, emphasizing that batch sizes useful for expert modules can differ from ordinary model-level batching. Its offline/high-throughput focus is relevant to kernel design, but it is not by itself an interactive serving evaluation: [MoE-Gen (2025)](https://arxiv.org/abs/2503.09716).
- MoE-Inference-Bench evaluates the effects of batch size and sequence length across multiple MoE models, including Mixtral, and considers routing overhead and expert imbalance: [MoE-Inference-Bench (2025)](https://arxiv.org/abs/2508.17467).
- vLLM's serving benchmark reports request and token throughput plus TTFT, TPOT, and ITL percentiles; its documentation also warns that benchmark metric definitions and measurement points need to be stated explicitly: [vLLM benchmark CLI](https://docs.vllm.ai/en/stable/benchmarking/cli/).

Research-aligned plan:

1. Resolve long-context numerical drift before further performance claims. Require exact selected expert IDs; characterize gate-weight differences with a stated tolerance and compare layer outputs/logits. Generated-text equality alone is not sufficient.
2. Retain paired stock-Transformers versus Triton measurements for kernel attribution, but add realistic prompt/output lengths and request concurrency. Separate prefill/TTFT from decode/TPOT and report p50/p95/p99 plus request and output-token throughput.
3. Include a serving-system baseline (for example, a supported vLLM Mixtral configuration) if integration is feasible. Clearly distinguish this system-level comparison from the kernel-only Transformers comparison; match model, precision, GPU, prompt/output workload, cache policy, and concurrency.
4. Select the adaptive dispatch from measured expert-row counts, routing imbalance, and packing/dispatch costs, not only the request batch size. Report the chosen path and crossover for prefill and decode separately.
5. Test a controlled matrix of short/medium/long prompts and output lengths under low and increasing request arrival rates. Include repeated runs and tail latency; report any workload where the Triton path loses or fails correctness.

Current limitation: the long-context run at 512/2,048 prompt tokens changed expert selections in several configurations, and one case retained expert IDs while gate tensors differed. No long-context Triton speedup is established. Resume with parity diagnostics, then build the serving-style benchmark before claiming real-time applicability.

## 46. Focused reproduction of first long-context drift (2026-12-02)

The user reran grouped Triton at batch 1 with a 512-token prompt and only 8 generated tokens. This reproduces the first observed discrepancy from the broader sweep: generated IDs and selected expert IDs remained identical through the eight outputs, but the first router-gate difference and first router-input difference both occurred at layer 12, forward 7. Gate max abs error was `5.818248e-03` (RMS `8.192156e-05`, relative L2 `1.535980e-04`); router-input max abs error was `7.812500e-03` (RMS `1.577639e-04`, relative L2 `1.992922e-04`); the corresponding expert-output max abs error was `7.812500e-03` (RMS `8.840546e-04`, relative L2 `3.042418e-03`). This pins the earliest captured mismatch to the input/router stage at layer 12 on forward 7, before any selected-expert ID changes in this 8-token run. It does not identify the arithmetic source.

The script proceeded to one timed run despite gate weights differing, because its hard stop checks generated IDs and selected expert IDs, not exact router gates. The resulting `0.4444 s` Triton versus `0.2350 s` stock figures are single-repeat diagnostic timings and must not be reported as a valid performance comparison; Triton is also slower in this tiny run. CSV: `/scratch/sa9876/moehotspot/mixtral_triton_generation_20261202_193627.csv`.

Added a `--combine-mode {fp32,bf16-ordered}` option locally to the generation benchmark, passing the mode to the Triton expert implementation and the captured first-decode replay. The updated script has not yet been transferred or run on HPC. Next transfer it and repeat this exact prompt-512/batch-1/8-output diagnostic with `--combine-mode bf16-ordered`; compare whether the first layer/forward drift moves or disappears. Keep the result diagnostic-only, not a speed claim. The run will provide evidence about accumulation order but will not by itself prove causality.

## 47. First BF16-ordered combine experiment and diagnostic correction (2026-12-04)

The user ran grouped execution with `--combine-mode bf16-ordered` on H200 for batch 1, prompt length 512, and 8 generated tokens. Generated token IDs still matched, but expert IDs diverged on 1,358 routed rows across the captured trace; the first mismatch was already in layer 1, forward 0, token row 171 (`[5, 1]` vs `[1, 5]`). The first router-input difference was layer 1, forward 0 (max abs `2.343750e-02`, RMS `9.303931e-04`, relative L2 `5.159676e-03`), and the first expert-output difference was layer 0, forward 0 (max abs `3.906250e-03`, RMS `6.350662e-05`, relative L2 `2.695653e-03`). Validation stopped before Triton timing. This combine-mode implementation is worse than the FP32 mode for this prompt and cannot be used to claim parity.

Inspection found the diagnostic implementation sorted route contributions by expert but submitted all of them through one `index_add_`. Since each token is updated by multiple experts, that does not enforce the sequential BF16 accumulation order used by Transformers' per-expert loop. Updated `moe_fixed_triton_baseline.py` locally to perform one BF16 `index_add_` per expert in ascending expert order, matching the reference update structure more closely. This corrected diagnostic change has not yet been transferred or run on H200. It may still differ for other reasons, so the next step is a repeat of the same prompt-512/batch-1/8-output check with the corrected combine mode; do not time it as a performance experiment.

## 48. Repeated BF16-ordered run still fails at the prompt pass (2026-12-04)

The user repeated grouped, BF16-ordered combination at batch 1, prompt length 512, and 8 generated tokens. Generated token IDs matched stock, but selected experts differed on 1,361 routed rows. The first discrepancy remained in layer 0's expert output during forward 0 (max abs `3.906250e-03`, RMS `6.350662e-05`, relative L2 `2.695653e-03`); the first router-input/gate mismatch remained at layer 1, forward 0 (router-input max abs `2.343750e-02`, RMS `9.303931e-04`, relative L2 `5.159676e-03`; gate max abs `4.417225e-01`, RMS `2.661499e-02`, relative L2 `4.990152e-02`). The run stopped before Triton timing. This is effectively the same first-drift pattern as the preceding BF16-ordered attempt, so BF16-ordered mode has not restored parity.

The user's `grep -n "one expert at a time"` produced no visible match. That literal phrase spans two comment lines in the local source, so the empty grep alone does not prove the updated per-expert loop was absent on HPC. Before attributing this repeat to the corrected implementation, verify the actual code on the compute node with `sed -n '322,345p' moe_fixed_triton_baseline.py` or `grep -n "for expert_idx in range(experts)" moe_fixed_triton_baseline.py`. If the per-expert loop is present, the next diagnostic should compare the captured layer-0 prefill expert output against stock under fixed routes/gates, breaking down projection, activation, and combine separately. If it is absent, transfer the corrected baseline file before repeating. Do not run another long-context timing sweep yet.

## 49. Sequential combine confirmed; isolate layer-0 prefill next (2026-12-04)

The user confirmed on HPC that `moe_fixed_triton_baseline.py` contains `for expert_idx in range(experts)` at line 333. Therefore the repeated BF16-ordered mismatch was observed with the sequential per-expert combine correction actually present; this combine change did not restore long-prompt parity. The first mismatch remains at layer 0's expert output during the 512-token prefill, followed by changed routes at layer 1. The generated token IDs still match for 8 outputs, but this does not satisfy route parity.

Expanded `tools/diagnostics/mixtral_one_block_forward_check.py` locally so grouped execution can accept a long input (the former 16-token limit now applies only to small-GEMV), and changed it to use the same first prompt and token-extension helper as the generation benchmark. This checker runs a single full-model forward, patches only layer 0, and reports the first expert-output difference, route/gate differences, hidden-state errors, and logits; it avoids autoregressive decode and isolates the prompt-pass discrepancy using the same 512 token IDs. The updated checker and current `moe_fixed_triton_baseline.py` have not yet been transferred or run on HPC.

Next: transfer both updated files and run the one-block checker with 512 input tokens, grouped execution, `bf16-ordered` combine, BF16-rounded SiLU, and `--patch-scope first`. If layer-0 output differs, follow with a fixed-route stage diagnostic (gate+up, SwiGLU, down projection, then combine); if layer 0 matches, investigate where later layers begin to drift. Do not collect performance numbers in this correctness diagnostic.

## 50. One-layer prefill check confirms layer-0 numerical drift (2026-12-04)

The user ran the single-forward check on the same 512-token prompt, patching only layer 0 with grouped execution, BF16-ordered combine, and BF16-rounded SiLU. The layer-0 router IDs and gates matched stock exactly, but the layer-0 expert output differed (max abs `3.906250e-03`, RMS `6.350662e-05`, relative L2 `2.695653e-03`). Layer 1 then showed changed expert IDs for 3 prompt rows; route changes spread to later layers. Hidden-state relative-L2 error rose from `2.243917e-03` after layer 0 to `1.251507e-01` after layer 31. Full-forward logits had max abs `11.78125`, RMS `0.4866785`, relative L2 `0.1612941`; one of 512 per-position top-1 predictions differed and mean KL was `3.290861e-04`. This is not generation timing. It demonstrates that the small layer-0 MoE output discrepancy can lead to substantial full-network divergence even though the router's initial IDs/gates are unchanged. The one-block check does not identify which internal stage causes that layer-0 discrepancy.

Updated `tools/diagnostics/mixtral_stage_parity_check.py` locally to accept 512 tokens, use the same `PROMPTS[0]` tokenization as the generation benchmark, print only the first 8 route rows plus expert load counts, and combine each expert's contributions in sequential expert order. It reports gate+up, both SwiGLU variants, down projection, per-route weighted contributions, and combined layer output on the actual stock layer-0 prefill inputs/routes/gates. This updated diagnostic has not been transferred or run on HPC. Next transfer it along with `moe_fixed_triton_baseline.py` and run `python tools/diagnostics/mixtral_stage_parity_check.py --tokens 512`; use the first stage with a material error to guide the fix. Do not run another full-model or performance sweep until layer-0 parity is understood.


## 51. Layer-0 prefill stage comparison (2026-12-04)

The user ran the stage diagnostic on the same 512-token first prompt. Layer 0 routed `1024` token-expert rows across experts as `[128, 141, 66, 210, 129, 187, 56, 107]`, showing nonuniform expert loads for this prompt. Gate+up projection matched the Transformers per-expert reference exactly. The current SwiGLU path differed (relative L2 `2.366979e-03`), while the BF16-rounded-SiLU activation matched exactly. With the BF16-rounded-SiLU candidate, down projection relative L2 fell to `2.400322e-04`; weighted contributions were at `2.293481e-04` relative L2 and the manually combined BF16 output at `2.363760e-04`. The current activation path had larger down-projection/contribution/combine differences (relative L2 `2.105864e-03`, `2.856960e-03`, and `2.854272e-03`, respectively). This confirms that matching Transformers' BF16 SiLU intermediate is important; the remaining staged grouped projection/combine error is much smaller but nonzero.

There is a discrepancy to resolve before choosing a fix: the preceding full one-block run with BF16-rounded SiLU and BF16-ordered combine reported a first-layer expert-output relative-L2 error of `2.695653e-03`, about an order of magnitude larger than the stage script's manually reconstructed combined-output error (`2.363760e-04`). The two diagnostics used the same intended prompt/routes, but the staged check has not yet compared its manual recombination directly against `fixed_grouped_moe`'s output. Updated `tools/diagnostics/mixtral_stage_parity_check.py` locally to run the actual `fixed_grouped_moe` output under both `fp32` and `bf16-ordered` combine using the captured stock first-layer inputs/routes/gates, then compare each against both stock output and the stage reconstruction. This reconciliation code has not been transferred or run on HPC.

Next: transfer the updated stage script and run it again at 512 tokens. Compare the four new `fixed_grouped_moe output` lines with the manual combined-output metrics. Only after reconciling this should we modify arithmetic or revisit full-model generation. No speed claim follows from this stage diagnostic.


## 52. Correction: stage output was not the stock-module reference (2026-12-04)

Correction to the previous entry: the pasted stage-check output did not contain the newer actual-Transformers-output comparison. Its labels “vs stock expert output” referred to the script's manually reconstructed per-expert `F.linear` reference, not a captured output from `first_moe.experts`. Therefore the reported BF16-ordered relative-L2 error `2.363760e-04` and FP32-combine error `2.275077e-03` do not establish parity against the real Transformers module. They only compare two implementations against that manual reconstruction. The stage diagnostic's finding that BF16-rounded SiLU exactly matched the rounded activation candidate remains useful, but the true expert-module comparison was missing from that run.

The user then reran `tools/diagnostics/mixtral_one_block_forward_check.py` for the same 512-token prompt, grouped path, BF16-ordered combine, BF16-SiLU activation, and first-layer-only patch. This checker captures the actual stock expert-module output. It reports layer-0 expert-output max abs `3.906250e-03`, RMS `6.350662e-05`, relative L2 `2.695653e-03`. Layer 0 routes and gates match, but 3 rows already route differently in layer 1; differences spread through later layers. Final-logit relative L2 is `0.1612941`, one of 512 next-token argmaxes differs, and mean per-position KL is `3.290861e-04`. Thus the full-model parity issue is real and the manually reconstructed `2.36e-4` figure was not evidence against it.

I corrected the local `tools/diagnostics/mixtral_stage_parity_check.py` to hook and save the actual Transformers expert-module output, then report both `fp32` and `bf16-ordered` `fixed_grouped_moe` results against that captured output as well as against the manual references. The actual-stock comparison is now inside the loop for both combine modes. This corrected diagnostic still needs to be transferred to HPC and run at 512 tokens. Next compare its actual-module error metrics with the one-block check before changing arithmetic or making speed claims. No performance result follows from these correctness checks.

## 53. Actual Transformers hook resolves the 512-token stage discrepancy (2026-12-04)

The user transferred and ran the corrected `tools/diagnostics/mixtral_stage_parity_check.py --tokens 512`. This run now hooks the actual Transformers layer-0 `experts` module output and compares both `fixed_grouped_moe` combine modes against it. Gate+up projection remains bit-identical. BF16-rounded SiLU matches the manual rounded activation exactly; the down projection and subsequent combined values still differ slightly.

Against the actual Transformers expert output, grouped `fixed_grouped_moe` with FP32 combine has max abs `2.268553e-03`, RMS `3.883570e-05`, relative L2 `1.648452e-03`. BF16-ordered combine has max abs `3.906250e-03`, RMS `6.350662e-05`, relative L2 `2.695653e-03`. Therefore FP32 combine is closer on all three reported metrics for this 512-token prefill input (about 39% lower relative-L2 error than BF16-ordered). The manual F.linear reference itself differs from the actual Transformers module by relative L2 `2.703223e-03`; BF16-ordered helper output exactly matches the manual BF16-SiLU combine, explaining why the previous manual-reference comparison made BF16-ordered appear much better. That apparent advantage was an artifact of comparing against the manual reconstruction instead of the real module output.

This is a positive diagnostic result for FP32 combination at this one layer/input, not a parity pass or speedup. It does not yet tell us whether the lower layer-0 error preserves later router IDs on the full 512-token forward. Next run `tools/diagnostics/mixtral_one_block_forward_check.py --tokens 512 --execution grouped --combine-mode fp32 --activation-mode bf16-silu --patch-scope first`; inspect layer-1-and-later route IDs, final logits, top-1 agreement, and KL. Then run the all-layer generation check only if route/output validation is acceptable. The existing batch-1, 512-prompt, 8-token FP32-combine generation run was slower than stock (0.444 s vs 0.235 s); correctness and performance must be evaluated separately. Do not describe the long-prompt path as accelerated based on current evidence.

## 54. FP32 combine passes the 512-token full-forward check at the BF16 boundary (2026-12-04)

The user ran `tools/diagnostics/mixtral_one_block_forward_check.py` on the same 512-token prompt with grouped execution, FP32 combine, BF16-SiLU activation, and only layer 0 patched. The patched layer-0 expert output, all 32 layers' hidden states, full logits, top-1 predictions, and KL were reported as exactly equal to stock (all numerical differences and KL were zero). Router IDs and gate weights were also exactly equal at every layer. This is a strong correctness result for one full-model forward on this prompt, with Triton replacing expert execution in layer 0.

This does not contradict the stage checker’s raw FP32 output difference (`1.648452e-03` relative L2). `fixed_grouped_moe(..., combine_mode="fp32")` returns an FP32 accumulation buffer. The full-model wrapper explicitly casts that result back to the hidden-state dtype (BF16) before returning it to Mixtral. The stage checker compared the uncast FP32 buffer against the stock BF16 expert output; the one-block checker compared the post-cast module output. The cast removes the difference for this input, as confirmed by the exact-zero full-forward metrics. The raw FP32 discrepancy is therefore diagnostic, but it is not the value consumed by subsequent model layers.

I updated local `tools/diagnostics/mixtral_stage_parity_check.py` to report both raw helper output and the output after the BF16 model-boundary cast against the captured stock expert output, so future stage runs make the distinction explicit. This updated diagnostic has not been transferred or rerun. Next, run the one-block checker with `--patch-scope all` at 512 tokens to validate Triton execution in all 32 MoE layers for full forward; then run the autoregressive generation benchmark at a long prompt and verify generated tokens and routes before evaluating latency. Current zero-difference evidence is for one prompt and full forward, not for the all-layer autoregressive path or broad workload coverage.

## 55. All-layer Triton exact match for 512-token full forward (2026-12-04)

The user ran `tools/diagnostics/mixtral_one_block_forward_check.py --tokens 512 --execution grouped --combine-mode fp32 --activation-mode bf16-silu --patch-scope all`. Triton expert execution was used in all 32 MoE layers. Every layer's router IDs and gates matched stock exactly; all per-layer hidden-state differences, full-logit differences, and KL were zero; every position's top-1 prediction matched. This establishes bitwise-equivalent model-boundary results for a 512-token full forward with all expert layers patched, for this prompt/configuration.

The interactive Slurm step received SIGTERM only after all correctness output, PASS, and completion note had printed, followed by the shell returning to the login node. Treat the diagnostic as completed; the cancellation/disconnect is not a correctness failure. This command does not benchmark latency and does not exercise cached autoregressive decoding.

Next run the generation benchmark with the same 512-token prompt and grouped FP32 combine, at batch 1, 8 output tokens, and multiple repeats. Verify generated IDs and expert IDs first; inspect gate deltas and the first mismatch if any; then use stock-versus-Triton latency only if validation completes. A prior one-repeat run reported matching generated IDs and expert IDs but a small gate difference late in decoding, and Triton was slower than stock (0.444 s vs 0.235 s), so expect this test to be primarily a decode-parity check, not evidence of speedup.

## 56. Grouped long-prompt prefill is exact, but grouped cached decoding diverges (2026-12-04)

After correcting the working directory and writing logs under `/scratch`, the user ran `mixtral_triton_generation_benchmark.py` at batch 1, prompt length 512, 8 generated tokens, 5 repeats, grouped execution, and FP32 combine. The stock path completed at median `0.2243 s` (35.67 output tokens/s). The Triton path stopped at route validation before its timing runs, so there is no Triton latency or speedup result for this configuration.

Generated token IDs matched stock for the tested eight outputs, but strict router validation failed: 6 token rows selected different experts among 256 route records. The first router-input and expert-output differences appeared at layer 15, forward 1 (the first decode forward after prompt prefill). Router-input error was max abs `7.812500e-03`, RMS `3.300002e-04`, relative L2 `3.487201e-04`; gate error was max abs `4.094505e-02`, RMS `7.581131e-04`, relative L2 `1.421419e-03`. The first changed expert IDs appeared at layer 25, forward 3, row 0 (`[7,1]` vs `[7,2]`). This differs from the preceding all-layer 512-token full-forward check, which was exactly equal. Evidence therefore points to a cached autoregressive decode issue, not a 512-token full-prefill mismatch.

Next test `adaptive-tc` on the same prompt and decode length. With batch 1, this should select grouped execution for the 512-token prefill and small-TC for each one-token decode step. It tests whether the decode-specific small-TC path prevents the layer-15 drift. Keep the generation benchmark's route/token validation enabled; if it fails, stop and diagnose the first differing layer's cached router input before performance comparisons. Do not report a Triton speedup from the aborted grouped run.

## 57. Adaptive-TC still diverges at the same cached-decode location (2026-12-04)

The user ran adaptive-TC at batch 1, prompt length 512, 8 generated tokens, FP32 combine, and 5 requested timed repeats. Stock median was `0.2324 s` (34.43 output tokens/s). The Triton run again failed route validation before Triton timing, so no speed comparison is available. Generated IDs for the eight output tokens matched stock, but 7 token rows selected different experts. The first router-input difference remained at layer 15, first decode forward: max abs `7.812500e-03`, RMS `3.300002e-04`, relative L2 `3.487182e-04`. The first expert-output difference was also layer 15, forward 1 (relative L2 `2.642566e-03`); the first changed expert IDs appeared at layer 25, forward 3. Gate differences began at layer 15 (max abs `4.369664e-02`, RMS `7.523805e-04`, relative L2 `1.410666e-03`). Small-TC still matched the stock layer-0 first-decode output exactly in its isolated replay, but this does not establish layer-15 behavior.

Thus adaptive-TC did not fix the grouped long-prompt decode mismatch. The full 512-token all-layer forward remains an exact prefill result; the unresolved difference is in cached autoregressive decode, with the same first divergence location under grouped and adaptive-TC. Generated-token agreement alone is insufficient because router IDs differ, and both failed runs stopped before timing.

I extended local `mixtral_triton_generation_benchmark.py` with two diagnostics: a stock-vs-stock repeatability trace, and isolated replay of the captured stock first-decode input/routes at layer 15 through grouped, small-GEMV, and small-TC kernels (in addition to the existing layer-0 replay). Transfer this updated script and rerun the adaptive-TC 512/8 check. If layer-15 small-TC replay matches stock at the BF16 boundary, investigate the upstream path that first changes the layer-15 router input; if it does not, investigate small-TC arithmetic at layer 15. The stock-vs-stock trace checks whether the reference itself is deterministic. Keep timing claims on hold until the route-validation run passes.

## 58. Layer-15 locked-input replay passes; decode drift is upstream (2026-12-05)

The user transferred and reran the adaptive-TC 512-prompt/8-token generation diagnostic. The stock-vs-stock control reported identical generated token IDs and expert IDs, but not bitwise-identical numeric traces late in decoding: the first gate/router-input/expert-output difference was layer 22, forward 6, with gate relative L2 `8.96e-05` and expert-output relative L2 `2.02e-03`. This establishes a small numerical variability floor in stock generation; exact gate equality is not a suitable standalone criterion. The stock repeat did not change selected experts.

The adaptive-TC candidate still first differed from the captured stock path at layer 15, first decode step: router-input relative L2 `3.487182e-04`, gate relative L2 `1.295365e-03`, expert-output relative L2 `2.642566e-03`. Greedy generated IDs matched, but 5 token rows chose different experts, with the first changed IDs at layer 25, forward 3. The benchmark stopped before Triton timing.

The new locked-input replay fed stock layer-15 first-decode inputs, expert IDs, and gates directly to the kernels. Both grouped and small-TC outputs matched the actual stock layer-15 expert output exactly after the BF16 boundary cast. Small-GEMV had relative-L2 error `1.064525e-03`. Thus small-TC's layer-15 expert calculation itself is not the source when inputs/routes are held fixed; the full candidate reaches layer 15 with a different router input. The layer-0 small-TC replay was also exact. We need locate where that cached-decode input first changes, rather than retuning the layer-15 expert kernel from this evidence alone.

I updated local `mixtral_triton_generation_benchmark.py` to capture per-layer attention outputs and transformer-block outputs in both the stock-repeat control and candidate trace, in addition to router inputs and expert outputs. Transfer this updated script and rerun the same adaptive-TC 512/8 command. Compare the first attention-output and block-output differences with the layer-15 router-input difference. This should distinguish an attention/cache-path drift from accumulated upstream block-state drift. Continue to withhold Triton timing claims until the candidate meets the agreed route/output validation criteria.

## 59. Adaptive-TC long-prompt generation validates routes but is slower (2026-12-05)

The user transferred and ran the expanded trace version of `mixtral_triton_generation_benchmark.py` on H200: batch 1, prompt 512, 8 generated tokens, adaptive-TC, FP32 combine, five timed repeats. Stock repeatability produced the same greedy IDs and expert IDs across runs, while small numeric trace differences appeared in layer 22, forward 6 (first attention/router/expert difference; gate relative L2 about `1.04e-04`). This shows bitwise gate equality is too strict for this cached decode path even within stock Transformers; expert-ID stability is the more meaningful discrete check.

The adaptive-TC candidate produced the same generated IDs and the same expert IDs for all 256 route records (0 changed token rows). Its first numeric difference from the captured stock trace was late, at layer 27, forward 6: gate relative L2 `3.05e-05`, router-input relative L2 `3.77e-04`, and expert-output relative L2 `1.81e-03`. These are on the scale of the observed stock repeat-to-repeat numeric differences, although further repeated candidate runs would be needed for a robust tolerance characterization. This is a positive route/output correctness result for this particular 512/8 workload.

Unlike preceding failed route-validation attempts, this run proceeded to timing. Stock median latency was `0.2324 s` (34.43 aggregate output tokens/s); adaptive-TC median was `0.3695 s` (21.65 tokens/s). The custom path was about `1.59x` as slow (roughly 59% higher latency, or 37% lower output throughput). The CSV is `/scratch/sa9876/moehotspot/mixtral_triton_generation_20261205_001043.csv`. Thus the long-prompt correctness milestone is positive, but there is no performance win at batch 1 for this workload.

Next separate prefill and decode timing and profile the costs of routing/packing, kernel launches, grouped prefill, and small-TC decode. Use the existing all-layer correctness configuration as the baseline for optimization. Keep the previously observed batch-3-and-up, 32-token-prompt adaptive-TC speedups as preliminary workload-specific evidence; do not generalize those gains to long-prompt batch-1 inference.

## 60. Batch-4 stock repeatability also changes expert IDs (2026-12-05)

The user tested adaptive-TC at batch 4, prompt length 512, and 8 generated tokens. The stock self-repeat control itself was not route-stable: generated IDs matched, but 15 token rows selected different experts between stock captures (first ID difference layer 22, forward 2). The first stock numeric difference occurred already at layer 15, forward 1, in attention output/router input (router-input relative L2 `1.72e-04`, attention-output relative L2 `2.73e-04`).

The Triton candidate also generated the same tokens as stock but differed from the first stock capture on 13 routed token rows, first reported at layer 25, forward 3. Its first attention-output/router-input difference was layer 15, forward 1, with exactly the same reported tensor error metrics as the stock-vs-stock comparison at that location (router-input relative L2 `1.72e-04`, attention-output relative L2 `2.73e-04`). The expert IDs in the stock repeat and candidate comparisons are therefore being affected by numerical route instability already present in the reference generation path. The isolated layer-15 replay still has exact grouped/small-TC model-boundary output for the captured stock input and routes. This run cannot be called an unambiguous route-parity failure attributable to Triton, but it also cannot be called a route-parity pass against a single stock capture.

The benchmark aborted before Triton timing because it compared candidate routes only with the first stock trace and required exact expert-ID equality. No speed result was produced for batch 4 at prompt 512. I added a local diagnostic to also compare the candidate trace directly against the second stock capture. Transfer the updated benchmark and rerun this same workload. Use the stock-vs-stock variability and candidate-vs-both-stock traces to assess parity; keep route correctness claims qualified until this comparison is understood. Then decide whether a robust stock reference is possible (for example, deterministic kernels or repeated-trace agreement) before revising the benchmark's stopping rule. Do not relax validation just to obtain a timing number.

## 61. Candidate route differences are comparable to stock repeat variation at batch 4 (2026-12-05)

The updated batch-4 comparison captured a second stock generation and compared Triton with both references. Both stock captures produced the same greedy tokens but differed in expert IDs for 7 token rows. The candidate produced the same greedy tokens and differed from the first stock trace on 4 rows and from the second on 5 rows. The candidate's first attention/router-input deviation from the second stock capture was layer 6, forward 3, with router-input relative L2 `5.1261e-05`, matching the stock-to-stock first difference's relative L2 (`5.1261e-05`) and attention-output relative L2 (`8.7154e-05`). Against the first stock capture, candidate's first attention difference was layer 10, forward 5, with attention relative L2 `2.5567e-05`. These trace comparisons place the candidate's numerical drift in the range of observed stock variation for this workload, but route IDs are not identical to either single stock trace.

The check again stopped before Triton timing because it enforced exact expert-ID agreement with the first stock capture. Therefore batch-4, 512-token latency remains unknown. Treat this as unresolved reference variability: it is not a strict route-parity pass, and the route differences cannot be uniquely attributed to Triton when stock-vs-stock already changes routes. The repeated stock timings were stable around `0.575 s`, but no custom timing was recorded.

Next establish a reliable decode correctness protocol before further interpreting exact route matches. Capture several stock greedy traces for the same prompt to quantify stock-to-stock token, expert-ID, gate, attention, and layer-output variation; compare the candidate to each trace and report nearest/max deviations. Also run route-locked expert replay for all layers/steps (not just layers 0 and 15) to verify each custom expert kernel against stock inputs/routes at the BF16 module boundary. Keep the current fail-closed behavior until an explicit tolerance/reference criterion is justified; do not claim batch-4 speedup from this attempt.

## 62. Second stock reference confirms route variation; no batch-4 Triton timing (2026-12-05)

The user reran the updated adaptive-TC batch-4, prompt-512, 8-token check, which now compares Triton against a second stock capture. The stock captures generated identical token sequences but differed in expert IDs on 7 rows. Triton generated the same tokens and differed from stock capture 1 on 4 rows and capture 2 on 5 rows. The candidate-vs-stock-2 first router-input, attention-output, and transformer-layer-output differences appeared at layer 6, forward 3, with the same reported error metrics/location as the stock-vs-stock first difference (router input rel-L2 `5.1261e-05`, attention output rel-L2 `8.7154e-05`, layer output rel-L2 `3.0484e-04`). Candidate-vs-stock-1 first attention difference was later at layer 10, forward 5, with rel-L2 `2.5567e-05`. This supports the interpretation that the candidate's observed numeric variation is within the reference path's run-to-run variability for this workload; it still does not show exact route matching to either stock capture.

The fail-closed validator stopped before Triton timing because it required exact expert-ID equality with stock capture 1. Therefore batch-4 long-prompt performance remains unmeasured. The SSH session dropped after the failed validation; the diagnostic output had already completed. Do not rerun the same command expecting a timing until the reference policy is addressed.

Next separate the questions: (1) characterize several stock traces and route-locked replay of every layer/forward to validate the kernels on identical inputs/routes; (2) independently measure performance with route drift reported, not silently treated as pass. Only after documenting a validation criterion should the timing gate be changed. Preserve generated-token comparisons and report stock route instability explicitly.

## 63. Next diagnostic prepared: route-locked replay of every captured expert call (2026-12-05)

To separate expert-kernel correctness from cached attention/state variability, I extended the local generation benchmark with `replay_all_stock_expert_calls`. After stock captures, it replays every recorded expert-module call (all layers and prefill/decode forwards) through the selected Triton policy using the exact captured stock hidden inputs, expert IDs, and gates, then compares outputs after casting to the model's BF16 boundary. For adaptive-TC, the replay uses grouped GEMM when the captured token-row count exceeds 12 and small-TC otherwise. It reports how many calls match bitwise, aggregate error, and the first differing layer/forward/path. This is diagnostic only; it does not change the benchmark's strict candidate route-validation gate or produce a speed claim. The local updated script has not yet been transferred or run on HPC. Next transfer it and rerun batch 4, prompt 512, 8 output tokens; interpret the route-locked result before considering benchmark policy changes.

## 64. All captured expert calls replay exactly at BF16 boundaries (2026-12-05)

The user ran the all-call route-locked replay on H200 for batch 4, prompt length 512, and 8 generated tokens. All `256/256` captured stock expert calls matched the adaptive-TC Triton result bit-for-bit after the BF16 model-boundary cast; aggregate relative L2 and maximum absolute error were zero. This covers 32 MoE layers across the prefill and seven cached decode forwards, with grouped GEMM used for the large prefill and small-TC for four-row decode calls. This is strong evidence that the expert kernels preserve stock expert outputs when given identical hidden inputs, routes, and gates.

End-to-end generation still had the same greedy token IDs, while route IDs varied versus individual stock captures. Stock-to-stock variation changed expert IDs on 8 token rows; candidate differed from the first capture on 8 and the second on 2. The first difference against stock capture 1 matched the stock-repeat difference at layer 6, forward 3. The checker stopped before Triton timing under its default exact-route gate. No batch-4 Triton latency was measured.

I added a local opt-in `--time-on-route-variation` flag to the generation benchmark. Strict token validation and exact route-locked replay remain required; the flag only permits timing after generated IDs match and routes differ from a stock capture. It prints a warning and records `timed_with_route_variation` in the CSV. Default behavior remains fail-closed. Transfer the updated script and rerun batch 4 with this flag to obtain a clearly labeled performance measurement while keeping the route-parity limitation visible. Do not describe that timing as an exact end-to-end route-parity pass.

## 65. Batch-4 opt-in timing completed three runs before Slurm killed the step (2026-12-05)

The user reran adaptive-TC at batch 4, prompt length 512, and 8 generated tokens with `--time-on-route-variation`. The route-locked replay again matched all `256/256` stock expert calls exactly at the BF16 boundary. Generated token IDs also matched stock. The full candidate still chose different experts: 17 changed token rows versus stock capture 1 and 15 versus stock capture 2. The two stock captures differed on only 2 rows in this run. Candidate's first router/attention difference was layer 15, forward 1; the stock repeat's first difference was later at layer 18, forward 4. Thus this run's candidate route drift is larger/earlier than this particular stock repeat pair, even though the locked-input expert kernels are exactly correct. End-to-end route parity is not established.

Stock median was `0.5806 s` over five runs (55.12 output tokens/s). Triton timings printed for three runs before Slurm killed the step: `0.695`, `0.695`, and `0.699 s`. Their provisional median is `0.695 s`, about `1.20x` stock latency (roughly 20% slower), with approximate output throughput `46.0 tokens/s` versus `55.1`. The final two Triton runs did not complete, and no CSV was saved, so report this as a provisional three-sample comparison, not a finished five-repeat benchmark. The saved output is in the HPC log directory under the `mixtral_adaptive_tc_p512_b4_timing_...log` name.

This result confirms that the long-prompt batch-4 custom path is not currently faster, despite exact route-locked expert outputs. Next profile prefill versus decode and Python dispatch/packing/kernel costs before attempting further kernel tuning. If a final performance claim is needed, repeat timing with a sufficiently long allocation; correctness and route variability must still be reported separately. The user also has an unpushed local Git commit `e839d3a` containing source and the progress log; no GitHub remote/auth is configured yet.

## 66. Optional prefill/decode and expert-call phase profiler prepared (2026-12-05)

I added an opt-in `--phase-profile` diagnostic to the local `mixtral_triton_generation_benchmark.py`. It runs one additional generation pass for stock and one for the Triton candidate, separately from timed repeats. Forward hooks classify model calls as prompt prefill or cached decode and measure CUDA-event time plus host-call elapsed time. Expert-module hooks separately measure the same quantities for expert calls, classifying prefill versus decode by the routed row count relative to batch size. The output includes forward/call counts and total generation wall time. Expert measurements are nested inside model-forward measurements, so those times must not be added together; this is profiling evidence, not a benchmark result.


The option is intended to answer whether long-prompt batch-4 latency is mainly in prefill or decode, and how much of the observed time is spent inside expert execution versus other model work. It does not isolate router sorting, token packing, or individual Triton kernel launch time; expert host-call time is an inclusive host-side interval, not pure dispatch time. The profiler was subsequently run on HPC; see the next entry for measurements and interpretation.

## 67. Phase profile identifies long-prefill and host-side expert overhead (2026-12-07)

The user ran the optional profiler on an H200 with Mixtral 8x7B, BF16, batch size 4, prompt length 512, 8 generated tokens, adaptive-TC execution, and FP32 route-combine accumulation. The same run completed five timed repeats after the diagnostic passes.

Correctness evidence: stock and Triton generated identical token IDs. The stock repeat generated identical tokens but changed expert IDs on 13 routed rows relative to the first stock capture. Triton changed expert IDs on 7 rows relative to the first stock trace and 6 rows relative to the second; exact end-to-end route equality was not achieved. Against the second stock capture, the candidate's first reported router-input difference was layer 6, forward 3 (relative L2 `5.1261e-05`); stock-to-stock's first reported router-input difference was layer 15, forward 1 (relative L2 `1.7186e-04`). This shows some route drift is present even between stock runs, but does not establish exact route parity.

The route-locked replay is an exact expert-kernel correctness result: all `256/256` recorded stock expert calls matched bit-for-bit after the BF16 model-boundary cast when replayed with the same inputs, expert IDs, and gates. This isolates the expert kernels from the separately observed full-generation route variation.

Timed end-to-end medians were `0.5783 s` for stock (55.33 output tokens/s) and `0.6888 s` for Triton (46.46 output tokens/s). Triton was about `1.19x` stock latency, approximately 19% slower (about 16% lower aggregate output throughput). Unlike earlier incomplete runs, all five repeats completed and the result CSV was saved as `/scratch/sa9876/moehotspot/mixtral_triton_generation_20261207_001313.csv`.

The separate phase-profile pass reported stock wall time `582.167 ms` and Triton wall time `713.075 ms`. Stock prefill (one model forward) used `118.978 ms` model CUDA-event time, including `92.861 ms` in expert modules; its summed expert host-call intervals were `13.536 ms`. Stock cached decode (seven forwards) used `457.921 ms` model CUDA time, including `411.543 ms` in expert modules; summed expert host-call intervals were `56.770 ms`. Triton prefill used `399.607 ms` model CUDA time, including `374.133 ms` in expert modules, with `365.518 ms` summed expert host-call time. Triton cached decode used `306.278 ms` model CUDA time, including `148.733 ms` in expert modules, with `154.399 ms` summed expert host-call time.

Interpretation: the current adaptive-TC path reduces measured expert CUDA time during cached decode but spends much more host time in expert calls there. The largest standout is prefill: Triton expert CUDA time is roughly four times stock, alongside a large host-call interval. This makes the grouped prefill execution and expert-side host overhead the leading profiling targets. These hook-based phase metrics are inclusive, nested diagnostics from one pass—not exclusive components to add together, and not the official latency numbers. They do not yet separate sorting/packing from kernel launch or kernel execution. A fixed-input prefill-stage diagnostic has been prepared as described below. Do not claim a speedup for this long-prompt batch-4 workload.

## 68. Fixed-input prefill profile isolates packing and grouped GEMM costs (2026-12-07)

I added `tools/diagnostics/mixtral_prefill_expert_profile.py` to capture one real prompt-prefill expert call from each Mixtral layer, then replay each call with the exact captured hidden state, expert IDs, and gate weights through both the original Transformers expert module and the grouped Triton path. The diagnostic reports exact output agreement, uninstrumented replay wall-time medians over a configurable number of repeats, per-layer host/CUDA-event measurements, and grouped Triton stage measurements for route sorting, expert packing, gate/up GEMM, SwiGLU, down GEMM, and route combine. It uses the same fixed inputs for both implementations, so it excludes attention and cached decoding and directly isolates the expert-prefill comparison.

On H200, batch 4, prompt length 512, the profiler captured one prefill expert call for each of 32 layers. Each call had 2,048 token rows and 4,096 routed rows. All 32 Triton expert outputs matched the captured stock outputs bit-for-bit. The fixed-input, uninstrumented replay medians were `98.999 ms` for stock and `390.537 ms` for grouped Triton, a `3.945x` latency ratio. This excludes attention, KV-cache decode, and model loading; it isolates the expert path.

The instrumented pass measured stock at `95.992 ms` summed CUDA-event intervals and `9.148 ms` host-call intervals. Triton grouped measured `377.129 ms` CUDA-event intervals and `366.153 ms` host-call intervals. Its stage intervals were: route sort `2.589 ms` CUDA / `5.172 ms` host; expert packing `21.863 ms` / `350.545 ms`; gate+up GEMM `220.960 ms` / `2.683 ms`; SwiGLU `4.669 ms` / `1.432 ms`; down GEMM `120.387 ms` / `1.647 ms`; combine `5.184 ms` / `2.640 ms`.

Interpretation: the old packer is a major host-side cost. `_pack_expert_tiles` transfers GPU counts to CPU with `.cpu().tolist()`, then uses Python loops and per-expert indexed copies. The gate/up and down grouped GEMMs also consume about `341 ms` combined in CUDA-event intervals, so packing is not the only performance problem. CUDA-event intervals can include stream gaps while host-side work or synchronization occurs; they are not active-GPU utilization measurements and should not be added to host-call intervals. The previous statement that the profiler was only prepared is superseded by these measurements.

## 69. First GPU-vectorized packing pass preserves output but does not remove host cost (2026-12-07)

I added an opt-in `padded-vectorized` packing mode. It keeps expert counts and padded offsets on the GPU, computes route positions with tensor operations, and replaces the CPU count transfer and per-expert Python copy loop. The existing `padded` path remains available as the baseline. I exposed the new mode in the fixed-input prefill profiler and the generation benchmark, including the route-locked replay checks, so the same prompts, routes, and gates can be compared.

The user ran the fixed-input profiler on H200 with batch 4 and prompt length 512 using `--packing padded-vectorized`. All `32/32` layer outputs remained bitwise identical to the captured stock outputs. The instrumented expert-pack host-call interval was still `347.362 ms` (versus `350.545 ms` for the old path); its CUDA-event interval decreased from `21.863 ms` to `12.002 ms`. Gate/up and down GEMM CUDA-event intervals were `225.209 ms` and `122.227 ms`. The uninstrumented fixed-input medians were `108.970 ms` for stock and `380.189 ms` for Triton, a `3.489x` ratio. The old-path run had medians `98.999 ms` stock and `390.537 ms` Triton, so these noisy measurements do not demonstrate a meaningful performance improvement; the custom path remains much slower.

The vectorized path removed the Python per-expert loop and variable-sized CPU copy of counts, but `expert_pack` host time remains almost unchanged. The helper still computes counts with `torch.bincount` before branching; that operation is now a likely synchronization candidate because the count-vector length is data-dependent. This is a hypothesis from code and timing, not yet confirmed. Next replace that count operation only in the vectorized path with a fixed-size GPU `scatter_add_`, then rerun the exact same fixed-input profile. Preserve the old padded path as the baseline and require `32/32` exact outputs. Only pursue a full-generation timing if the fixed-input measurements show a clear improvement.

## 70. Fixed-size GPU route counts reduce pack interval but grouped path remains slow (2026-12-07)

The user ran the fixed-input profiler again after I replaced vectorized-path `torch.bincount` with fixed-size GPU `scatter_add_`. All `32/32` prefill expert outputs remained bitwise identical to stock. The Triton expert-pack host-call interval fell from `347.362 ms` to `192.686 ms` across all layers (about a 45% decrease), and its CUDA-event interval fell from `12.002 ms` to `6.554 ms`. This supports the suspicion that the prior count construction caused substantial synchronization, though the remaining pack host interval is still large.

The gate/up and down GEMM CUDA-event intervals remained `224.539 ms` and `122.328 ms`, about `346.9 ms` combined. In the uninstrumented fixed-input replay, stock median was `105.954 ms` and Triton median was `384.872 ms`, or `3.632x` the stock latency. This does not establish an overall performance gain; run-to-run stock timing varied, and the Triton result remains substantially slower. The optional vectorized packing path is numerically correct but not yet a performance win.

Next tune grouped GEMM tile sizes against these same captured prefill inputs/routes/gates. Compare the current `(BLOCK_M=16, BLOCK_N=64, BLOCK_K=64)` setting with a small set of larger tile configurations, including correctness and uninstrumented fixed-input timings. Keep vectorized packing enabled to avoid returning to the known CPU count-copy/loop cost. Then validate the best configuration in the full generation benchmark and report its long-context latency separately from route parity.

## 71. Fixed-input grouped GEMM tile tuning prepared (2026-12-07)

I exposed `BLOCK_M`, `BLOCK_N`, `BLOCK_K`, and Triton `num_warps` parameters through `fixed_grouped_moe` and the fixed-input prefill profiler. The profiler keeps the same captured stock hidden states, routes, and gates for every tile configuration; it prints route-locked output parity, per-stage event/host diagnostics, and uninstrumented fixed-input medians. Default settings remain `(16,64,64)` with 4 warps. The profiler has not yet been run with alternate tiles, and the generation benchmark is not yet wired to select a non-default tile configuration.

Next transfer `moe_fixed_triton_baseline.py` and `tools/diagnostics/mixtral_prefill_expert_profile.py` to HPC. Compare the default to `(16,128,64,4)`, `(32,128,64,4)`, and `(32,128,128,4)` using `--packing padded-vectorized`, batch 4, prompt length 512, and five repeats. Keep only configurations that preserve exact `32/32` outputs; select by uninstrumented fixed-input median, not event intervals alone. If one improves materially, expose that tile choice through the full generation benchmark and validate full-generation latency and route behavior before claiming a speedup.

## 72. H200 grouped-GEMM tile sweep complete; best tile wired locally (2026-12-07)

The first SSH attempt timed out, but the retry succeeded after connecting through the NYU network/VPN and completing MFA. The user received a new H200 allocation on `gh109` and completed all four fixed-input profiler configurations. Each configuration used batch 4, prompt length 512, padded-vectorized packing, five uninstrumented repeats, and the same captured routes, gates, and hidden inputs. All four preserved exact BF16-boundary outputs for all 32 Mixtral layers (`exact=32/32`, max absolute error `0`, aggregate relative L2 `0`).

| GEMM tile (BM, BN, BK; warps=4) | Stock median | Triton median | Triton / stock |
| --- | ---: | ---: | ---: |
| (16, 64, 64) | 107.688 ms | 379.226 ms | 3.522x |
| (16, 128, 64) | 98.305 ms | 315.974 ms | 3.214x |
| (32, 128, 64) | 101.941 ms | 215.389 ms | 2.113x |
| (32, 128, 128) | 99.348 ms | 220.501 ms | 2.219x |

`(32,128,64,4)` is the best tested configuration. Its fixed-input Triton median is about 43% lower than the default tile's result, but it remains about 2.11x the stock expert-path median. The stock timings vary across repeated model reloads, so the table is preliminary; importantly, these are route-locked expert-prefill replay timings only, not end-to-end generation results or a claimed model speedup.

I added `--block-m`, `--block-n`, `--block-k`, and `--num-warps` to the local `mixtral_triton_generation_benchmark.py`. The selected tile values now flow through full-model expert patching and route-locked all-call replay, and the tile configuration is included in console output and CSV rows. This benchmark edit has not yet been executed or transferred to Torch.

Next: copy the updated generation benchmark and its current dependencies to Torch. First run a short, controlled full-generation comparison at batch 4, prompt length 512, and 8 new tokens with `--execution adaptive-tc --packing padded-vectorized --block-m 32 --block-n 128 --block-k 64 --num-warps 4 --time-on-route-variation`. Require the route-locked replay to remain exact and generated token IDs to match. Compare against the prior stock result, report route variation separately, then run repeated timings. If the run is slower or not repeatable, inspect decode and host-side packing overhead before making further kernel changes.

## 73. Tuned tile gives first full-generation win on batch-4 long prompt (2026-12-07)

The user transferred the tile-configurable `mixtral_triton_generation_benchmark.py` and ran it on one H200 for batch 4, 512 prompt tokens per request, 8 generated tokens, BF16, greedy decoding, `adaptive-tc`, FP32 route-combine, and `padded-vectorized` packing. The selected grouped GEMM tile was `(BLOCK_M=32, BLOCK_N=128, BLOCK_K=64)` with 4 warps. Three timed repeats completed after stock/candidate validation passes.

Correctness and routes: greedy output token IDs matched stock. The candidate's expert IDs matched the first stock capture on all 256 records (zero changed routed rows). Stock versus its own second capture differed on 12 routed token rows; candidate versus the second capture also differed on 12, showing stock route instability on this workload. Gate tensors were not bitwise equal to the first stock trace (relative L2 `7.044435e-05`, first difference layer 22, forward 6). All 256 captured expert calls replayed with the same stock input/routes/gates matched the candidate at the BF16 module boundary exactly (`256/256`, max abs `0`, aggregate relative L2 `0`). Thus expert-kernel correctness is exact for fixed inputs/routes; full-model gate/router internals have small numerical differences, while chosen experts and output tokens matched the primary stock capture.

| Implementation | Median batch latency | Aggregate output throughput | Peak PyTorch GPU allocation |
| --- | ---: | ---: | ---: |
| Stock Transformers | 0.5794 s | 55.23 tokens/s | 89.87 GiB |
| Adaptive-TC, tile `(32,128,64)`, padded-vectorized | 0.5243 s | 61.04 tokens/s | 87.91 GiB |

For this single workload, tuned adaptive-TC was about 9.5% lower in median batch latency and about 10.5% higher in aggregate output throughput than stock. Timed samples were stable across the three repeats: stock `0.579, 0.580, 0.579 s`; Triton `0.524, 0.524, 0.532 s`. The command used `--time-on-route-variation`, but the candidate matched the primary stock capture's expert IDs, so this timing does not depend on accepting candidate-vs-primary route variation. The second stock capture did exhibit route differences, which remains a reproducibility caveat.

This is the first end-to-end performance win in the log, but it is limited to batch 4, 512-token prompts, 8 generated tokens, one H200, and this exact configuration. It does not establish a general speedup. The earlier untuned batch-4/512/8 run was slower than stock; the tuned tile plus vectorized packing changed that result, but the comparison is across runs and should not be used to attribute all improvement to the tile alone.

Next: repeat this tuned full-generation workload in a fresh process/session, then test a small adjacent matrix (for example batch 1 and batch 8 at prompt length 512, and batch 4 at a shorter prompt) with identical stock/candidate validation and the same tile. Report median and dispersion, token IDs, route comparisons against repeated stock captures, exact route-locked replay, and peak memory. Retain the result as workload-specific unless the gains reproduce; keep the default kernel settings unchanged until the broader comparison supports a dispatch policy.

## 74. Tuned generation matrix shows workload-dependent results (2026-12-07)

The user ran the adjacent workload matrix on one H200 using Mixtral 8x7B Instruct in BF16, greedy decoding, adaptive-TC, FP32 route-combine, vectorized padded packing, and GEMM tile `(32,128,64)` with 4 warps. Each workload had five timed repeats. Across all four workloads, generated token IDs matched stock and the route-locked replay matched all `256/256` expert calls exactly at the BF16 boundary. Route parity varied by workload as detailed below.

| Batch | Prompt tokens/request | New tokens/request | Stock median | Triton median | Latency change vs stock | Stock throughput | Triton throughput | Route result |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 512 | 8 | 0.2326 s | 0.3187 s | 37.0% slower | 34.40 tok/s | 25.10 tok/s | Candidate changed expert IDs on 7 rows vs stock capture 1 and 5 vs capture 2; stock-to-stock changed 2 rows. Timed with route variation. |
| 4 | 512 | 8 | 0.5791 s | 0.5323 s | 8.1% faster | 55.26 tok/s | 60.12 tok/s | Candidate changed 9 rows vs each stock trace; stock captures matched routes exactly. Timed with route variation. |
| 8 | 512 | 8 | 1.0772 s | 0.8171 s | 24.1% faster | 59.41 tok/s | 78.32 tok/s | Candidate changed 31 rows vs stock capture 1 and 24 vs capture 2; stock-to-stock changed 13 rows. Timed with route variation. |
| 4 | 128 | 8 | 0.5142 s | 0.3644 s | 29.1% faster | 62.23 tok/s | 87.82 tok/s | Exact expert IDs, gates, and captured tensors matched both stock captures; no route variation. |

Peak PyTorch allocated GPU memory (stock/Triton) was `87.76/87.24 GiB` at batch 1, `89.87/87.91 GiB` at batch 4/prompt 512, `92.75/88.80 GiB` at batch 8, and `89.70/87.24 GiB` at batch 4/prompt 128. Timed samples were close within each case (stock/Triton: 0.232–0.233/0.318–0.319 s; 0.579–0.580/0.527–0.535 s; 1.074–1.078/0.813–0.822 s; 0.514–0.515/0.364–0.371 s, respectively).

Interpretation: the model-level gain is workload-dependent. Batch 4 at prompt 128 is the strongest result and also has exact route and tensor agreement. Batch 4 and batch 8 at prompt 512 have lower latency and higher throughput, but their candidate expert routes differ from both stock traces, so label those timings as route-variation measurements rather than strict end-to-end route-parity wins. Batch 1 at prompt 512 is clearly slower. In all cases the route-locked replay says the custom expert kernels reproduce stock expert outputs exactly when provided identical inputs, IDs, and gates; full-generation route drift is a separate numerical-stability issue.

The results support a promising, workload-specific optimization for the tested tile/packing/adaptive-TC setup, not a universal speedup. Next repeat the exact route-stable batch-4/prompt-128 case and at least one long-prompt batch-4 case in a fresh session. Keep route-variation cases separately labeled, and compare a stock repeatability control before making any broader claim. Preserve the selected tile only as an opt-in candidate until the broader evidence is stable.

## 75. Review of pasted tuned-generation repeat log (2026-12-07)

The user provided `mixtral_tuned_repeat_20261207_115719.log`, showing the H200 Mixtral 8x7B BF16 matrix at batch 1/4/8 with 512-token prompts and batch 4 with 128-token prompts, using adaptive-TC, padded-vectorized packing, and GEMM tile `(32,128,64)`. All workloads completed five stock and five Triton timed repeats. Generated token IDs matched stock in all four cases, and the route-locked replay matched all `256/256` calls exactly at the BF16 boundary.

The pasted medians and route diagnostics reproduce the values already recorded in Section 74 exactly: Triton was 37.0% slower at batch 1/prompt 512; 8.1% faster at batch 4/prompt 512; 24.1% faster at batch 8/prompt 512; and 29.1% faster at batch 4/prompt 128. Route IDs were exact only for batch 4/prompt 128; the longer-prompt batch 4 and batch 8 cases had candidate-vs-stock route differences, while batch 1 also had stock-to-stock variation. Since the pasted output is numerically identical to the Section 74 record, treat it as the same recorded evidence unless a separate run with distinct timing samples/log is confirmed; do not count it as an independent replication based on the filename alone.

Next: obtain a separately distinguishable fresh-process repeat of batch 4/prompt 128 (route-stable operating point) and batch 4/prompt 512 (long-context point), preserving stock repeatability captures, token-ID checks, route-locked replay, five timed repeats, and peak memory. If batch 4/prompt 128 reproduces exact routes and a similar gain, use it as the primary model-level result. Keep the long-prompt case explicitly route-variable until route parity and repeatability are stronger.

## 76. Fresh-process repeat confirms batch-4, prompt-128 model-level gain (2026-12-07)

The user completed a separately distinguishable fresh-process repeat on one H200 using Mixtral 8x7B Instruct, BF16 greedy decoding, batch 4, 128 prompt tokens, and 8 generated tokens. The candidate used adaptive-TC, FP32 combine, padded-vectorized packing, tile `(32,128,64)`, and 4 warps, with five timed repeats.

Correctness and route results were exact in this run: greedy generated token IDs matched stock; candidate routes, gates, router inputs, expert outputs, attention outputs, and transformer-layer outputs matched both stock captures across all 256 records; and route-locked expert replay matched `256/256` calls exactly at the BF16 boundary.

| Implementation | Median batch latency | Aggregate output throughput | Peak PyTorch allocated GPU memory |
| --- | ---: | ---: | ---: |
| Stock Transformers | 0.5162 s | 61.99 tokens/s | 89.72 GiB |
| Adaptive-TC Triton | 0.3726 s | 85.88 tokens/s | 87.24 GiB |

The Triton median is `27.8%` lower in latency than stock (about `1.39x` throughput). Its five samples were `0.372–0.376 s`, versus stock `0.516–0.517 s`. This independently reproduces the earlier batch-4/prompt-128 improvement (Section 74: 0.5142 s stock, 0.3644 s Triton, exact route/tensor match), strengthening the project's main end-to-end result for this operating point. This remains a workload-specific result; it does not establish a universal speedup or a dispatch threshold.

The first pasted output ended after saving the prompt-128 CSV. The user subsequently provided the prompt-512 half of the same fresh-process comparison; see Section 77. The paired prompt-length comparison is now complete. Next, use these matched short/long prompt results and decode/prefill overhead measurements to design and measure the project's dispatch criterion.

## 77. Fresh-process batch-4 prompt-512 repeat completes the paired comparison (2026-12-07)

The user provided the second half of the fresh-process batch-4 repeat, for Mixtral 8x7B Instruct on one H200, BF16 greedy decoding, 512 prompt tokens, and 8 generated tokens. It used adaptive-TC, FP32 combine, padded-vectorized packing, tile `(32,128,64)`, and 4 warps, with five timed repeats.

| Implementation | Median batch latency | Aggregate output throughput | Peak PyTorch allocated GPU memory |
| --- | ---: | ---: | ---: |
| Stock Transformers | 0.5787 s | 55.30 tokens/s | 89.87 GiB |
| Adaptive-TC Triton | 0.5268 s | 60.75 tokens/s | 87.91 GiB |

Triton was `9.0%` lower in median latency (about `1.10x` aggregate throughput). The five stock samples were `0.578–0.581 s`, and Triton samples were `0.526–0.532 s`. This independently reproduces the direction and approximate magnitude of the earlier batch-4/prompt-512 result (Section 74: 8.1% lower latency), though it remains a route-variation timing.

Correctness: generated token IDs matched stock, and all `256/256` route-locked expert calls matched exactly at the BF16 boundary. However, the two stock captures themselves changed expert IDs on 4 token rows; candidate routes differed on 10 rows versus stock capture 1 and 12 rows versus capture 2. Gate tensors also differed slightly. Therefore report this as a model-level timing with route variation, not a strict expert-route-parity speedup. The stock capture's own route changes reinforce the need to present route stability separately from fixed-route kernel correctness.

Together with Section 76, the fresh-process batch-4 comparison now has both prompt lengths: at 128 tokens, Triton was 27.8% faster with exact route/tensor agreement; at 512 tokens, it was 9.0% faster with route variation. Both runs matched generated token IDs and exact route-locked expert outputs. This is solid evidence for a workload-specific end-to-end gain, but still not enough to finalize a dispatch rule: measure the policy and its packing/dispatch overhead against stock across these prompt sizes and additional batch sizes, and continue labeling route-variable results explicitly.

## 78. Adaptive threshold is now configurable for workload-specific measurement (2026-12-07)

The local `moe_fixed_triton_baseline.py` and `mixtral_triton_generation_benchmark.py` now accept `--adaptive-threshold` (default `12`). For `adaptive`/`adaptive-tc`, the selected small-GEMV/small-TC path is used when the expert input has at most that many token rows; larger calls use grouped GEMM. The threshold flows through full-model expert patching and stock-route replay, and is recorded in console output and CSV metadata. The default remains 12 until H200 workload measurements justify a change.

The H200 prompt-32/output-32 sweep already suggests a decode crossover near batches 7–8: small-TC is consistently better at batch 6, results at 7 are near/noisy, and grouped is slightly better at 8. The latest Mixtral model-level results show adaptive-TC works at batch 4 with prompts 128 and 512, but do not compare it against a different decode threshold. The grouped prefill profiler already reports separate route-sort, expert-pack, GEMM, activation, and combine host/CUDA timings; use it to quantify the packing and dispatch costs at representative prompt lengths.

Next experiment: transfer the two updated Python files to Torch. First run the existing grouped prefill profiler at batch 4, prompt lengths 128 and 512, with `padded-vectorized` and tile `(32,128,64)`. Then compare adaptive-TC thresholds 7 and 12 at batches 4, 7, and 8, using prompt length 128 and 32 generated tokens to expose decode differences; follow with batch 4 and 8 at prompt length 512 and 8 generated tokens to check whether the long-prefill case changes the crossover. Preserve stock/token/route-locked checks and report route variation separately. Keep threshold 12 as the default until measurements support a replacement.

## 79. H200 prefill profiler quantifies grouped packing overhead (2026-12-07)

The user ran `tools/diagnostics/mixtral_prefill_expert_profile.py` on an H200 with Mixtral 8x7B, batch 4, `padded-vectorized` packing, GEMM tile `(32,128,64)`, four warps, and five uninstrumented fixed-input replay repeats. The stock and grouped Triton paths received identical real-model prefill inputs, routes, and gates. Both prompt lengths preserved exact output parity for all 32 layers (`32/32`, zero max absolute error).

| Prompt tokens | Stock expert replay median | Grouped Triton median | Triton / stock | Triton route-sort host time | Triton expert-pack host time | Expert-pack CUDA-event time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 47.809 ms | 63.340 ms | 1.325x | 4.876 ms | 21.920 ms | 3.890 ms |
| 512 | 101.420 ms | 212.453 ms | 2.095x | 4.907 ms | 103.665 ms | 6.751 ms |

For prompt 128, grouped Triton prefill expert replay is about 32.5% slower than stock. For prompt 512, it is about 109.5% slower. In the instrumented stage pass, expert packing accounts for most of the Triton expert-call host interval: `21.920/36.171 ms` at prompt 128 and `103.665/118.650 ms` at prompt 512. The corresponding CUDA-event intervals are much smaller (`3.890` and `6.751 ms`), indicating substantial CPU/API-side work or launch overhead around the vectorized packing operations. Treat host timings as inclusive stage intervals from the diagnostic pass, not pure CPU compute time; the uninstrumented replay medians are the performance comparison.

This explains why end-to-end generation results need phase-aware interpretation: the current threshold sends long prefill calls to grouped GEMM, which is slower on fixed-input prefill, while small-TC is used for low-row-count decode calls. The measured end-to-end gains at batch 4 may come from decode savings outweighing prefill/packing cost, but the profiler does not itself attribute full-generation speedup. Packing overhead is now a primary optimization target alongside selecting the decode crossover.

Next: transfer the local threshold-configurable benchmark and MoE source to Torch, then run the threshold-7 versus threshold-12 model-level comparison previously outlined. Compare batches 4, 7, and 8 at prompt 128 with 32 generated tokens, followed by batches 4 and 8 at prompt 512 with 8 generated tokens. Preserve route/token checks and collect route-variation status, latency samples, and memory. Use these results together with this fixed-input prefill profile; keep the default threshold unchanged until the comparison supports a change. After establishing the dispatch result, reduce expert-pack host time and remeasure the same fixed prefill cases before claiming improvement.

## 80. Follow-up transcript confirms allocation, but adds no new profile sample (2026-12-07)

The user first invoked the GPU-only profiler on `torch-login-b-6`, where both prompt cases stopped with `This diagnostic requires an allocated CUDA GPU.` They then requested H200 job `25918834`; the same p128 and p512 profiling commands completed on `gh109` and preserved exact `32/32` route-locked outputs. The displayed stage values, five-repeat samples, and medians are identical to Section 79, so this transcript confirms the successful allocated-node workflow but is not counted as an independent timing repeat. The connection closed after the profiler finished. No adaptive-threshold comparison appears in this transcript.

Next: reconnect, request a fresh H200 allocation, ensure the threshold-configurable `mixtral_triton_generation_benchmark.py` and `moe_fixed_triton_baseline.py` are present in `/scratch/$USER/moehotspot`, then run the threshold-7 versus threshold-12 comparisons from Section 78. The profiler need not be repeated unless collecting a genuinely new profile sample.

## 81. H200 threshold sweep: threshold 7 is incomplete at batch 7 (2026-12-07)

The updated benchmark and dependency were present on Torch (`--adaptive-threshold` and `adaptive_threshold=12` confirmed). The user received H200 job `25922167` on `gh111` and ran the requested sweep with adaptive-TC, BF16 greedy Mixtral 8x7B, FP32 combine, `padded-vectorized`, tile `(32,128,64)`, and five timed repeats.

### Prompt 128, 32 generated tokens

| Threshold | Batch | Stock median | Triton median | Correctness / route note |
| ---: | ---: | ---: | ---: | --- |
| 7 | 4 | 2.1094 s | 1.4062 s | Generated tokens and all 1,024 route/tensor records matched stock exactly; route-locked replay exact. |
| 7 | 7 | 3.4936 s | Not timed | Generated token IDs differed from stock, so benchmark correctly aborted before timing. Route-locked replay was exact, but candidate expert routes differed (57 rows vs first stock capture; 60 vs second). |
| 7 | 8 | — | Not run | The threshold-7 Python invocation stopped at batch 7, so it never reached batch 8. |
| 12 | 4 | 2.1023 s | 1.3985 s | Generated tokens and all 1,024 route/tensor records matched both stock captures exactly; route-locked replay exact. |
| 12 | 7 | 3.4893 s | 1.6464 s | Generated tokens matched; route variation observed (38 rows vs first stock capture, 20 vs second; stock captures differed on 32 rows). Route-locked replay exact. |
| 12 | 8 | 3.9005 s | 1.7080 s | Generated tokens matched; route variation observed (28 rows vs first stock capture, 21 vs second; stock captures differed on 25 rows). Route-locked replay exact. |

At batch 4, threshold 7 and threshold 12 select the same small-TC path and yielded nearly identical timings. At batch 7, both thresholds should also select small-TC (`7 <= threshold`), so the one threshold-7 token mismatch is not evidence that the threshold itself changed the selected kernel; it is a route/numerical stability failure in that run. Since it aborted before timing, threshold 7 has no valid batch-7 timing. Threshold 12 completed all three batches.

### Prompt 512, 8 generated tokens

| Threshold | Batch | Stock median | Triton median | Correctness / route note |
| ---: | ---: | ---: | ---: | --- |
| 7 | 4 | 0.5767 s | 0.5263 s | Generated tokens matched; route variation (13 rows vs first stock capture, 8 vs second; stock captures differed on 5 rows). Route-locked replay exact. |
| 7 | 8 | 1.0729 s | 0.7829 s | Generated tokens matched; route variation (25 rows vs first stock capture, 36 vs second; stock captures differed on 22 rows). Route-locked replay exact. |
| 12 | 4 | 0.5768 s | 0.5252 s | Generated tokens matched; route variation (14 rows vs first stock capture, 9 vs second; stock captures differed on 7 rows). Route-locked replay exact. |
| 12 | 8 | 1.0721 s | 0.8034 s | Generated tokens matched; route variation (9 rows vs first stock capture, 23 vs second; stock captures differed on 24 rows). Route-locked replay exact. |

At prompt 512/batch 8, threshold 7 chooses grouped decode while threshold 12 chooses small-TC; threshold 7 was about `2.6%` lower latency (`0.7829` vs `0.8034 s`) in this one paired-by-workload but separate-process comparison. Both had route variation, and the gain is modest, so repeat before choosing a threshold. At batch 4 both choose small-TC and are essentially tied.

Interpretation: threshold 7 is not validated across the planned matrix: prompt-128/batch-7 aborted without a timing, and prompt-128/batch-8 was skipped. Threshold 12 completed and matched generated tokens in the prompt-128 run, though routes varied at batches 7 and 8. Do not change the default yet. The prompt-512 results suggest grouped decode at batch 8 may be slightly faster, while the prompt-128 batch-8 direct comparison is still missing.

Next: while on an allocated node, run prompt-128/batch-8 with thresholds 7 and 12 as separate benchmark invocations and retain strict token checks; then repeat prompt-128/batch-7 under threshold 7 to establish whether the token mismatch recurs. If batch 7 again changes generated tokens, exclude that operating point from a performance claim and diagnose accumulated route/numerical drift. Repeat prompt-512/batch-8 threshold 7 vs 12 before using its 2.6% difference to set policy. Keep threshold 12 as default until exactness and timing support a change.

## 82. Repeated batch-8 threshold comparison: long-prompt grouped path modestly faster (2026-12-07)

The user ran the targeted batch-8 repeat on H200 with Mixtral 8x7B, BF16 greedy decoding, FP32 combine, padded-vectorized packing, tile `(32,128,64)`, and five timed repeats at each threshold. Route-locked replay was exact in every workload that reached it.

| Prompt / output | Threshold 7: stock / Triton median | Threshold 12: stock / Triton median | Finding |
| --- | ---: | ---: | --- |
| 128 / 32 tokens | 3.8994 s / not timed | 3.8965 s / 1.7087 s | Threshold-7 candidate did not match the first stock output; stock's two captures themselves generated different token IDs. Candidate matched the second stock capture. Strict benchmark correctly stopped timing. Threshold-12 candidate matched both stock outputs and was timed. |
| 512 / 8 tokens | 1.0725 s / 0.7811 s | 1.0757 s / 0.8095 s | Both thresholds matched generated token IDs, but both showed route variation. Threshold 7 was `3.5%` lower latency than threshold 12 in this repeat. |

The prompt-512 result reproduces the previous direction: threshold 7 was `0.7829 s` versus `0.8034 s` for threshold 12 in the first batch-8 run (Section 81), and `0.7811 s` versus `0.8095 s` in this repeat. That is a consistent, modest `2.6–3.5%` timing advantage for the grouped decode selected by threshold 7 at batch 8, but both runs had route variation; treat it as a candidate operating-point improvement, not strict route-parity evidence or a general policy.

At prompt 128/batch 8, the threshold-7 run cannot be compared on latency: stock's two generated outputs disagreed, candidate matched only the second, and the benchmark stopped before timing against the first. This exposes full-generation output instability at this workload. Threshold 12 did match both stock token outputs and reproduced its prior latency (`1.7087 s` vs `1.7080 s` in Section 81), with route variation relative to stock traces.

Next: keep default threshold 12. If time remains, repeat prompt-128/batch-7 under thresholds 7 and 12 separately to understand whether the earlier token mismatch recurs; both should select small-TC at M=7. For any threshold decision, prefer the prompt-512/batch-8 result only as a candidate gain under route variation, and gather another repetition or another workload with stable stock/candidate token outputs before changing the default.

## 83. Experimental two-launch Triton expert packer added locally (2026-12-07)

I added an opt-in `padded-fused` packing mode to `moe_fixed_triton_baseline.py` and exposed it in the fixed-input prefill profiler and full-generation benchmark. The packer assumes the route expert IDs are already sorted (as they are in `fixed_grouped_moe`), then uses one Triton kernel to find expert segment boundaries and create padded offsets/tile metadata, followed by one Triton kernel to gather routed hidden rows into their padded segments. The latter handles four routes by 256 hidden features per program tile and writes the valid output positions used by the existing combine path.

This is intended to replace the many PyTorch GPU tensor operations in `padded-vectorized` packing with two launches. Existing `padded`, `padded-vectorized`, and `compact` modes remain available; no default was changed. The new kernels have not been executed or correctness-checked on GPU yet, so no speed or exactness claim is established.

Next: transfer `moe_fixed_triton_baseline.py`, `tools/diagnostics/mixtral_prefill_expert_profile.py`, and `mixtral_triton_generation_benchmark.py` to Torch. On an allocated H200, compare `padded-vectorized` and `padded-fused` using the fixed-input prefill profiler at batch 4, prompt lengths 128 and 512, tile `(32,128,64)`, and five repeats. Require exact `32/32` BF16-boundary outputs for both modes. Compare the `expert_pack` host/CUDA intervals and uninstrumented medians; if the fused mode fails parity, stop and send the first error/log before end-to-end testing. If it passes and shows a useful improvement, then run the same two modes in the full-generation benchmark on the route-stable batch-4/prompt-128 workload before testing prompt 512.

## 84. Sync-free MoE decode path and CUDA-graph decode benchmark prepared (2026-12-11)

Goal: remove the host overhead that makes the Triton path lose at batches 1–2 (Sections 35, 37, 74), and measure TTFT and per-token decode time (TPOT) separately against both the earlier stock baseline and a stronger, graph-safe stock baseline.

Host synchronizations found in the Triton decode path and what was changed:

- `make_triton_forward` ran two `torch.equal` route checks per layer per forward (64 host syncs per generated token). They now run only when `validate_routes=True` (still the default for the existing benchmark); the new benchmark turns them off. Expert IDs and gates are passed through unchanged either way, and route-locked replay in the existing benchmark remains the exactness check.
- The small-GEMV/small-TC path returned counts from `torch.bincount`, which sizes its output from the data and synchronizes. It now uses a fixed-size `scatter_add_`, as the vectorized grouped packer already does (Section 70). Outputs are unchanged.
- Still not graph-safe, and rejected by the new benchmark when graphs are requested: `padded`/`compact` packing (CPU count copy) and `bf16-ordered` combine (masked indexing). Use `padded-vectorized` or `padded-fused` with FP32 combine.

New script `mixtral_cuda_graph_decode_benchmark.py` runs every implementation through the same greedy loop over a Transformers `StaticCache`: prefill runs eagerly (TTFT), then each decode step is either run eagerly or captured once into a CUDA graph and replayed. Implementations: `stock-default` (whatever the checkpoint loads with, matching the earlier "stock"), `stock-eager`, `stock-grouped_mm`, `stock-batched_mm` (Transformers experts implementations), and `triton`; append `+graph` to capture decode. The first one listed is the token reference, and every other implementation's greedy tokens are compared position by position. `--check-generate` also checks that the static-cache reference matches `model.generate()`. Capture time, model loading, and Triton compilation are excluded from timings and reported separately. The CSV records versions, experts implementation, tile, packing, threshold, and all samples.

Local CPU check (tiny random Mixtral, Transformers 5.27.1): the static-cache loop matched `model.generate()` token for token for eager, grouped_mm, and batched_mm experts, and repeated runs after cache reset were identical. Graph capture and the Triton kernels need the H200 and have not run yet.

Commands. From the Mac, copy the updated files:

```bash
cd "<repo>"
scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  mixtral_cuda_graph_decode_benchmark.py mixtral_triton_generation_benchmark.py \
  moe_fixed_triton_baseline.py mixtral_batch_baseline.py \
  sa9876@dtn.torch.hpc.nyu.edu:/scratch/sa9876/moehotspot/
```

On an allocated H200:

```bash
cd /scratch/$USER/moehotspot
source /scratch/$USER/moehotspot/venv/bin/activate
export TRITON_CACHE_DIR=/scratch/$USER/moehotspot/triton_cache
export TRITON_DEFAULT_FP_FUSION=1
mkdir -p logs

python mixtral_cuda_graph_decode_benchmark.py \
  --batch-sizes 1,2,4,8,16 --prompt-length 128 --new-tokens 64 --repeats 5 \
  --check-generate 2>&1 | tee logs/cuda_graph_p128_$(date +%Y%m%d_%H%M%S).log

python mixtral_cuda_graph_decode_benchmark.py \
  --batch-sizes 1,4,8 --prompt-length 512 --new-tokens 32 --repeats 5 \
  2>&1 | tee logs/cuda_graph_p512_$(date +%Y%m%d_%H%M%S).log
```

Defaults: implementations `stock-default,stock-grouped_mm+graph,triton,triton+graph`; Triton `adaptive-tc`, `padded-vectorized`, FP32 combine, tile `(32,128,64)`, 4 warps, threshold 12.

How to read it: `triton` versus `triton+graph` isolates the host-overhead saving; `triton+graph` versus `stock-default` continues the earlier comparison; `triton+graph` versus `stock-grouped_mm+graph` is the stronger baseline a reviewer will ask for. If capture fails, the line prints `FAILED:` with the reason and the run continues with the next implementation; send that line. Expect `triton+graph` to lose to `stock-grouped_mm+graph` at the larger decode batches until the expert-grouped small-M kernel (plan step P1) replaces the per-row small-TC kernel.

## 85. CUDA-graph decode: Triton beats graph-captured stock at every tested decode point (2026-12-11)

Job `26337754` (account `torch_pr_1048_tandon_advanced`, node `gh117`, H200 143771 MiB; torch 2.15.0+cu134, transformers 5.22.2, triton 3.9.0) ran Section 84 in 22m48s with no failures. Job `26329390` on `tandon_priority` sat pending for 2 hours with `QOSMaxGRESPerUser` and was cancelled. The cluster's Transformers loads Mixtral with the `grouped_mm` experts implementation by default, so earlier "stock" results used grouped_mm (without CUDA graphs), not the eager per-expert loop. Triton settings: adaptive-tc, padded-vectorized, FP32 combine, tile (32,128,64), 4 warps, threshold 12. Files: `results/archive/cuda_graph_26337754/`.

Prompt 128, 64 output tokens, five repeats (TPOT = median decode time per output token):

| Batch | stock (no graph) TPOT / total | stock grouped_mm + graph TPOT / total | Triton + graph TPOT / total | Triton+graph vs stock+graph (TPOT, total) | Tokens vs stock |
| ---: | --- | --- | --- | --- | --- |
| 1 | 31.50 ms / 2.028 s | 14.62 ms / 0.965 s | 11.40 ms / 0.766 s | 1.28x, 1.26x | exact |
| 2 | 32.68 ms / 2.103 s | 21.13 ms / 1.376 s | 15.62 ms / 1.034 s | 1.35x, 1.33x | exact |
| 4 | 32.82 ms / 2.126 s | 28.44 ms / 1.850 s | 20.42 ms / 1.361 s | 1.39x, 1.36x | exact |
| 8 | 38.93 ms / 2.523 s | 35.37 ms / 2.300 s | 29.35 ms / 1.972 s | 1.20x, 1.17x | differ (stock itself varied) |
| 16 | 42.72 ms / 2.808 s | 39.83 ms / 2.627 s | 29.97 ms / 2.114 s | 1.33x, 1.24x | differ (stock itself varied) |

Prompt 512, 32 output tokens: Triton+graph TPOT beat stock+graph by 1.20x (batch 1), 1.31x (batch 4), and 1.11x (batch 8), with exact tokens. End to end it won at batches 1 and 4 (1.13x, 1.10x) but lost at batch 8 (0.90x) because Triton prefill TTFT was 447 ms versus 214 ms.

Without graphs, Triton was within a few percent of stock at batches 1–4, so the batch-1/2 losses in earlier sections were host launch overhead, now removed. At batches 8 and 16, prompt 128, stock's own repeated runs printed token differences and the static-cache reference differed from `model.generate()`, so those token differences are BF16 nondeterminism in the reference rather than evidence against the Triton kernels; earlier route-locked replay remains the kernel exactness check. Remaining weakness: grouped Triton prefill is about 2x stock from batch 4 upward.

## 86. Hybrid dispatch (stock prefill, Triton + CUDA-graph decode) wins end to end at every tested point (2026-12-11)

`mixtral_cuda_graph_decode_benchmark.py` gained a `hybrid` implementation (`--hybrid-max-rows`, default 64). Each layer's experts forward dispatches on the static token-row count: calls with more rows (prompt prefill) run the original Transformers experts forward (grouped_mm here); calls with at most 64 rows (decode, up to batch 16) run the Triton adaptive-tc path. Because the choice depends only on shape, the decode CUDA graph captures the Triton path alone. Batch script: `run_hybrid_decode.sbatch`.

Job `26339474` (`tandon_advanced`, node `gh127`, H200; same versions and Triton settings as Section 85) ran with no failures. Files: `results/archive/hybrid_26339474/`. Speedups are end-to-end total time versus stock (no graph) and, in brackets, versus stock grouped_mm + graph.

| Prompt / new tokens | Batch | stock total | stock+graph total | Triton+graph total | hybrid+graph total (TTFT) | hybrid vs stock [vs stock+graph] | Tokens |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| 128 / 64 | 1 | 2.110 s | 0.964 s | 0.773 s | 0.768 s (43.5 ms) | 2.75x [1.26x] | exact |
| 128 / 64 | 2 | 2.106 s | 1.419 s | 1.051 s | 1.044 s (44.3 ms) | 2.02x [1.36x] | exact |
| 128 / 64 | 4 | 2.093 s | 1.826 s | 1.372 s | 1.355 s (58.3 ms) | 1.54x [1.35x] | exact |
| 128 / 64 | 8 | 2.481 s | 2.335 s | 2.010 s | 1.955 s (74.8 ms) | 1.27x [1.19x] | differ (stock+graph differs too) |
| 128 / 64 | 16 | 2.785 s | 2.637 s | 2.163 s | 2.049 s (121.2 ms) | 1.36x [1.29x] | differ (stock+graph differs too) |
| 512 / 32 | 1 | 1.080 s | 0.498 s | 0.442 s | 0.426 s (58.3 ms) | 2.53x [1.17x] | exact |
| 512 / 32 | 4 | 1.147 s | 0.941 s | 0.868 s | 0.754 s (120.6 ms) | 1.52x [1.25x] | exact |
| 512 / 32 | 8 | 1.347 s | 1.255 s | 1.430 s | 1.173 s (232.1 ms) | 1.15x [1.07x] | exact |
| 512 / 32 | 16 | 1.713 s | 1.652 s | 1.943 s | 1.418 s (421.9 ms) | 1.21x [1.17x] | exact |

The hybrid keeps stock TTFT (within 1–6%) and Triton decode TPOT, fixing the batch-8/16 long-prompt losses of Triton+graph (0.94x and 0.88x versus stock) and making it the fastest configuration in every row. Next: a longer sweep (prompt 512 with 64 new tokens; prompt 2048 at batches 1 and 4) via `run_hybrid_long_prompt.sbatch`.

## 87. Hybrid holds at longer outputs and 2048-token prompts (2026-12-11)

Job `26340300` (`tandon_advanced`, `gh117`, H200; `run_hybrid_long_prompt.sbatch`; 8m17s, no failures; files `results/archive/hybrid_long_26340300/`). All rows have 64 output tokens and exact greedy tokens versus stock in every implementation. Speedups are end-to-end total time.

| Prompt | Batch | stock total (TTFT) | stock+graph total | Triton+graph total (TTFT) | hybrid+graph total (TTFT) | hybrid vs stock [vs stock+graph] | hybrid TPOT vs stock TPOT |
| ---: | ---: | --- | --- | --- | --- | --- | --- |
| 512 | 1 | 2.160 s (58 ms) | 0.954 s | 0.818 s (74 ms) | 0.802 s (59 ms) | 2.69x [1.19x] | 11.78 vs 33.36 ms |
| 512 | 4 | 2.174 s (118 ms) | 1.790 s | 1.507 s (230 ms) | 1.395 s (119 ms) | 1.56x [1.28x] | 20.26 vs 32.64 ms |
| 512 | 8 | 2.519 s (215 ms) | 2.334 s | 2.375 s (469 ms) | 2.122 s (219 ms) | 1.19x [1.10x] | 30.20 vs 36.57 ms |
| 512 | 16 | 3.077 s (415 ms) | 2.945 s | 2.928 s (912 ms) | 2.429 s (415 ms) | 1.27x [1.21x] | 31.96 vs 42.25 ms |
| 2048 | 1 | 2.184 s (119 ms) | 1.126 s | 1.045 s (229 ms) | 0.936 s (121 ms) | 2.33x [1.20x] | 12.94 vs 32.56 ms |
| 2048 | 4 | 2.489 s (420 ms) | 2.377 s | 2.461 s (919 ms) | 1.960 s (420 ms) | 1.27x [1.21x] | 24.38 vs 32.86 ms |

Prompt 2048 used three repeats. The pattern from Section 86 holds: hybrid TTFT equals stock TTFT, decode TPOT equals Triton's, and the gap to plain Triton+graph widens with prompt length because grouped Triton prefill costs about 2.2x stock.

## 88. Expert-grouped small-M decode kernel (`grouped-small`, `adaptive-gs`) is exact and wins from batch 4 up (2026-12-11)

New kernel `grouped_small_kernel` in `moe_fixed_triton_baseline.py`: routes are sorted by expert on the GPU without host syncs (`argsort` + fixed-size `scatter_add_` counts + `cumsum` offsets, `expert_route_order`), and a grid of (8 experts, N tiles) lets each program gather up to 16 of its expert's routed rows and run the same 16x64x64 `tl.dot` tile and K order as `small_m_tc_kernel`. Each expert weight tile is therefore read once per call instead of once per routed row; experts with no routes exit immediately. Execution modes: `grouped-small`, and `adaptive-gs` (grouped-small up to `--adaptive-threshold` token rows, grouped above). Wired into `fixed_grouped_moe`, the generation benchmark (including route-locked replay and the first-decode diagnostic), and the CUDA-graph benchmark, which now also accepts per-entry overrides such as `hybrid@adaptive-gs/16+graph`. Check script: `moe_grouped_small_check.py`; batch script: `run_grouped_small.sbatch`.

Job `26340527` (`tandon_advanced`, `gh133`, H200; 23m54s, no failures; files `results/archive/gsmall_26340527/`):

1. Synthetic Mixtral shapes, CUDA-graph-timed gate+up plus down projections: outputs bitwise equal to `small-tc` for 1, 2, 4, 8, 12, 16 tokens. Time small-tc → grouped-small: 1 token 215 → 264 us (0.81x), 2: 361 → 392 (0.92x), 4: 467 → 466 (1.00x), 8: 745 → 620 (1.20x), 12: 1023 → 691 (1.48x), 16: 1431 → 692 us (2.07x).
2. Full generation, `--execution adaptive-gs --adaptive-threshold 16`, prompt 128, 8 tokens: route-locked all-layer replay exact `256/256` (max abs 0) at batch 4 and at batch 16. Batch 4: greedy IDs, expert IDs, gates, and every router/attention/expert/layer output matched stock exactly. Batch 16: greedy IDs matched stock; 8 routed rows differed from stock, while stock differed from its own second capture on 15 rows.
3. CUDA-graph timing, 64 output tokens, five repeats, hybrid prefill in both Triton rows (TPOT ms / end-to-end speedup vs stock):

| Prompt | Batch | stock TPOT | stock+graph | hybrid adaptive-tc/12 | hybrid adaptive-gs/16 |
| ---: | ---: | --- | --- | --- | --- |
| 128 | 1 | 33.96 | 14.60 / 2.26x | **11.52 / 2.84x** | 12.75 / 2.58x |
| 128 | 2 | 34.09 | 21.81 / 1.54x | **15.89 / 2.10x** | 16.28 / 2.05x |
| 128 | 4 | 32.25 | 28.06 / 1.14x | 20.58 / 1.54x | **20.35 / 1.56x** |
| 128 | 8 | 38.32 | 35.91 / 1.06x | 29.61 / 1.28x | **25.18 / 1.50x** |
| 128 | 16 | 42.43 | 39.90 / 1.06x | 30.58 / 1.36x | **28.56 / 1.46x** |
| 512 | 1 | 32.09 | 14.18 / 2.19x | **11.89 / 2.58x** | 13.14 / 2.36x |
| 512 | 2 | 33.05 | 22.23 / 1.46x | **16.50 / 1.94x** | 16.87 / 1.90x |
| 512 | 4 | 32.61 | 26.47 / 1.22x | 20.43 / 1.54x | **20.00 / 1.57x** |
| 512 | 8 | 36.20 | 33.57 / 1.07x | 30.30 / 1.17x | **24.77 / 1.40x** |
| 512 | 16 | 41.89 | 39.66 / 1.05x | 32.45 / 1.24x | **30.01 / 1.32x** |

Prompt 512 tokens were exact versus stock in every row; prompt 128 batches 8 and 16 differ for every implementation including stock+graph (reference nondeterminism, Section 85). The kernel sweep and the model agree: per-row small-tc is better at 1–2 rows, grouped-small from 4 rows. This motivated `adaptive-mix` (small-tc up to `SMALL_TC_MAX_ROWS = 4`, grouped-small up to the threshold, grouped above), timed in Section 89.

## 89. Decode launch sweep, `adaptive-mix`, and teacher-forced quality check (2026-12-11)

**Launch sweep** (job `26341265`, `gh117`, 10m41s; `moe_small_m_tune.py`, `run_small_m_tune.sbatch`; files `results/archive/tune_26341265/`). For `small-tc` and `grouped-small`, 108 configs each (BLOCK_N and BLOCK_K in {32, 64, 128}, warps in {2, 4, 8}, stages in {default, 2, 3, 4}) on Mixtral shapes with 1, 2, 4, 8, 12, 16 tokens, CUDA-graph timed gate+up plus down projections. All 1296 config/size combinations were bitwise equal to the original 64x64, 4-warp launch (BLOCK_K changes do not alter the result because each `tl.dot` accumulates its K sub-steps into the FP32 accumulator in order). Best configs over the relevant sizes: small-tc `(BLOCK_N 32, BLOCK_K 128, 2 warps, default stages)`, 1.09x summed over 1–16 tokens (1 token 212 → 179 us, 2 tokens 350 → 317 us); grouped-small `(128, 128, 2 warps, 4 stages)`, 1.06x (4 tokens 433 → 401 us, 16 tokens 649 → 623 us). Two warps won throughout: these launches are weight-bandwidth bound with tiny M. The tuned configs are now the defaults (`SMALL_M_CONFIGS`; `MOE_SMALL_TC_CONFIG` / `MOE_GROUPED_SMALL_CONFIG="64,64,4,0"` restores the original launch). With tuned launches, grouped-small is behind small-tc only at 1–2 tokens, so `SMALL_TC_MAX_ROWS` is now 2.

**adaptive-mix, untuned launches, crossover 4** (same job, prompt 128, 64 tokens, five repeats; end-to-end speedup vs stock and TPOT): batch 1 2.78x / 11.40 ms, batch 2 2.07x / 15.63 ms, batch 4 1.58x / 20.35 ms, batch 8 1.54x / 24.63 ms, batch 16 1.49x / 27.99 ms. It matched the better of adaptive-tc (batches 1–2) and adaptive-gs (batches 8–16), but at batch 4 it took the small-tc path (20.35 ms versus 19.94 ms for adaptive-gs), which is why the crossover moved to 2.

**Quality** (job `26340614`, `gh126`; `mixtral_decode_quality_check.py`, `run_decode_quality.sbatch`; `results/archive/quality_26340614/`). 16 prompts × 512 tokens; the last 64 tokens are teacher-forced one at a time through the KV cache, so every compared step runs the decode expert path. A = stock, B = stock again, C = hybrid (stock prefill, Triton decode):

| Decode path | Batch | top-1 agreement C vs A | mean KL(A‖C) | mean KL(A‖B), stock noise | perplexity A / C |
| --- | ---: | ---: | ---: | ---: | --- |
| adaptive-tc/12 | 4 | 100.00% | 2.94e-5 | 1.70e-5 | 1.0127 / 1.0129 |
| adaptive-tc/12 | 16 | 100.00% | 3.03e-5 | 2.14e-5 | 1.0128 / 1.0129 |
| adaptive-gs/16 | 4 | 100.00% | 2.55e-5 | 3.24e-5 | 1.0129 / 1.0127 |
| adaptive-gs/16 | 16 | 100.00% | 1.99e-5 | 2.06e-5 | 1.0128 / 1.0127 |

The Triton decode path is indistinguishable from stock run-to-run noise: identical top-1 predictions everywhere and KL of the same order as stock against itself. (Perplexity near 1 reflects the repetitive filler text of the fixed prompts; the point is the A/B/C comparison, not the absolute value.)

## 90. Final configuration: exact, same quality, 1.27x–2.90x end to end over stock and 1.21x–1.47x over graph-captured stock (2026-12-12)

Final configuration ("hybrid adaptive-mix + graph"): stock Transformers experts (grouped_mm) for prefill; for decode, Triton small-tc (1–2 token rows) or expert-grouped small-M (3–16 rows) with the tuned launch configs of Section 89; FP32 combine, bf16-silu activation; each decode step captured once into a CUDA graph and replayed. Job `26342064` (`tandon_advanced`, `gh129`, H200; `run_final_matrix.sbatch`; 45m26s, exit 0, no FAILED lines or tracebacks; files `results/archive/final_26342064/`, plots `results/plots/cuda_graph_p{128,512,2048}.png` via `tools/diagnostics/plot_cuda_graph_results.py`).

**Exactness gate** (generation benchmark, `--execution adaptive-mix --adaptive-threshold 16`, prompt 128, 8 tokens): route-locked all-layer replay exact `256/256` (max abs 0) at batches 1, 2, 4, and 16; greedy IDs matched stock at all four. Batches 1, 2, 4 also matched stock exactly in expert IDs and gates; batch 16 had 14 changed routed rows, within stock's own run-to-run variation (Section 88).

**Quality** (16 prompts × 512 tokens, last 64 teacher-forced through the decode path): top-1 agreement with stock 100.00% at batches 1, 4, and 16; mean KL(stock‖hybrid) 1.64e-5, 1.60e-5, 2.94e-5 versus stock‖stock 1.84e-5, 1.40e-5, 2.75e-5; perplexity equal to stock within 1.5e-4 in mean NLL.

**Evaluation matrix**, 64 output tokens, five repeats (three for prompt 2048). Speedup is median end-to-end time versus stock (no graph) and, in brackets, versus stock grouped_mm + CUDA graph. "adaptive-tc" is the Section 86 hybrid; it now also uses the tuned small-tc launch, which explains its faster batch-1/2 TPOT than in Section 86.

| Prompt | Batch | stock TPOT / total | stock+graph TPOT | hybrid adaptive-tc TPOT | **final TPOT** | **final total, speedup** | Tokens |
| ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| 128 | 1 | 30.91 ms / 1.990 s | 14.60 | 10.42 | **10.41** | 0.700 s, **2.84x [1.38x]** | exact |
| 128 | 2 | 31.48 / 2.027 | 21.09 | 14.19 | **14.19** | 0.938 s, **2.16x [1.46x]** | exact |
| 128 | 4 | 31.79 / 2.060 | 28.10 | 19.84 | **19.34** | 1.276 s, **1.61x [1.43x]** | exact |
| 128 | 8 | 38.58 / 2.502 | 35.79 | 29.41 | **24.22** | 1.598 s, **1.57x [1.46x]** | differ* |
| 128 | 16 | 42.20 / 2.776 | 39.80 | 30.61 | **27.58** | 1.856 s, **1.50x [1.42x]** | differ* |
| 512 | 1 | 33.08 / 2.143 | 14.18 | 10.80 | **10.80** | 0.739 s, **2.90x [1.29x]** | exact |
| 512 | 2 | 33.52 / 2.184 | 22.23 | 14.82 | **14.82** | 1.007 s, **2.17x [1.46x]** | exact |
| 512 | 4 | 32.88 / 2.189 | 26.49 | 19.68 | **18.87** | 1.308 s, **1.67x [1.37x]** | exact |
| 512 | 8 | 36.50 / 2.515 | 33.58 | 30.20 | **23.82** | 1.717 s, **1.46x [1.36x]** | exact |
| 512 | 16 | 42.14 / 3.066 | 39.71 | 32.42 | **29.02** | 2.242 s, **1.37x [1.30x]** | exact |
| 2048 | 1 | 31.75 / 2.153 | 15.09 | 11.92 | **11.91** | 0.872 s, **2.47x [1.23x]** | exact |
| 2048 | 4 | 33.13 / 2.505 | 30.88 | 23.79 | **22.91** | 1.860 s, **1.35x [1.27x]** | exact |
| 2048 | 8 | 44.26 / 3.635 | 41.58 | 38.37 | **31.95** | 2.863 s, **1.27x [1.21x]** | exact |

\* Prompt 128, batches 8 and 16: every implementation, including stock+graph, differs from the stock reference, and the stock static-cache reference itself differs from `model.generate()` (20/512 and 114/1024 tokens) while batches 1, 2, 4 match it exactly. These are BF16 nondeterminism in the reference; the route-locked replay and the quality check above are the correctness evidence there.

TTFT is unchanged from stock in every row (within 1%), since prefill runs the stock path. Output throughput at prompt 128, batch 16 is 552 tokens/s versus 369 (stock) and 390 (stock+graph).

Caveats: one H200, one model (Mixtral-8x7B-Instruct, BF16), greedy decoding, fixed synthetic prompts, batch at most 16 (decode Triton path threshold 16; larger batches fall back to grouped Triton decode, not measured here). CUDA-graph capture costs 0.1–0.6 s once per batch shape and is excluded from timings, as is Triton compilation. The comparison against stock+graph is the fair one for the kernel contribution; the comparison against stock (no graph) includes the CUDA-graph benefit, which stock also gets in the bracketed column.

## 91. Memory-bandwidth roofline estimate for the final matrix (2026-12-12)

ESTIMATE, not a measurement (`tools/diagnostics/roofline_estimate.py`). Decode at batch ≤16 is bound by reading weights from HBM, so the useful hardware yardstick is the minimum bytes a decode step must read divided by H200 peak bandwidth (taken as 4.8 TB/s). Per step it counts BF16 attention projections and router for 32 layers, `lm_head`, expert weights for the expected number of distinct experts per layer (uniform top-2 of 8 routing: 8·(1−0.75^B)), and KV-cache reads at the mean decode context. It ignores activations, writes, and cache re-reads, so true traffic is somewhat higher and the true fractions somewhat higher than shown. TPOT values are from job `26342064` (Section 90).

| Prompt | Batch | distinct experts/layer | GB per step | floor ms | implementation TPOT ms (% of roofline) ... |
| ---: | ---: | ---: | ---: | ---: | --- |
| 128 | 1 | 2.00 | 25.5 | 5.32 | stock 30.91 (17%); stock+graph 14.60 (36%); hybrid-tc 10.42 (51%); final 10.41 (51%) |
| 128 | 2 | 3.50 | 42.5 | 8.84 | stock 31.48 (28%); stock+graph 21.09 (42%); hybrid-tc 14.19 (62%); final 14.19 (62%) |
| 128 | 4 | 5.47 | 64.7 | 13.48 | stock 31.79 (42%); stock+graph 28.10 (48%); hybrid-tc 19.84 (68%); final 19.34 (70%) |
| 128 | 8 | 7.20 | 84.3 | 17.56 | stock 38.58 (46%); stock+graph 35.79 (49%); hybrid-tc 29.41 (60%); final 24.22 (73%) |
| 128 | 16 | 7.92 | 92.6 | 19.29 | stock 42.20 (46%); stock+graph 39.80 (48%); hybrid-tc 30.61 (63%); final 27.58 (70%) |
| 512 | 1 | 2.00 | 25.6 | 5.33 | stock 33.08 (16%); stock+graph 14.18 (38%); hybrid-tc 10.80 (49%); final 10.80 (49%) |
| 512 | 2 | 3.50 | 42.6 | 8.86 | stock 33.52 (26%); stock+graph 22.23 (40%); hybrid-tc 14.82 (60%); final 14.82 (60%) |
| 512 | 4 | 5.47 | 64.9 | 13.52 | stock 32.88 (41%); stock+graph 26.49 (51%); hybrid-tc 19.68 (69%); final 18.87 (72%) |
| 512 | 8 | 7.20 | 84.7 | 17.64 | stock 36.50 (48%); stock+graph 33.58 (53%); hybrid-tc 30.20 (58%); final 23.82 (74%) |
| 512 | 16 | 7.92 | 93.4 | 19.45 | stock 42.14 (46%); stock+graph 39.71 (49%); hybrid-tc 32.42 (60%); final 29.02 (67%) |
| 2048 | 1 | 2.00 | 25.8 | 5.37 | stock 31.75 (17%); stock+graph 15.09 (36%); hybrid-tc 11.92 (45%); final 11.91 (45%) |
| 2048 | 4 | 5.47 | 65.7 | 13.69 | stock 33.13 (41%); stock+graph 30.88 (44%); hybrid-tc 23.79 (58%); final 22.91 (60%) |
| 2048 | 8 | 7.20 | 86.3 | 17.98 | stock 44.26 (41%); stock+graph 41.58 (43%); hybrid-tc 38.37 (47%); final 31.95 (56%) |

The final configuration reaches roughly 45–74% of the bandwidth floor (51% at batch 1, about 70% at batches 4–16 for prompts up to 512). Graph-captured stock reaches 36–53% and stock 16–48%. Remaining headroom is largest at batch 1 (attention and non-expert kernels plus per-layer launch gaps inside the graph) and at prompt 2048 (KV-cache reads are counted but attention is stock).

## 92. Per-layer comparison with vLLM's fused MoE kernel: vLLM is 0–9% faster, MoEHotspot is bit-exact (2026-12-12)

Scripts: `moe_layer_capture_bench.py` (main venv: capture real decode expert calls, time stock and MoEHotspot), `moe_layer_vllm_bench.py` (separate `venv_vllm`: time vLLM on the same saved calls), `run_vllm_layer_bench.sbatch`. For each batch, a 128-token prompt is prefilled with stock and one decode step is run; for layers 0, 15, and 31 the experts-module inputs (hidden rows, top-2 expert IDs, gates) and stock output are captured. Each implementation is then timed on exactly those inputs inside a CUDA graph (median of five trials of 200 replays) and compared with the captured stock output. Implementations: stock Transformers experts (grouped_mm); MoEHotspot final decode path (`adaptive-mix`, threshold 16, tuned launches, FP32 combine); vLLM `fused_experts(hidden, w13, w2, topk_weights, topk_ids)` with Transformers' `gate_up_proj` as `w13` (gate rows first) and `down_proj` as `w2`, BF16, SiLU-and-mul, vLLM's default kernel configuration.

vLLM environment: separate venv `/scratch/sa9876/moehotspot/venv_vllm` (vllm 0.35.0, torch 2.14.0+cu130, triton 3.8.0, transformers 5.25.1; main venv unchanged: torch 2.15.0+cu134, triton 3.9.0). Installing on the login node was killed (exit 137; that install log is not kept), so the job installs it on the compute node. Job `26355237` (40m27s) measured stock and MoEHotspot but every vLLM call failed with `TypeError: fused_experts() got an unexpected keyword argument 'inplace'` (the benchmark passed an argument removed in vLLM 0.35); fixed and rerun as job `26358473` (`gh117`, 4m59s, exit 0). Files: `results/archive/vllm_layer_26355237/`, `results/archive/vllm_layer_26358473/`.

Job `26358473`, microseconds per expert-layer call:

| Batch | Layer | stock | MoEHotspot | vLLM | MoEHotspot vs stock | vLLM vs stock | vLLM time / MoEHotspot time | MoEHotspot vs stock output | vLLM vs stock output (max abs, rel L2) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 0 | 348.3 | 193.2 | 180.3 | 1.80x | 1.93x | 0.93 | exact | 9.8e-4, 3.0e-3 |
| 1 | 15 | 349.9 | 194.2 | 180.3 | 1.80x | 1.94x | 0.93 | exact | 1.6e-2, 3.3e-3 |
| 1 | 31 | 344.3 | 194.4 | 182.2 | 1.77x | 1.89x | 0.94 | exact | 2.5e-1, 2.1e-3 |
| 2 | 0 | 492.0 | 273.4 | 274.4 | 1.80x | 1.79x | 1.00 | exact | 9.8e-4, 3.0e-3 |
| 2 | 15 | 614.7 | 336.0 | 335.7 | 1.83x | 1.83x | 1.00 | exact | 1.6e-2, 3.2e-3 |
| 2 | 31 | 614.7 | 337.9 | 336.3 | 1.82x | 1.83x | 1.00 | exact | 1.3e-1, 2.9e-3 |
| 4 | 0 | 603.7 | 366.6 | 333.7 | 1.65x | 1.81x | 0.91 | exact | 2.0e-3, 3.1e-3 |
| 4 | 15 | 738.5 | 441.4 | 425.8 | 1.67x | 1.73x | 0.96 | exact | 1.6e-2, 3.2e-3 |
| 4 | 31 | 736.6 | 443.7 | 424.6 | 1.66x | 1.74x | 0.96 | exact | 5.0e-1, 3.0e-3 |
| 8 | 0 | 1034.1 | 590.9 | 568.5 | 1.75x | 1.82x | 0.96 | exact | 2.0e-3, 3.0e-3 |
| 8 | 15 | 954.9 | 594.3 | 569.1 | 1.61x | 1.68x | 0.96 | exact | 1.6e-2, 3.3e-3 |
| 8 | 31 | 856.1 | 518.2 | 498.3 | 1.65x | 1.72x | 0.96 | exact | 1.0e+0, 3.2e-3 |
| 16 | 0 | 958.6 | 596.3 | 572.6 | 1.61x | 1.67x | 0.96 | exact | 2.0e-3, 3.1e-3 |
| 16 | 15 | 989.5 | 597.7 | 569.6 | 1.66x | 1.74x | 0.95 | exact | 1.6e-2, 3.2e-3 |
| 16 | 31 | 873.9 | 522.7 | 497.4 | 1.67x | 1.76x | 0.95 | exact | 1.0e+0, 3.0e-3 |

Findings. (1) MoEHotspot's decode expert layer is 1.61–1.83x faster than stock grouped_mm under the same CUDA graph and bit-exact in all 15 captured calls (job `26355237` reproduced these within 3%). (2) vLLM's fused MoE kernel is faster still, by 0% at batch 2 and 4–9% elsewhere (median about 5%). (3) vLLM is not exact versus stock: relative L2 2–3e-3 in every call and max abs up to 1.0 on layer 31 (whose outputs are large), i.e. ordinary BF16 rounding differences from fusing SiLU-and-mul and the router-weighted reduction differently; MoEHotspot has zero difference. This was measured at the module boundary only; the effect of vLLM's differences on generated tokens was not measured here.

Honest framing: MoEHotspot does not beat the state-of-the-art fused MoE kernel in speed. It reaches 91–100% of vLLM's per-layer speed while remaining bit-identical to Transformers, which vLLM is not. Caveats: vLLM ran in its own process with torch 2.14/triton 3.8 versus torch 2.15/triton 3.9 for the other two (same node, same inputs, same timing method); vLLM's default kernel configs were used (no vLLM-side tuning); three layers and one decode step per batch; end-to-end vLLM serving (its attention, scheduler, and graphs) was not compared.

## 93. Fused decode MoE kernel (adaptive-fused) and head-to-head with vLLM

Job 26359069 (H200 gh116, account torch_pr_1048_tandon_advanced, 21m57s, COMPLETED 0:0). Logs and CSVs in `results/archive/fused_26359069/`.

What changed. New execution `grouped-small-fused` (and `adaptive-fused` = fused for <=16 rows, grouped above; `adaptive-mix-fused` = small-tc for <=2 rows, fused for 3-16, grouped above). The decode MoE layer runs in four launches instead of about twelve:

1. `fused_route_sort_kernel`: one program computes a stable sort of the routes by expert plus per-expert counts and offsets (replaces argsort, scatter_add, cumsum).
2. Zero-fill of the FP32 output.
3. `fused_gate_up_swiglu_kernel`: expert-grouped gate and up projections with two accumulators over the same K loop; each is rounded to BF16 (as the stored gate_up tensor was), then the bf16-silu SwiGLU is applied in the epilogue. The 2*14336-wide gate_up intermediate is never written; tokens are read directly through route // top_k (no repeat_interleave).
4. `fused_down_combine_kernel`: expert-grouped down projection, rounded to BF16, multiplied by the FP32 gate and atomically added into the FP32 output. With top-2 routing each output element receives exactly two additions onto 0, and (0 + a) + b == (0 + b) + a, so the result is identical to the index_add_ combine regardless of order.

Old paths are unchanged and selectable. Launch configs are untuned first guesses (gate_up 64x128, 2 warps, 4 stages; down 128x128, 2 warps, 4 stages; env `MOE_FUSED_GATE_UP_CONFIG` / `MOE_FUSED_DOWN_CONFIG`).

Gate 1 (synthetic Mixtral shapes, `moe_fused_check.py`): fused output bitwise equal to `grouped-small` for 1, 2, 4, 8, 12, 16 tokens. Full-layer CUDA-graph time, adaptive-mix -> fused: 199.3 -> 206.3 us (1 token), 342.7 -> 355.5 (2), 449.7 -> 440.7 (4), 604.4 -> 573.6 (8), 687.3 -> 654.1 (12), 688.8 -> 654.3 (16).

Gate 2 (route-locked replay on real Mixtral, `--execution adaptive-fused --adaptive-threshold 16`, prompt 128, 8 new tokens): exact BF16-boundary outputs=256/256 at batch 1, 2, 4 and 16 (4/4).

Per-layer timing on captured real decode calls (layers 0/15/31, batch 1-16, CUDA graph per call, us; vLLM 0.35.0 `fused_experts` in its own venv on the same inputs):

| batch | stock | ours (adaptive-mix) | ours fused | vLLM | best ours vs vLLM |
|---|---|---|---|---|---|
| 1 | 344.0-349.7 | 196.2-197.2 | 203.1-204.5 | 183.1-185.0 | vLLM 6-7% faster |
| 2 | 490.9-615.7 | 276.6-342.4 | 272.7-358.7 | 277.9-342.4 | tie (-0.2% to +1.9%) |
| 4 | 602.7-737.9 | 372.1-450.3 | 358.2-443.7 | 341.9-436.0 | vLLM 2-5% faster |
| 8 | 855.9-1033.9 | 526.9-605.7 | 496.0-574.7 | 506.2-578.5 | fused 1-2% faster (all 3 layers) |
| 16 | 873.9-989.7 | 530.0-608.3 | 499.2-578.9 | 506.2-583.9 | fused 0.6-1.4% faster (all 3 layers) |

Fused vs stock: 1.66-1.81x per layer. Exactness: fused max abs difference vs stock 0.0 on all 15 calls and fused == adaptive-mix on all 15; vLLM is never bit-exact (rel L2 2.1e-3 to 3.3e-3, max abs up to 1.0 on layer 31).

End-to-end (CUDA-graph decode benchmark, 64 new tokens, 5 repeats, medians; speedups vs stock-default):

| workload | stock-default TPOT | stock+graph | adaptive-mix (hybrid+graph) | adaptive-fused (hybrid+graph) |
|---|---|---|---|---|
| p128 b1 | 31.80 ms | 14.62 ms (2.18x) | 10.42 ms (3.05x) | 10.66 ms (2.98x) |
| p128 b4 | 31.99 ms | 28.08 ms (1.14x) | 19.35 ms (1.65x) | 18.86 ms (1.70x) |
| p128 b16 | 42.51 ms | 40.04 ms (1.06x) | 27.60 ms (1.54x) | 26.74 ms (1.59x) |
| p512 b8 | 36.58 ms | 33.60 ms (1.09x) | 23.80 ms (1.54x) | 23.16 ms (1.58x) |

Total-time speedups vs stock-default: p128 b1 2.92x (mix) / 2.86x (fused); b4 1.62x / 1.66x; b16 1.50x / 1.55x; p512 b8 1.47x / 1.50x. Fused vs adaptive-mix TPOT: -2.3% at b1, +2.6% at b4, +3.2% at b16, +2.8% at p512 b8. Tokens match stock exactly at p128 b1/b4 and p512 b8; at p128 b16 stock itself is not reproducible (stock+graph differs from stock-default in 190/1024 tokens), so token comparison is not meaningful there and the route-locked replay is the exactness evidence.

Findings. (1) The fused kernel is bit-exact by construction and verified (gate 1 and 256/256 replay). (2) At decode batch 8-16 it is slightly faster than vLLM's fused MoE kernel per layer (0.6-2%) while vLLM is not exact. (3) At batch 1-4 vLLM is still 2-7% faster; at 1-2 rows the per-route small-tc kernel beats the fused grouped kernel, which motivates `adaptive-mix-fused`. (4) End to end, fused improves TPOT by 2.6-3.2% at batch 4-16 over adaptive-mix and loses 2.3% at batch 1.

Caveats. Margins vs vLLM are 1-2% and within what a different toolchain could shift: vLLM uses torch 2.14 / triton 3.8, ours torch 2.15 / triton 3.9. Layer-level only for vLLM (vLLM is not a drop-in inside Transformers). One H200, one model. Fused launch configs are untuned (next: `moe_fused_tune.py`).

## 94. Fused-kernel launch tuning and adaptive-mix-fused

Job 26360965 (H200 gh124, 19m13s, COMPLETED 0:0). Logs and CSVs in `results/fused_tune_26360965/`.

Sweep (`moe_fused_tune.py`): 81 configs per fused stage (BLOCK_N 32/64/128 x BLOCK_K 64/128/256 x warps 2/4/8 x stages default/3/4), with the other stage at its default, timed as the full fused layer in a CUDA graph at 4, 8 and 16 tokens. Every config that compiled was bitwise equal to the unfused grouped-small path (gate_up: 72/81 exact, the other 9 were BLOCK_N=128 x BLOCK_K=256 configs that raised OutOfResources; down: 81/81 exact).

- gate_up + SwiGLU: best (32, 256, 4 warps, 4 stages), 1763.7 us summed over 4/8/16 tokens vs default 1798.2.
- down + combine: best (128, 128, 4 warps, default stages), 1790.6 us vs default 1797.7.

The sweep scores each stage with the other at its default; the combined effect is larger than either alone. With both tuned (env `MOE_FUSED_GATE_UP_CONFIG=32,256,4,4`, `MOE_FUSED_DOWN_CONFIG=128,128,4,0`), synthetic full-layer time adaptive-mix -> fused: 200.3 -> 204.7 us (1 token), 342.2 -> 333.4 (2), 450.5 -> 407.4 (4), 604.4 -> 563.3 (8), 687.3 -> 640.1 (12), 688.6 -> 640.4 (16). Bitwise equal to grouped-small at all six sizes.

New dispatch `adaptive-mix-fused`: small-tc for <=2 rows, fused for 3..threshold, grouped above. Route-locked replay with tuned configs: exact BF16-boundary outputs=256/256 at batch 1, 2, 4, 16 (4/4).

End-to-end (64 new tokens, 5 repeats, medians; TPOT in ms, speedup vs stock-default TPOT):

| workload | stock-default | stock+graph | adaptive-mix | adaptive-mix-fused | fused vs mix |
|---|---|---|---|---|---|
| p128 b1 | 30.64 | 14.62 (2.10x) | 10.42 (2.94x) | 10.41 (2.94x) | same path |
| p128 b2 | 30.80 | 21.81 (1.41x) | 14.22 (2.17x) | 14.22 (2.17x) | same path |
| p128 b4 | 31.77 | 28.10 (1.13x) | 19.37 (1.64x) | 18.10 (1.76x) | -6.6% |
| p128 b8 | 38.52 | 35.74 (1.08x) | 24.27 (1.59x) | 22.92 (1.68x) | -5.5% |
| p128 b16 | 42.81 | 39.92 (1.07x) | 27.65 (1.55x) | 26.32 (1.63x) | -4.8% |
| p512 b1 | 33.22 | 14.18 (2.34x) | 10.79 (3.08x) | 10.79 (3.08x) | same path |
| p512 b4 | 31.86 | 26.47 (1.20x) | 18.86 (1.69x) | 17.65 (1.81x) | -6.4% |
| p512 b8 | 36.14 | 33.53 (1.08x) | 23.83 (1.52x) | 22.51 (1.61x) | -5.6% |
| p512 b16 | 41.97 | 40.00 (1.05x) | 29.06 (1.44x) | 27.75 (1.51x) | -4.5% |

Versus stock+graph (same CUDA graphs, only the expert kernel differs), adaptive-mix-fused TPOT is 1.40x (p128 b1), 1.53x (b2), 1.55x (b4), 1.56x (b8), 1.52x (b16), 1.31x (p512 b1), 1.50x (b4), 1.49x (b8), 1.44x (b16) faster. TTFT is unchanged (prefill is stock in the hybrid). Tokens match stock exactly at p128 b1/b2/b4 and all p512 batches; at p128 b8 and b16 stock+graph itself differs from stock-default (20/512 and 168/1024 tokens), so token equality is not a usable check there and the route-locked replay is the exactness evidence.

Finding: tuned fusion gives 4.5-6.6% lower TPOT than the previous best at batch 4-16 with no exactness cost; adaptive-mix-fused is the new default decode path.

## 95. Serving-style simulation (Poisson arrivals, static batching)

Jobs 26360966 (serving, H200 gh122, 28m07s, COMPLETED 0:0), 26363088 and 26363376 (batch-1 spot checks, COMPLETED 0:0). Script `mixtral_serving_sim.py`; logs and CSV in `results/serving_26360966/`. Fused configs from section 94 (`MOE_FUSED_GATE_UP_CONFIG=32,256,4,4`, `MOE_FUSED_DOWN_CONFIG=128,128,4,0`).

Setup. 64 requests per rate, Poisson arrivals at 0.5, 1, 2, 4 requests/s (seeded; the identical trace is replayed for every implementation). Prompt length 128 / 512 / 2048 tokens with probability 0.5 / 0.35 / 0.15, output length uniform in 32-128 tokens, greedy. Static batching: when the GPU is free the server takes the oldest waiting request plus waiting requests with the same prompt length, up to 16 (8 for 2048-token prompts), pads to a bucket in {1, 2, 4, 8, 16} and runs prefill plus decode until the longest request in the batch finishes; each request completes at its own last token. GPU time is measured with CUDA events; the queue runs on a virtual clock driven by those measurements. One-time setup per implementation (static caches, warm-up, CUDA-graph capture for every bucket and prompt length) is excluded: 22.5 s stock, 8.6 s stock+graph, 10.5 s ours. Implementations: stock-default (Transformers, grouped_mm experts, no graph), stock-grouped_mm+graph, and ours = hybrid stock prefill + adaptive-mix-fused decode (threshold 16) + CUDA graph.

Results (p50 / p95 / p99; TPOT p50 in ms):

| rate (req/s) | implementation | batches (mean size) | TTFT (s) | E2E latency (s) | TPOT p50 | throughput (tok/s) |
|---|---|---|---|---|---|---|
| 0.5 | stock | 42 (1.52) | 2.31 / 7.01 / 8.74 | 5.07 / 9.04 / 11.94 | 31.64 | 38.9 |
| 0.5 | stock+graph | 62 (1.03) | 0.16 / 2.80 / 3.98 | 1.66 / 3.98 / 5.20 | 15.74 | 40.3 |
| 0.5 | ours | 62 (1.03) | 0.06 / 1.65 / 2.69 | 1.08 / 2.79 / 3.53 | 10.81 | 40.9 |
| 1 | stock | 20 (3.20) | 5.49 / 11.21 / 11.86 | 8.76 / 14.13 / 15.97 | 34.51 | 69.5 |
| 1 | stock+graph | 32 (2.00) | 2.45 / 6.60 / 7.61 | 4.29 / 8.60 / 11.00 | 22.58 | 71.9 |
| 1 | ours | 45 (1.42) | 1.09 / 3.02 / 3.20 | 2.20 / 3.96 / 4.23 | 13.09 | 77.2 |
| 2 | stock | 12 (5.33) | 5.59 / 10.87 / 12.46 | 7.60 / 14.10 / 15.64 | 41.57 | 107.5 |
| 2 | stock+graph | 13 (4.92) | 3.14 / 10.87 / 12.26 | 6.00 / 13.06 / 15.07 | 33.74 | 114.7 |
| 2 | ours | 22 (2.91) | 1.95 / 5.72 / 6.44 | 3.27 / 7.22 / 8.15 | 19.46 | 129.6 |
| 4 | stock | 9 (7.11) | 8.44 / 18.25 / 19.40 | 11.11 / 20.83 / 21.95 | 43.01 | 138.5 |
| 4 | stock+graph | 9 (7.11) | 7.25 / 15.81 / 17.28 | 10.10 / 19.19 / 19.97 | 39.60 | 154.1 |
| 4 | ours | 10 (6.40) | 5.70 / 10.57 / 11.32 | 8.10 / 12.59 / 13.15 | 26.28 | 189.5 |

p99 end-to-end latency, ours vs stock+graph / stock: 3.53 vs 5.20 / 11.94 s (0.5 req/s), 4.23 vs 11.00 / 15.97 s (1), 8.15 vs 15.07 / 15.64 s (2), 13.15 vs 19.97 / 21.95 s (4). Throughput at 4 req/s: 189.5 vs 154.1 / 138.5 tok/s (+23% / +37%). Faster decode also shortens queueing, so tail TTFT improves more than per-token speed: at 1 req/s p99 TTFT is 3.20 s vs 7.61 s (stock+graph) and 11.86 s (stock).

Correctness. (a) In the serving runs, per-request tokens vs the stock-default run differ for 13/14/17/6 of 64 requests (stock+graph) and 17/14/19/11 (ours) at the four rates. A faster server forms different batches (for example 62 batches of ~1 vs 42 of ~1.5 at 0.5 req/s), so the same request runs at a different batch size and stock Transformers is not batch-invariant; this comparison therefore mixes batching with kernel effects. (b) Batch-1 spot check (job 26363376): the first 16 requests of the trace, each run alone through the same server code, for stock-default twice, stock+graph, and ours twice. stock-default vs stock-default: 12/16 identical. Every pair of runs, including ours vs stock+graph (10/16 and 13/16) and ours vs ours (12/16), agrees on 10-13 of 16. All differing requests have 128-token prompts and first diverge at generated token 21-108; all 512- and 2048-token requests are identical in every pair. So the token differences are explained by stock's own run-to-run variation in this setting; ours differs from stock no more than stock differs from itself. The kernel-level exactness evidence remains the route-locked replay (256/256, sections 93-94), which removes this variation by feeding identical expert inputs.

Caveats. Static batching only (no continuous batching, no preemption); same-length batching (no padding masks); a single GPU; synthetic arrivals and prompts; 64 requests per rate, so p99 rests on very few requests; virtual clock (host overhead between batches is not counted). The root cause of stock's run-to-run token variation at batch 1 with 128-token prompts over up to 128 generated tokens was not isolated; earlier repeatability checks used 8-64 generated tokens and did not show it.

## 96. Larger batches (32, 64, 128) and per-layer sweep to 2048 rows

Jobs 26365263 (`run_big_batch.sbatch`, H200 gh134, 20m08s, COMPLETED 0:0; `results/bigbatch_26365263/`) and 26364746 (`run_rows_sweep.sbatch`, 3m12s, COMPLETED 0:0; `results/rows_26364746/`). Earlier attempts: 26364118 (b128 gate OOM in stock `generate()`), 26364482 (b128 gate OOM again with a 32-token prompt; see below). Fused launch configs from section 94.

**Why b128 needed a change to the stock reference.** Transformers 5.22.2 `generate()` switches the experts implementation from `grouped_mm` to `batched_mm` for decoding (`_optimize_model_for_decode`). `batched_mm` gathers one copy of the selected expert weights per route (`self.gate_up_proj[expert_ids]`), 56 GiB at 256 routes, and the stock reference ran out of memory on the 141 GB H200 at batch 128 with any prompt length. New flag `--keep-grouped-mm-decode` (mixtral_triton_generation_benchmark.py) disables that switch so the stock reference decodes with `grouped_mm`; used only for the b128 gate. Our kernels never copy weights.

**Gates.** (1) Synthetic bitwise check, fused vs grouped-small, 16-128 tokens: equal at every count. (2) Route-locked all-layer replay, `adaptive-mix-fused --adaptive-threshold 128`, 8 new tokens: 256/256 exact BF16-boundary outputs, max abs 0, at batch 32, 64 (prompt 128) and 128 (prompt 128, stock grouped_mm decode reference). 3/3 passed. (3) Rows sweep (job 26364746): every one of our paths bitwise equal to every other at 1, 2, 4, ..., 2048 rows ("all our paths bitwise equal at every token count: True"); small-tc and fused are limited to 128 tokens (256 routes) and were not run above that.

**Per-layer, real Mixtral decode calls** (layers 0, 15, 31; one CUDA-graph capture each; "best ours" = the faster of adaptive-mix thr16 and adaptive-mix-fused thr128; all of ours exact, vLLM never exact, rel L2 2.1e-3 to 3.3e-3):

| batch | stock / best ours (range over 3 layers) | best ours / vLLM time |
|---|---|---|
| 1 | 1.74-1.77x | 1.067-1.078 (vLLM faster) |
| 2 | 1.78-1.80x | 0.994-1.010 (tie) |
| 4 | 1.81x | 0.937-0.976 (ours faster) |
| 8 | 1.69-1.84x | 0.960-0.976 (ours faster) |
| 16 | 1.69-1.79x | 0.964-0.971 (ours faster) |
| 32 | 1.64-1.72x | 0.944-0.966 (ours faster) |
| 64 | 1.26-1.33x | 1.214-1.246 (vLLM faster) |
| 128 | 1.05-1.26x | 1.242-1.354 (vLLM faster) |

**Synthetic rows sweep, 1-2048 rows** (layer-0 shapes, uniform random top-2 routing; us per MoE layer):

| rows | stock | best ours (path) | vLLM | stock / best ours |
|---|---|---|---|---|
| 1 | 342.6 | 196.8 (small-tc) | 183.7 | 1.74x |
| 2 | 493.0 | 263.8 (fused) | 277.5 | 1.87x |
| 4 | 878.0 | 482.2 (fused) | 495.9 | 1.82x |
| 8 | 1002.5 | 560.6 (fused) | 576.8 | 1.79x |
| 16 | 953.9 | 564.3 (fused) | 583.6 | 1.69x |
| 32 | 1049.2 | 644.2 (fused) | 686.7 | 1.63x |
| 64 | 1060.1 | 804.7 (fused) | 666.3 | 1.32x |
| 128 | 1038.5 | 854.2 (fused) | 693.7 | 1.22x |
| 256 | 1045.0 | 1266.4 (grouped) | 787.3 | 0.83x |
| 512 | 1505.5 | 2035.6 (grouped) | 1156.9 | 0.74x |
| 1024 | 2081.4 | 3571.9 (grouped) | 1918.3 | 0.58x |
| 2048 | 3268.7 | 7016.1 (grouped) | 3282.6 | 0.47x |

Our kernels beat stock up to 128 rows and lose from 256 rows up; the cost model (section 97) puts the crossover at 161-196 rows. Rows of 256+ occur in prefill (e.g. 16 prompts x 128 tokens = 2048 rows), which the hybrid already sends to stock. vLLM's kernel takes 3-7% longer than ours at 2-32 rows and 17-19% less time at 64-128 rows on this data (on the real-call data above our best takes 21-35% longer than vLLM at 64-128), and matches stock at 2048 rows.

**End to end, prompt 128, 64 new tokens, 5 repeats in one process** (`--hybrid-max-rows 128`; TPOT ms, speedup = stock-default TPOT / TPOT):

| batch | stock | stock+graph | adaptive-mix thr16 | adaptive-mix-fused thr32 | adaptive-mix-fused thr128 | best vs stock / vs stock+graph |
|---|---|---|---|---|---|---|
| 32 | 45.93 | 43.30 (1.06x) | 33.97 (1.35x) | 30.63 (1.50x) | 30.63 (1.50x) | 1.50x / 1.41x |
| 64 | 50.22 | 47.56 (1.06x) | 39.44 (1.27x) | 39.44 (1.27x) | 40.45 (1.24x) | 1.27x / 1.21x |
| 128 | 59.84 | 57.20 (1.05x) | 52.43 (1.14x) | 52.45 (1.14x) | 52.13 (1.15x) | 1.15x / 1.10x |

Output throughput at batch 128: 1977.7 tok/s (ours, fused thr128) vs 1837.5 (stock+graph) and 1772.6 (stock). TTFT equal within 3% across implementations (prefill is stock). Peak memory identical per batch (88.8 / 90.7 / 94.4 GiB).

**Thresholds set from these data.** Fused for 3-32 rows (thr32) and grouped for 33-128 rows: at batch 64 fused thr128 is 2.6% slower than grouped (the fused kernel's 32-row tile regime, section 97), at batch 128 0.6% faster, so thr32 is the simpler rule with at most 0.6% loss. Hybrid row limit 128 (decode calls of up to 128 rows on our kernels, stock above): needed for any gain at batch 128 (stock+graph 57.20 ms vs ours 52.13-52.45 ms). The headline runs (sections 94, 99, ablation, energy) use batches up to 16 and the default limit 64, which gives identical decode paths for batch <= 64; the default was left at 64 while those jobs run so every repeat uses the same code path.

**Tokens.** At batch 32-128 every implementation, including stock-default itself, produced different tokens between repeats inside one process ("repeat N tokens differ from repeat 1", 60 warnings, all implementations), so token comparisons with the reference (193-890 differing tokens) carry no information about our kernels; the route-locked replay (256/256) is the exactness evidence at these batch sizes. Likely cause: stock prefill at 4096-16384 rows is not run-to-run deterministic; not isolated.

**Caveats.** One process, one capture per per-layer point (the 5-capture spread at batch 1-16 in job 26363458 was under 0.5%); real-call per-layer numbers are three layers of one prompt set; synthetic sweep uses uniform random routing; no full-model run above batch 128 (KV cache plus 87 GiB weights); the larger vLLM margin at 64-128 is in its tile configs tuned for those sizes, while our fused kernel's tall-tile configs were not tuned.

## 97. Analytical cost model for the decode paths (H200)

Script `moe_cost_model.py`; inputs are the synthetic per-path layer timings of job 26363430 (dense decode grid, 1-128 tokens; `results/paths_26363430/`) and job 26364746 (1-2048 rows; `results/rows_26364746/`). Outputs: `results/paths_26363430/cost_model_train64.txt`, `results/rows_26364746/cost_model_train{256,1024}.txt`, figures `results/plots/cost_model_h200.png` and `results/plots/cost_model_rows_train{256,1024}_h200.png`.

Model. For path p and n token rows (top-2 of 8 experts), T_p(n) = a_p * bytes_p(n) + c0_p + c1_p * 2n. bytes_p(n) is the expected expert-weight traffic from routing alone (Monte Carlo, 4000 random top-2 draws): W * active_experts(n) for stock and the grouped paths (each expert's weights read once), W * 2n for small-tc (each route streams its expert; per-route term dropped as collinear). W = 352.3 MB, one expert's BF16 weights. Three non-negative coefficients per path are fitted by NNLS on the training counts only; every other measured count is held out.

Fit on the dense decode grid (train 1, 4, 16, 64; held out 2, 3, 6, 8, 12, 24, 32, 48, 96, 128):

| path | c0 (us) | c1 (us/route) | train MAPE | held-out MAPE | held-out max error |
|---|---|---|---|---|---|
| stock | 90.2 | 0.21 | 2.1% | 5.3% | 16.6% |
| small-tc | 147.1 | 0.00 | 4.7% | 4.2% | 13.0% |
| grouped-small | 101.9 | 2.90 | 0.8% | 12.4% | 25.4% |
| fused (grouped-small-fused) | 64.0 | 1.92 | 2.7% | 9.6% | 23.9% |
| grouped | 340.2 | 0.43 | 0.4% | 5.6% | 17.7% |

Policy check on the 10 held-out counts (sum of measured per-layer time of the path each policy picks): model argmin 6312.3 us = 1.036x oracle (measured fastest path); best single fixed path (fused) 6197.5 us = 1.017x; stock 9699.1 us = 1.592x. The model picks the oracle path at 7 of 10 held-out counts; its largest miss is 48 tokens (picks fused, 793.9 us, vs grouped-small 689.4 us, +15.2%), where the fused kernel's measured time jumps because its row tile switches from 16 to 32 rows at 64 routes; the model has no tile-size term.

Switch points, model vs measured (first count on the measured grid where the second path is faster):

| switch | model | measured |
|---|---|---|
| small-tc -> fused | 1 | 2 |
| small-tc -> grouped-small | 5 | 4 |
| grouped-small -> grouped | 35 | 64 |
| fused -> grouped | 64 | 64 (811.7 vs 812.6 us, a tie; fused is faster again at 96 and 128) |

Hybrid switch to stock (rows sweep, 1-2048). Trained on 1, 4, 16, 64, 256 the model puts the point where stock beats the best of our paths at 161 rows; trained on 1, 4, 16, 64, 1024 at 196 rows. Measured: our best is faster at 128 rows (854.2 vs 1038.5 us) and stock is faster at 256 (1045.0 vs 1266.4 us), so the measured crossover lies in 129-256 and both predictions fall inside it. With 1024 in the training set the stock path's held-out MAPE is 8.1% (max 22.0%); with training up to 256 only it is 23.5% (max 67.4%), because stock is flat at ~1050 us up to 256 rows and the fit cannot see its compute-bound growth beyond. Consequence for the system: the hybrid row limit (Triton for calls with at most this many rows, stock above) should be 128, not the earlier 64; decode batches up to 128 stay on our kernels, every prefill call of 256+ rows goes to stock.

Caveats. The fitted a_p imply "effective bandwidths" of 2.9-9.2 TB/s, some above the H200's HBM peak (4.8 TB/s), so a_p is an empirical coefficient, not a bandwidth: the fixed and per-route terms absorb part of the cost and the bytes term is an expectation over random routes, not the routes actually timed. Synthetic inputs with uniformly random routing; one GPU; one timing run per point (graph replay medians). The model reproduces the measured switch points within one grid step and its policy is within 3.6% of the oracle, but it does not beat the simple measured rule (best fixed fused path for 2-128 rows, 1.017x oracle); its value is explaining why the switches sit where they do (fixed launch cost vs weight traffic vs per-row work) and predicting the stock crossover between grid points.

## 98. Prefill stays on stock by design: tile sweep for the grouped Triton kernel

Job 26363430 (`moe_path_timing.py --mode prefill`, H200, CUDA-graph replay, synthetic Mixtral shapes, random top-2 routing); CSV `results/paths_26363430/paths_prefill_26363430.csv`. The exact grouped Triton kernel (the same arithmetic as the decode paths, BF16 outputs bitwise equal to the reference) was timed for every tile in BLOCK_M {32, 64, 128} x BLOCK_N {64, 128, 256} x BLOCK_K {32, 64} x warps {4, 8} = 36 configurations, at 1024, 4096 and 16384 rows (e.g. 8 x 128, 8 x 512 and 8 x 2048 prompt tokens), against stock Transformers grouped_mm (cuBLAS-backed). All 36 configurations ran and were exact at every row count.

| rows | stock grouped_mm (us) | Triton default tiles 32x128x64 w4 (us) | vs stock | best exact tiles 128x256x64 w8 (us) | vs stock |
|---|---|---|---|---|---|
| 1024 | 1737.2 | 3485.1 | 0.50x | 1817.1 | 0.96x |
| 4096 | 5593.1 | 13389.9 | 0.42x | 6006.8 | 0.93x |
| 16384 | 21653.5 | 53919.5 | 0.40x | 23612.5 | 0.92x |

Finding. Prefill MoE calls are large, compute-bound GEMMs where cuBLAS is already efficient; the best Triton tiling reaches 92-96% of stock speed and never passes it, and the gap widens with size. This is the reason for the hybrid design (section 86): stock grouped_mm for prefill (and any call above the row limit), our kernels only for decode, where calls are small and memory/launch bound. Section 97's rows sweep places the decode-to-stock crossover between 129 and 256 rows. Prefill expert computation is therefore unchanged from stock, so no TTFT difference in the end-to-end tables comes from a faster prefill kernel.

Caveats. Synthetic inputs and uniform random routing (real prefill routing is less balanced, which would affect both paths); one GPU; tile sweep only (no split-K, no persistent kernels, no FP8), so a better Triton prefill kernel may exist, but building one is outside this project's scope.

## 99. Report numbers with error bars: gates, quality, per-layer vs vLLM, end-to-end matrix

Final configuration for all rows: stock prefill, adaptive-mix-fused decode (small-tc for 1-2 rows, tuned fused kernel for 3-16), hybrid row limit 64, CUDA-graph decode, fused configs of section 94. Jobs 26363458 (`run_report_layer.sbatch`, 12m40s, COMPLETED 0:0; `results/report_layer_26363458/`) and 26363460 (`run_report_e2e.sbatch`, H200 gh122, 42m50s, COMPLETED 0:0, no tracebacks or failed rows; `results/report_e2e_26363460/`). Tables are produced by `analyze_e2e.py errorbars` (`results/report_e2e_26363460/errorbars.md`); figure `results/plots/report_e2e_errorbars_h200.png`.

**Gates (26363458).** (1) Synthetic bitwise: fused equal to grouped-small at 1, 2, 4, 8, 12, 16 tokens. (2) Route-locked all-layer replay: 256/256 exact, max abs 0, at batch 1, 2, 4, 8 and 16 (5/5). Stock was repeatable at batch 1-8 (same expert IDs, exact gates) and changed 6 routed rows at batch 16, within stock's own variation.

**Quality (26363458), 16 prompts x 512 tokens, last 64 teacher-forced through the decode path:**

| batch | top-1 agreement with stock | mean KL(stock‖ours) | mean KL(stock‖stock repeat) | NLL ours − stock |
|---|---|---|---|---|
| 1 | 100.00% | 1.646e-5 | 1.613e-5 | +1.6e-5 |
| 4 | 100.00% | 1.769e-5 | 2.056e-5 | −1.7e-4 |
| 16 | 100.00% | 2.501e-5 | 1.542e-5 | +4.9e-5 |

At batch 16 the KL is 1.6x the stock-vs-stock value (both near 2e-5, perplexity 1.0128 for both); at batch 1 and 4 it is equal or lower.

**Per layer vs vLLM, 5 independent CUDA-graph captures each (26363458)** (layers 0, 15, 31; ranges are min-max over captures): fused vs vLLM ranges do not overlap at batch 1 (vLLM 6-7% faster: fused 195.5-198.1 us, vLLM 182.7-185.1 us), overlap at batch 2 on layers 0 and 15 (tie), and do not overlap at batch 4, 8, 16 on all three layers with ours faster (2-6% at batch 4, 2-4% at 8 and 16). Capture-to-capture spread is under 0.5% for every path, so these margins are beyond measurement noise on this GPU. Ours is bitwise exact; vLLM's relative L2 error is 2.1e-3 to 3.3e-3.

**End-to-end matrix, 5 independent processes** (fresh model load and graph capture each) x 3 timed generations, 64 new tokens. Each cell: median over processes (min-max). Speedups are the median (min-max) of per-process ratios. "End-to-end time" includes prefill.

15 files
| prompt | batch | stock TPOT ms | stock+graph TPOT ms | ours TPOT ms | TPOT speedup vs stock | vs stock+graph | end-to-end time speedup vs stock | vs stock+graph | tokens equal to stock |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 32.23 (31.98-33.65) | 14.61 (14.61-14.62) | 10.43 (10.42-10.43) | 3.09 (3.07-3.23)x | 1.40 (1.40-1.40)x | 2.96 (2.94-3.10)x | 1.38 (1.38-1.38)x | 5/5 |
| 128 | 2 | 32.81 (32.16-33.41) | 21.86 (21.86-21.86) | 14.24 (14.24-14.25) | 2.30 (2.26-2.34)x | 1.53 (1.53-1.54)x | 2.24 (2.20-2.28)x | 1.51 (1.51-1.51)x | 5/5 |
| 128 | 4 | 32.62 (31.94-32.75) | 28.07 (28.06-28.07) | 18.11 (18.10-18.11) | 1.80 (1.76-1.81)x | 1.55 (1.55-1.55)x | 1.76 (1.73-1.77)x | 1.52 (1.52-1.52)x | 5/5 |
| 128 | 8 | 38.45 (38.29-38.64) | 35.85 (35.82-35.87) | 22.91 (22.86-22.96) | 1.68 (1.67-1.69)x | 1.57 (1.56-1.57)x | 1.64 (1.64-1.66)x | 1.54 (1.53-1.54)x | 0/5 |
| 128 | 16 | 42.59 (42.35-42.69) | 39.94 (39.89-39.95) | 26.32 (26.32-26.34) | 1.62 (1.61-1.62)x | 1.52 (1.52-1.52)x | 1.57 (1.57-1.58)x | 1.48 (1.48-1.48)x | 0/5 |
| 512 | 1 | 32.13 (31.71-33.33) | 14.19 (14.19-14.20) | 10.81 (10.80-10.83) | 2.97 (2.93-3.08)x | 1.31 (1.31-1.31)x | 2.84 (2.78-2.92)x | 1.29 (1.29-1.29)x | 5/5 |
| 512 | 2 | 32.91 (32.33-33.44) | 22.30 (22.30-22.31) | 14.83 (14.83-14.84) | 2.22 (2.18-2.26)x | 1.50 (1.50-1.50)x | 2.13 (2.09-2.16)x | 1.47 (1.47-1.47)x | 5/5 |
| 512 | 4 | 32.31 (32.03-33.05) | 26.49 (26.48-26.50) | 17.65 (17.64-17.66) | 1.83 (1.82-1.87)x | 1.50 (1.50-1.50)x | 1.75 (1.74-1.79)x | 1.45 (1.45-1.45)x | 5/5 |
| 512 | 8 | 36.21 (36.17-36.45) | 33.60 (33.58-33.61) | 22.53 (22.53-22.54) | 1.61 (1.61-1.62)x | 1.49 (1.49-1.49)x | 1.53 (1.52-1.54)x | 1.43 (1.42-1.43)x | 5/5 |
| 512 | 16 | 41.85 (41.83-42.15) | 40.06 (39.71-40.09) | 27.76 (27.75-27.77) | 1.51 (1.51-1.52)x | 1.44 (1.43-1.44)x | 1.41 (1.41-1.42)x | 1.36 (1.35-1.36)x | 5/5 |
| 2048 | 1 | 32.16 (30.78-32.78) | 15.17 (15.16-15.17) | 11.96 (11.95-11.96) | 2.69 (2.58-2.74)x | 1.27 (1.27-1.27)x | 2.46 (2.36-2.50)x | 1.23 (1.23-1.23)x | 5/5 |
| 2048 | 2 | 32.56 (32.14-32.88) | 24.05 (24.03-24.05) | 16.84 (16.83-16.85) | 1.93 (1.91-1.95)x | 1.43 (1.43-1.43)x | 1.77 (1.75-1.79)x | 1.35 (1.35-1.35)x | 5/5 |
| 2048 | 4 | 33.15 (33.13-33.22) | 30.53 (30.50-30.93) | 21.69 (21.67-21.72) | 1.53 (1.53-1.53)x | 1.41 (1.41-1.43)x | 1.40 (1.40-1.40)x | 1.31 (1.31-1.33)x | 5/5 |
| 2048 | 8 | 44.40 (44.35-44.46) | 41.55 (41.52-41.57) | 30.63 (30.61-30.67) | 1.45 (1.45-1.45)x | 1.36 (1.35-1.36)x | 1.31 (1.31-1.31)x | 1.24 (1.24-1.25)x | 5/5 |

Summary: ours is faster than stock at every point, 1.31-2.96x in end-to-end time (1.45-3.09x in TPOT), and faster than graph-captured stock, 1.23-1.54x end to end (1.27-1.57x TPOT). The process-to-process spread (max/min − 1) of our median TPOT is at most 0.41% (e.g. 10.42-10.43 ms at p128 b1); stock without graphs varies by up to 6.5% between processes. The smallest per-process speedup over stock+graph in the whole matrix is 1.23x, so every win is far outside the run-to-run spread. TTFT is unchanged from stock (prefill is stock): within 1.8% of stock-default at every point.

Tokens. Ours produced exactly the stock-default tokens in every process at 12 of 14 points. At prompt 128, batch 8 and 16 the stock static-cache reference differs from stock-default for stock+graph as well (0/5 for both), the known BF16 reference nondeterminism of section 90; the replay gate (256/256 at batch 8 and 16) is the evidence there.

Caveats. One H200 node (gh122); 64 output tokens; greedy decoding; batch at most 16 here (32-128 in section 96); vLLM compared per layer only (its full engine was not run end to end, because its scheduler, paged attention and kernels differ in ways that would not isolate the MoE kernel).

## 100. Ablation: what each design step contributes (H200)

Job 26366176 (`run_ablation.sbatch`, H200 gh133, 23m51s, COMPLETED 0:0, no tracebacks; `results/ablation_26366176/`). Each idea is added one at a time at four representative points, prompt 128 batch 1/4/16 and prompt 512 batch 8, 64 new tokens, 3 independent processes x 3 timed generations. Stages 1-6 run in one process per repeat. Stage 7 differs from 6 only in the fused launch configs, which are read from the environment, so it runs in a second process right after, on the same GPU in the same job. Its speedup vs stock is therefore across processes, and its token column has no stock reference. Tables from `analyze_e2e.py ablation` (`results/ablation_26366176/ablation.md`); figure `results/plots/ablation_h200.png`. Cells: median over processes (min-max); "step change" is the TPOT change from the previous stage.

Stages: 1 stock Transformers, eager (grouped_mm experts); 2 + CUDA-graph decode (stock-grouped_mm+graph); 3 + Triton grouped experts for every call, prefill included (`triton@grouped+graph`); 4 + stock prefill, Triton for decode only (`hybrid@grouped+graph`); 5 + small-batch kernels (`hybrid@adaptive-mix/16+graph`: small-tc for 1-2 rows, expert-grouped small-M for 3-16); 6 + fused SwiGLU/combine kernel with untuned launch configs (`hybrid@adaptive-mix-fused/16+graph`); 7 + tuned launch configs (section 94; final system).

**Prompt 128, batch 1**

| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 34.158 (33.685-34.295) | - | 2.195 (2.171-2.205) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 14.636 (14.633-14.639) | -57.2% | 0.965 (0.965-0.966) | 2.33x | 3/3 |
| + Triton grouped experts (prefill too) | 3 | 18.170 (18.144-18.175) | +24.1% | 1.193 (1.191-1.194) | 1.88x | 3/3 |
| + stock prefill (hybrid) | 3 | 18.145 (18.141-18.148) | -0.1% | 1.186 (1.186-1.187) | 1.88x | 3/3 |
| + small-batch kernels | 3 | 10.426 (10.424-10.427) | -42.5% | 0.700 (0.700-0.700) | 3.28x | 3/3 |
| + fused SwiGLU/combine (untuned) | 3 | 10.425 (10.423-10.425) | -0.0% | 0.700 (0.700-0.700) | 3.28x | 3/3 |
| + launch tuning (final) | 3 | 10.427 (10.422-10.428) | +0.0% | 0.700 (0.700-0.700) | 3.28x | n/a (separate process) |

**Prompt 128, batch 4**

| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 33.813 (33.667-33.829) | - | 2.188 (2.179-2.189) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 28.077 (28.072-28.080) | -17.0% | 1.827 (1.827-1.827) | 1.20x | 3/3 |
| + Triton grouped experts (prefill too) | 3 | 23.525 (23.516-23.527) | -16.2% | 1.556 (1.556-1.556) | 1.44x | 3/3 |
| + stock prefill (hybrid) | 3 | 23.502 (23.494-23.503) | -0.1% | 1.539 (1.538-1.539) | 1.44x | 3/3 |
| + small-batch kernels | 3 | 19.340 (19.335-19.341) | -17.7% | 1.276 (1.276-1.277) | 1.75x | 3/3 |
| + fused SwiGLU/combine (untuned) | 3 | 18.843 (18.830-18.848) | -2.6% | 1.245 (1.245-1.245) | 1.79x | 3/3 |
| + launch tuning (final) | 3 | 18.099 (18.098-18.103) | -3.9% | 1.199 (1.198-1.199) | 1.87x | n/a (separate process) |

**Prompt 128, batch 16**

| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 42.554 (42.176-42.555) | - | 2.802 (2.777-2.802) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 39.972 (39.963-39.981) | -6.1% | 2.639 (2.638-2.639) | 1.06x | 0/3 |
| + Triton grouped experts (prefill too) | 3 | 30.591 (30.555-30.606) | -23.5% | 2.163 (2.163-2.163) | 1.39x | 0/3 |
| + stock prefill (hybrid) | 3 | 30.585 (30.559-30.590) | -0.0% | 2.047 (2.047-2.047) | 1.39x | 0/3 |
| + small-batch kernels | 3 | 27.586 (27.566-27.595) | -9.8% | 1.859 (1.857-1.860) | 1.54x | 0/3 |
| + fused SwiGLU/combine (untuned) | 3 | 26.749 (26.733-26.753) | -3.0% | 1.805 (1.805-1.807) | 1.59x | 0/3 |
| + launch tuning (final) | 3 | 26.288 (26.283-26.304) | -1.7% | 1.777 (1.776-1.778) | 1.62x | n/a (separate process) |

**Prompt 512, batch 8**

| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 36.653 (36.385-36.657) | - | 2.532 (2.511-2.534) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 33.645 (33.638-33.653) | -8.2% | 2.340 (2.340-2.341) | 1.09x | 3/3 |
| + Triton grouped experts (prefill too) | 3 | 27.582 (27.579-27.617) | -18.0% | 2.211 (2.205-2.211) | 1.33x | 3/3 |
| + stock prefill (hybrid) | 3 | 27.554 (27.551-27.561) | -0.1% | 1.958 (1.957-1.959) | 1.33x | 3/3 |
| + small-batch kernels | 3 | 23.807 (23.802-23.817) | -13.6% | 1.721 (1.720-1.722) | 1.54x | 3/3 |
| + fused SwiGLU/combine (untuned) | 3 | 23.153 (23.122-23.158) | -2.7% | 1.680 (1.678-1.680) | 1.58x | 3/3 |
| + launch tuning (final) | 3 | 22.511 (22.511-22.521) | -2.8% | 1.639 (1.639-1.640) | 1.63x | n/a (separate process) |

What each step does:

- **CUDA graphs (stage 2)** give the largest single gain at batch 1 (TPOT −57.2%). The gain shrinks with batch size (−17.0% at batch 4, −6.1% at 16, −8.2% at p512 b8), because launch overhead matters less as each step does more work.
- **Triton grouped experts (stage 3)** help from batch 4 up (−16.2% to −23.5% TPOT). At batch 1 they are slower than stock+graph (+24.1%), because a grouped GEMM tile pads one row to a full tile; this is the reason the small-batch kernels exist.
- **Stock prefill (stage 4)** leaves TPOT unchanged (−0.1% to 0.0%) but restores TTFT. Triton prefill vs stock prefill, median TTFT: 48.1 vs 43.1 ms (p128 b1), 73.7 vs 58.2 ms (p128 b4), 236.5 vs 120.3 ms (p128 b16), 471.4 vs 221.7 ms (p512 b8), 1.12-2.13x slower with Triton prefill. That is consistent with section 98 (the best Triton prefill tiling reaches 0.92-0.96x of stock; these runs use the default decode tiles). End-to-end time falls accordingly, e.g. 2.211 to 1.958 s at p512 b8.
- **Small-batch kernels (stage 5)** are the largest kernel-side step at every point: −42.5% at batch 1, −17.7% at 4, −9.8% at 16 and −13.6% at p512 b8.
- **Fusion (stage 6)** saves 2.6-3.0% at batch 4-16. At batch 1 it changes nothing (−0.0%), because 1-2 rows use small-tc, not the fused kernel.
- **Launch tuning (stage 7)** saves a further 1.7-3.9% at batch 4-16, and +0.0% at batch 1, again because batch 1 does not use the fused kernel.

Total, stage 1 to 7 (TPOT): 3.28x at p128 b1, 1.87x at b4, 1.62x at b16, 1.63x at p512 b8. These agree with the error-bar matrix of section 99 (3.09x, 1.80x, 1.62x, 1.61x) within 7%. The batch-1 difference comes from stock's process-to-process spread at batch 1 (section 99: up to 6.5%).

Tokens. Stages 2-6 match stock-default exactly at p128 b1, b4 and p512 b8 in every process. At p128 b16 every stage, stock+graph included, differs from the stock reference (0/3), the known batch-16 reference nondeterminism (sections 90, 99).

Caveats. Stage 3 uses the default grouped tiles for prefill (not the best tiles of section 98). The decode grouped tiles come from section 89. One GPU; 64 new tokens.

## 101. Energy per generated token (H200)

Job 26365859 (`run_energy.sbatch`, H200 gh130, 27m20s, COMPLETED 0:0, no tracebacks; `results/energy_26365859/`). It ran after the timing jobs, on its own GPU. Method (`mixtral_cuda_graph_decode_benchmark.py --energy`): `nvidia-smi --query-gpu=power.draw.instant -lms=20` samples GPU board power every 20 ms in a background reader with host timestamps. For each timed generation, the decode window (after TTFT) is trimmed by 10% at each end to stay in steady state. Decode energy = mean power over the window x decode time, divided by the number of generated decode tokens (batch x 255). This gives 108-339 power samples per run. The setup is 256 new tokens, 3 independent processes x 3 generations, at p128 b1/4/16 and p512 b8. Idle GPU power before the model loads is 119.5-121.3 W (6 readings). Power is whole-board GPU power, so it includes idle and memory power and excludes CPU and host. Table from `analyze_e2e.py energy` (`results/energy_26365859/energy.md`); figure `results/plots/energy_h200.png`. Cells: median over processes (min-max). Ratios are medians of per-process ratios (lower is better).

| prompt | batch | impl | n | decode J/token median (min-max) | mean W | TPOT ms | J/token vs stock | vs stock+graph | tokens match stock |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | stock | 3 | 8.8574 (8.8255-9.0677) | 275.1 (267.9-275.2) | 32.527 (32.180-33.942) | - | - | 3/3 |
| 128 | 1 | stock+graph | 3 | 6.7183 (6.7122-6.7270) | 454.1 (453.7-454.6) | 14.796 (14.796-14.796) | 0.76 (0.74-0.76)x | - | 0/3 |
| 128 | 1 | ours | 3 | 4.8310 (4.8140-4.8316) | 454.7 (453.4-454.8) | 10.624 (10.617-10.624) | 0.55 (0.53-0.55)x | 0.72 (0.72-0.72)x | 1/3 |
| 128 | 4 | stock | 3 | 4.1631 (4.1311-4.1646) | 513.1 (505.1-513.5) | 32.427 (32.408-33.015) | - | - | 3/3 |
| 128 | 4 | stock+graph | 3 | 4.0481 (4.0428-4.0648) | 549.4 (548.9-550.9) | 29.480 (29.474-29.535) | 0.98 (0.97-0.98)x | - | 0/3 |
| 128 | 4 | ours | 3 | 2.7681 (2.7631-2.7933) | 578.3 (576.5-582.2) | 19.152 (19.145-19.171) | 0.67 (0.66-0.67)x | 0.68 (0.68-0.69)x | 0/3 |
| 128 | 16 | stock | 3 | 1.5929 (1.5863-1.5948) | 559.6 (558.9-563.2) | 45.363 (45.326-45.598) | - | - | 3/3 |
| 128 | 16 | stock+graph | 3 | 1.5775 (1.5661-1.5823) | 586.9 (581.5-588.6) | 43.010 (42.997-43.049) | 0.99 (0.99-0.99)x | - | 0/3 |
| 128 | 16 | ours | 3 | 1.1151 (1.1092-1.1156) | 614.6 (611.8-614.8) | 29.016 (29.008-29.041) | 0.70 (0.70-0.70)x | 0.70 (0.70-0.71)x | 0/3 |
| 512 | 8 | stock | 3 | 2.4587 (2.4562-2.4603) | 531.1 (527.8-531.6) | 37.036 (36.967-37.307) | - | - | 3/3 |
| 512 | 8 | stock+graph | 3 | 2.4257 (2.4179-2.4295) | 559.6 (557.7-560.4) | 34.701 (34.695-34.705) | 0.99 (0.98-0.99)x | - | 3/3 |
| 512 | 8 | ours | 3 | 1.7297 (1.7111-1.7400) | 588.6 (582.5-592.5) | 23.506 (23.503-23.512) | 0.70 (0.70-0.71)x | 0.71 (0.71-0.72)x | 3/3 |

Finding:

- **Ours uses 30-45% less GPU energy per generated token than stock** (0.55x at batch 1, 0.67-0.70x at batch 4-16) **and 28-32% less than graph-captured stock** (0.68-0.72x).
- **Ours draws more power while decoding than stock** (455-615 W vs 275-560 W; 700 W limit), but finishes each token 1.6-3.1x sooner, so energy per token falls.
- **CUDA graphs alone give little energy saving at batch 4 and above** (0.98-0.99x of stock), because their speedup there is small (section 100). At batch 1 they save 24%.
- **Energy per token falls with batch size for every implementation** (stock 8.86 J at batch 1 to 1.59 J at batch 16), because the weight traffic is shared across the batch.

Tokens. These are 256-token generations. At p128 the stock static-cache reference diverges from stock-default for stock+graph (0/3 at batch 1, 4, 16) and ours (1/3, 0/3, 0/3); at p512 b8 both match 3/3. This is the long-generation stock variation seen in section 95 (differences first appear after 20-108 generated tokens with 128-token prompts). It is not specific to our kernels, since graph-captured stock shows it too. Exactness evidence remains the route-locked replay.

Idle-subtracted (dynamic) energy. The headline numbers above use total board power, idle included. Dynamic J/token removes each process's idle reading (119.5-121.3 W, measured before the model loads): it equals total J/token x (mean W − idle W) / mean W. Ratios are medians (min-max) of per-process ratios. Computed by script into `results/energy_26365859/energy_dynamic.md`:

| prompt, batch | impl | total J/token | dynamic J/token (total minus idle) | total vs stock | dynamic vs stock |
|---|---|---|---|---|---|
| p128 b1 | stock | 8.857 | 4.954 | - | - |
| p128 b1 | stock+graph | 6.718 | 4.932 | 0.76x (0.74-0.76) | 1.00x (0.99-1.00) |
| p128 b1 | ours | 4.831 | 3.542 | 0.55x (0.53-0.55) | 0.71x (0.71-0.72) |
| p128 b4 | stock | 4.163 | 3.179 | - | - |
| p128 b4 | stock+graph | 4.048 | 3.154 | 0.98x (0.97-0.98) | 1.00x (0.99-1.00) |
| p128 b4 | ours | 2.768 | 2.188 | 0.67x (0.66-0.67) | 0.69x (0.69-0.70) |
| p128 b16 | stock | 1.593 | 1.247 | - | - |
| p128 b16 | stock+graph | 1.578 | 1.251 | 0.99x (0.99-0.99) | 1.00x (1.00-1.00) |
| p128 b16 | ours | 1.115 | 0.896 | 0.70x (0.70-0.70) | 0.71x (0.71-0.72) |
| p512 b8 | stock | 2.459 | 1.897 | - | - |
| p512 b8 | stock+graph | 2.426 | 1.900 | 0.99x (0.98-0.99) | 1.00x (1.00-1.00) |
| p512 b8 | ours | 1.730 | 1.373 | 0.70x (0.70-0.71) | 0.72x (0.71-0.73) |

On dynamic energy, ours uses 28-31% less than stock (0.69-0.72x), and CUDA graphs alone save nothing (1.00x). The total-power saving at batch 1 (0.55x) is larger than the dynamic one (0.71x) because finishing sooner also avoids roughly 120 W of baseline power for the time saved. Subtracting idle power therefore makes the relative saving smaller, not larger. An earlier version of this section said the opposite, which was wrong. Both views are reported: total board power is what the GPU actually draws while serving, and dynamic power isolates the work done by the kernels.

Caveats. Board power from nvidia-smi (20 ms instant readings), not a power meter. Decode phase only (prefill energy not included). One GPU; synthetic prompts. Idle is a single 3 s reading per process, taken before the model loads, with the weights not yet in memory.

## 102. Hybrid row limit 64 -> 128, with a separate prefill limit of 64 (H200)

Question: should MoE calls of 65-128 rows go to our kernels instead of stock? The §96/§97 crossover put the switch to stock between 129 and 256 rows. Sections 85-101 ran with 64 (the §96 end-to-end runs used 128).

Job 26391078 (`run_limit128.sbatch`, 56 min, COMPLETED). Results in `results/limit128_26391078/` and `summary.md` there.
- Gate 1: bitwise check at 1-128 tokens, True.
- Gate 2: route-locked replay 256/256 at batch 1/4/16/64/128 (5/5).
- End to end: ours (`hybrid@adaptive-mix-fused/32+graph`) with limit 64 vs limit 128, 5 processes × 3 repeats, prompt 128. Old = limit 64, new = limit 128:

| prompt | batch | n | TPOT old ms | TPOT new ms | TPOT new/old | TTFT old ms | TTFT new ms | TTFT new/old | total new/old | vs stock TPOT old -> new | tokens match stock (new) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 5 | 10.34 (10.33-10.34) | 10.34 (10.33-10.34) | 1.000 (0.998-1.001) | 43.85 (43.59-44.01) | 47.58 (45.30-50.13) | 1.085 (1.033-1.139) | 1.005 (1.000-1.009) | 3.26x -> 3.21x | 5/5 |
| 128 | 4 | 5 | 17.86 (17.86-17.87) | 17.87 (17.86-17.87) | 1.000 (1.000-1.001) | 58.60 (58.45-58.80) | 58.42 (58.26-58.87) | 0.997 (0.994-1.001) | 1.000 (0.999-1.001) | 1.88x -> 1.85x | 5/5 |
| 128 | 16 | 5 | 25.99 (25.96-26.00) | 26.00 (25.98-26.01) | 1.000 (1.000-1.001) | 119.38 (119.22-119.57) | 118.90 (118.55-119.64) | 0.997 (0.993-1.001) | 1.000 (0.999-1.000) | 1.63x -> 1.63x | 0/5 |
| 128 | 64 | 5 | 39.00 (38.98-39.01) | 39.01 (39.00-39.02) | 1.000 (1.000-1.001) | 412.14 (411.56-412.56) | 412.21 (412.07-413.33) | 1.001 (1.000-1.003) | 1.000 (1.000-1.001) | 1.30x -> 1.30x | 0/5 |
| 128 | 128 | 5 | 57.55 (57.52-57.63) | 52.42 (52.40-52.45) | 0.911 (0.909-0.912) | 835.12 (833.79-835.23) | 844.18 (839.96-848.56) | 1.012 (1.006-1.016) | 0.930 (0.928-0.931) | 1.05x -> 1.16x | 0/5 |

Limit 128 speeds up batch-128 decode by 8.9% (every process 0.909-0.912). But it slows the batch-1, prompt-128 prefill by 8.5% (43.85 → 47.58 ms, per-process range +3% to +14%). That prefill is one 128-row call per layer, which moves from stock to our kernels, and stock is faster for prefill (§98: our best prefill tiling is 0.92-0.96x of stock). So the plain switch fails the pass bar (TTFT must not get worse).

Fix: a separate prefill limit. `make_hybrid_forward` takes `prefill_max_rows` and `batch`. Calls with more than prefill_max_rows rows go to stock unless they are decode calls (rows <= batch: one row per sequence). New flag `--hybrid-prefill-max-rows` (default 64; 0 disables) in `mixtral_cuda_graph_decode_benchmark.py` and `mixtral_decode_quality_check.py`; `mixtral_serving_sim.py` (mixed prefill/decode batches) still uses one limit. Final configuration: limit 128 for decode, 64 for prefill.

Check (worker allocation 26393975, script `15_limit_split`, 3 processes, batch 1 and 128, prompt 128; `results/limit128_26391078/split_26393975/`). L64 / L128 = one limit for both; split = 128 decode / 64 prefill. Old = L64, new = split:

| prompt | batch | n | TPOT old ms | TPOT new ms | TPOT new/old | TTFT old ms | TTFT new ms | TTFT new/old | total new/old | vs stock TPOT old -> new | tokens match stock (new) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 3 | 10.33 (10.33-10.34) | 10.34 (10.33-10.34) | 1.001 (0.999-1.001) | 43.68 (43.59-44.08) | 43.60 (43.41-43.68) | 0.994 (0.991-1.000) | 1.000 (0.998-1.001) | 3.24x -> 3.30x | 3/3 |
| 128 | 128 | 3 | 57.61 (57.61-57.61) | 52.42 (52.41-52.47) | 0.910 (0.910-0.911) | 832.70 (830.69-833.62) | 841.79 (840.55-844.38) | 1.013 (1.009-1.013) | 0.929 (0.928-0.929) | 1.05x -> 1.15x | 0/3 |

Old = L128, new = split:

| prompt | batch | n | TPOT old ms | TPOT new ms | TPOT new/old | TTFT old ms | TTFT new ms | TTFT new/old | total new/old | vs stock TPOT old -> new | tokens match stock (new) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 3 | 10.34 (10.33-10.34) | 10.34 (10.33-10.34) | 1.000 (1.000-1.000) | 49.08 (48.81-49.09) | 43.60 (43.41-43.68) | 0.889 (0.888-0.890) | 0.992 (0.992-0.993) | 3.26x -> 3.30x | 3/3 |
| 128 | 128 | 3 | 52.45 (52.44-52.46) | 52.42 (52.41-52.47) | 0.999 (0.999-1.001) | 843.94 (841.70-844.04) | 841.79 (840.55-844.38) | 0.997 (0.996-1.003) | 0.999 (0.999-1.000) | 1.15x -> 1.15x | 0/3 |

Result: **pass with the split.**
- Batch-1 TTFT is back to the limit-64 value (split/L64 0.994; split/L128 0.889).
- The batch-128 decode gain is kept (split/L64 TPOT 0.910; split/L128 0.999).
- Batch 4/16/64 TPOT and TTFT did not change with the limit (first table, new/old 0.997-1.003).
- One small open point: batch-128 TTFT is 1.2-1.3% higher with limit 128 or split than with limit 64, consistently (split/L64 1.009-1.013 per process). The prefill calls of that run (16384 rows) go to stock in all three settings, so the dispatch itself is not the cause; I have not found what is. Total time at batch 128 is still 7.1% lower (0.929).
- Token match with stock at batch 128 is 0/3 or 0/5 in every setting; stock itself is not repeatable at that batch (§96). Exactness rests on gate 2.

Superseded numbers: §99-§101 (limit 64) are unchanged at batch ≤64, since only batch 128 decode and 65-128-row prefill differ. Section 104 then replaced the 33-128-row kernel; its runs already use limit 128 / prefill 64.

## 103. Decode-step profile: where the time goes, and MoE kernel bandwidth (H200)

Job 26392424 (`run_step_profile.sbatch`, H200, 1m37s, COMPLETED 0:0; an earlier attempt, 26391957, crashed because the script replayed the graph more often than the token buffer allowed; fixed). Script `moe_step_profile.py`; summary `plot_step_profile.py` → `results/profile_26392424/summary.md`; figure `results/plots/step_profile_h200.png`; per-kernel CSV `results/profile_26392424/profile_26392424_kernels.csv`. Prompt 128; stock+graph (stock-grouped_mm + CUDA graph) vs ours (adaptive-mix-fused threshold 32, hybrid limit 128, CUDA graph, tuned fused configs).

Method. (1) Eager attribution: forward hooks open a profiler range around each attention block, norm, MoE block and MoE experts module, and around lm_head. Five eager decode steps are profiled. Each kernel is assigned to the innermost range enclosing its CUDA launch, which gives a kernel-name → category table. (2) The decode step is captured as a CUDA graph; 10 replays are traced and each kernel name gets its eager category (every graph kernel name was seen in eager mode; 0.0 us unclassified). (3) The step time is measured separately with CUDA events over 50 untraced replays. Tracing inside graphs inflates kernel durations a little: the traced kernel sum exceeds the untraced step by up to 3.6%. So the shares below are fractions of the traced kernel sum, scaled to the untraced step time. (4) MoE bandwidth = expert weights that must be read per step (32 layers × active experts per layer × 352.3 MB, with active experts measured from the routing of the profiled steps: 2.00, 4.67, 6.54, 7.25 at batch 1/4/16/64) ÷ MoE expert time.

| batch | impl | step ms | moe experts % | attention % | moe router/other % | norms % | lm_head % | other % | MoE expert ms | MoE GB/s (% of 4.8 TB/s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | stock+graph | 15.00 | 71.9 | 17.9 | 4.2 | 4.7 | 0.4 | 0.9 | 10.79 | 2090 (44%) |
| 1 | ours+graph | 10.49 | 60.0 | 25.5 | 5.9 | 6.7 | 0.6 | 1.2 | 6.30 | 3581 (75%) |
| 4 | stock+graph | 28.46 | 83.0 | 11.1 | 2.2 | 3.0 | 0.2 | 0.5 | 23.62 | 2229 (46%) |
| 4 | ours+graph | 18.36 | 73.7 | 17.2 | 3.4 | 4.7 | 0.3 | 0.7 | 13.54 | 3889 (81%) |
| 16 | stock+graph | 40.84 | 81.8 | 13.1 | 1.6 | 3.0 | 0.2 | 0.4 | 33.40 | 2209 (46%) |
| 16 | ours+graph | 27.06 | 72.4 | 19.8 | 2.4 | 4.6 | 0.2 | 0.5 | 19.60 | 3764 (78%) |
| 64 | stock+graph | 49.23 | 68.0 | 27.5 | 1.4 | 2.7 | 0.1 | 0.3 | 33.46 | 2443 (51%) |
| 64 | ours+graph | 40.99 | 61.6 | 33.0 | 1.7 | 3.2 | 0.2 | 0.4 | 25.26 | 3233 (67%) |

Findings:

- **MoE experts dominate the step even after our kernels.** They take 60-74% of our decode step (stock: 68-83%). Attention is second: 17-33% of our step and growing with batch (13.7 ms of 41.0 ms at batch 64). Router/top-k/combine plus norms are 5-13% together; lm_head and other ops are about 1%.
- **Our MoE kernels reach 75-81% of the 4.8 TB/s HBM peak at batch 1-16** (3581-3889 GB/s), versus 44-46% for stock grouped_mm. That bandwidth gap is the source of the speedup. At batch 64 ours reaches 67% (stock 51%).
- **Where MoE time goes inside our path.** Kernel times from the graph trace, summed over 32 layers:
  - Batch 4 and 16 (fused path): the two fused GEMM kernels account for 99.7% of MoE time (gate+up+SwiGLU 9.23 / 13.20 ms, down+combine 4.71 / 6.68 ms; route sort 0.04 ms).
  - Batch 1 (small-tc path): the GEMM kernel is 5.73 ms (3934 GB/s, 82% of peak). The remaining 0.54 ms (9% of MoE time) is separate SwiGLU, scatter and copy ops that the small-tc path does not fuse.
  - Batch 64 (grouped path): the GEMM kernel is 22.63 ms, and about 2.9 ms (11%) is unfused packing, sort and scatter ops.
- **Headroom (upper bound, not a measurement).** If MoE reached 90% of HBM peak, the step would shorten by about 1.1 ms at batch 1 (10%), 1.4 ms at batch 4 (7%), 2.5 ms at batch 16 (9%) and 6.4 ms at batch 64 (15%). The largest remaining opportunity is batch 33-128 (grouped path: 67% of peak plus 11% unfused overhead), then the unfused small-tc epilogue at batch 1-2. At batch 4-16 the fused kernels are already at 78-81%.

Caveats. One prompt length; one profiling run (no repeats); the batch-64 stock bar uses stock's grouped_mm decode; bandwidth counts only expert weights (activations and the KV cache are ignored), so true achieved bandwidth is slightly higher; 90% of peak is an assumed practical ceiling.

## 104. Fused kernel for 33-128 decode rows (tile-parallel grid, tuned tall tiles) (H200)

Goal (from the §103 profile): at 33-128 rows our decode used the unfused grouped path, at 67% of HBM peak plus about 11% of MoE time in separate sort/pack/scatter ops; vLLM was 1.21-1.35x faster per layer at batch 64-128 (§96). Pass bar: bit-exact, and not slower anywhere.

Change (`moe_fixed_triton_baseline.py`). The fused route-sort → gate+up+SwiGLU → down+combine path (§94) now also serves calls of 33-128 tokens (more than 64 routes, "tall"). These get their own launch settings:
- Tile-parallel grid (`TILE_GRID`). Before, one program per (expert, column tile) looped over all of that expert's row tiles, so tall batches had only 8 × column-tile programs each doing several tiles. Now axis 0 enumerates the row tiles of all experts (found from the per-expert counts inside the kernel), one tile per program. The K loop and dot tile per output element are unchanged, so results stay bit-identical.
- Tuned tall settings: 64-row tiles, gate_up and down configs (BLOCK_N, BLOCK_K, warps, stages) = (64, 64, 4, 3). These are now the code defaults (`FUSED_TALL_DEFAULTS`); calls of up to 32 tokens are unchanged.
- In the final configuration the adaptive threshold goes from 32 to 128: `hybrid@adaptive-mix-fused/128+graph`, so small-tc for 1-2 rows and fused for 3-128 rows. The grouped path is no longer used in decode.

Job: worker allocation 26393975 (scripts `10_fused_tall` and `12_fused_tall_resume`; the first stopped at gate 2 when stock `generate()` ran out of memory at batch 96, see below). Results in `results/fused_tall_26393975/`.

Tuning (`moe_fused_tall_tune.py`, synthetic Mixtral-shaped layer, CUDA graph, summed over 40/48/64/96/128 tokens). Grid × block_m first, then gate_up and down configs for the two best. All 190 candidates that launched were bitwise equal to the unfused grouped-small path (8 did not launch). Best: 3465.0 us, vs 4106.8 us for the grouped path and 4027.3 us for the fused kernel with the short-call settings (−15.6% vs grouped). With 64-row tiles the loop grid was nearly as fast (3471.5 us), so the gain comes mainly from the tall tile and launch configs.

Gates:
1. Bitwise: fused equals grouped-small at tokens 1, 2, 4, 8, 16, 24, 32, 33, 40, 48, 64, 80, 96, 112 and 128: True. Synthetic fused vs grouped speedup at 33-128 tokens: 1.11-1.22x.
2. Route-locked replay on the real model, adaptive-mix-fused threshold 128, prompt 128: 256/256 exact (max abs 0) at batch 32, 48, 64, 96 and 128 (5/5). The first attempt passed 4/5. At batch 96, stock `generate()` OOMed in its batched_mm decode (before our kernel ran), the issue §96 fixed with `--keep-grouped-mm-decode` at batch 128. The rerun used that flag for 96 and 128.

Per layer (`moe_layer_capture_bench.py` + `moe_layer_vllm_bench.py`). "Old path" is execution adaptive-mix threshold 16, i.e. the grouped kernel at these sizes; at batch 32 our deployed path was already the fused kernel, so batch 32 is not a change end to end. vLLM is not bit-exact (as in §96).

| batch | stock us | old path us | new fused us | vLLM us | new vs old (time saved) | stock/new | vLLM time / new time |
|---|---|---|---|---|---|---|---|
| 32 | 927.4-1085.7 | 686.1-753.6 | 560.8-634.7 | 584.6-673.1 | 15.8-18.4% | 1.65-1.73x | 1.04-1.06 |
| 48 | 946.8-1096.4 | 717.5-788.0 | 589.2-666.5 | 579.0-649.6 | 15.4-17.9% | 1.60-1.65x | 0.97-0.98 |
| 64 | 950.7-1111.0 | 720.6-781.0 | 594.3-669.6 | 585.5-653.8 | 14.3-18.0% | 1.60-1.66x | 0.98-1.00 |
| 96 | 970.8-1070.8 | 837.0-887.4 | 659.4-736.7 | 697.2-769.1 | 17.0-21.9% | 1.45-1.48x | 1.04-1.08 |
| 128 | 948.0-1122.5 | 893.9-921.6 | 679.3-757.2 | 607.4-677.4 | 17.8-24.0% | 1.37-1.48x | 0.89-0.97 |

End to end (`mixtral_cuda_graph_decode_benchmark.py`, prompt 128, 64 new tokens, 3 processes × 3 repeats, hybrid limit 128, prefill limit 64). Old = `hybrid@adaptive-mix-fused/32+graph` (grouped for 33-128), new = `/128` (fused for 3-128):

| prompt | batch | n | TPOT old ms | TPOT new ms | TPOT new/old | TTFT old ms | TTFT new ms | TTFT new/old | total new/old | vs stock TPOT old -> new | tokens match stock (new) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 32 | 3 | 30.33 (30.30-30.33) | 30.34 (30.32-30.34) | 1.000 (1.000-1.001) | 216.58 (216.35-216.90) | 216.76 (215.70-218.31) | 1.002 (0.994-1.008) | 1.000 (1.000-1.001) | 1.52x -> 1.52x | 0/3 |
| 128 | 48 | 3 | 36.94 (36.92-36.95) | 32.82 (32.81-32.82) | 0.888 (0.888-0.889) | 313.95 (313.04-314.69) | 314.36 (313.99-315.25) | 1.000 (0.999-1.007) | 0.902 (0.902-0.903) | 1.31x -> 1.48x | 0/3 |
| 128 | 64 | 3 | 39.00 (38.99-39.01) | 35.10 (35.07-35.11) | 0.900 (0.900-0.900) | 412.31 (412.06-413.82) | 414.26 (413.33-414.55) | 1.003 (1.001-1.005) | 0.915 (0.914-0.915) | 1.30x -> 1.44x | 0/3 |
| 128 | 96 | 3 | 46.85 (46.85-46.87) | 42.52 (42.48-42.52) | 0.907 (0.907-0.908) | 624.47 (620.44-626.96) | 620.69 (618.02-621.96) | 0.994 (0.992-0.996) | 0.922 (0.922-0.922) | 1.19x -> 1.32x | 0/3 |
| 128 | 128 | 3 | 52.43 (52.42-52.44) | 48.45 (48.43-48.49) | 0.924 (0.924-0.925) | 844.01 (842.00-844.83) | 837.34 (833.29-838.03) | 0.991 (0.987-0.995) | 0.938 (0.937-0.939) | 1.15x -> 1.25x | 0/3 |

Result: **pass.** Exact at every gate. Decode TPOT is 7.6-11.2% lower at batch 48-128 in every process (new/old 0.888-0.925), and unchanged at batch 32 (1.000, same kernel). Against stock TPOT at batch 48-128 we go from 1.15-1.31x to 1.25-1.48x. TTFT is unchanged (new/old 0.991-1.003: prefill of 4096+ rows goes to stock in both). Per layer we now beat vLLM at batch 32 and 96 (vLLM 4-8% slower). vLLM is 0-3% faster at batch 48-64 and 3-11% faster at batch 128, down from 21-35% in §96. Token match with stock is 0/3 at these batches for the new path as for the old: stock itself is not repeatable there (gate 2 logs, "Stock repeatability: expert IDs same=False"). The bit-exact claim rests on the route-locked replay.

## 105. Fused per-route path for 1-2 decode rows (small-tc-fused) (H200)

Goal (from the §103 profile): at batch 1-2 our decode uses the per-route small-tc GEMM (82% of HBM peak), plus separate SwiGLU, index_add combine and count kernels, about 9% of MoE time. vLLM was faster per layer at batch 1 (§96). Pass bar: bit-exact and faster.

Change (`moe_fixed_triton_baseline.py`):
- New execution `small-tc-fused`, two kernels.
  - `small_tc_gate_up_swiglu_kernel`: the small-tc dot tile and K loop for the gate and up rows of one route, the BF16 rounding of the stored gate_up tensor, and the bf16-silu SwiGLU in the epilogue. It also counts routes per expert.
  - `small_tc_down_combine_kernel`: the small-tc down projection, with the gate-scaled FP32 atomic combine of §94 (two additions onto zero per element, order independent).
- Launches per MoE call go from about a dozen (route index setup, two GEMMs, SwiGLU, gate scaling, zero-fill, index_add, count ops) to 4 (two zero-fills, two kernels).
- New mode `adaptive-all-fused` = adaptive-mix-fused with small-tc-fused for 1-2 rows.
- Tuned launch configs (`moe_small_fused_tune.py`): gate_up (32, 256, 2 warps, 3 stages), down (64, 128, 4, 4). These are the code defaults (`SMALL_TC_FUSED_CONFIGS`).

Job: worker allocation 26393975, script `20_small_fused` (21 min). Results in `results/small_fused_26393975/`.

Gates:
1. Bitwise: for every candidate config, the layer output and expert counts equal execution small-tc over 20 random routings at 1 and at 2 tokens. 139/139 candidates that launched were exact (6 did not launch). Synthetic layer time, CUDA graph: 1 token 196.5 → 172.5 us (−12.2%), 2 tokens 275.1 → 257.2 us (−6.5%). The fused kernels with the small-tc configs were already faster (180.9 / 263.6 us).
2. Route-locked replay on the real model, adaptive-all-fused, prompt 128: 256/256 exact (max abs 0) at batch 1 and 2.

Per layer (real Mixtral layers 0/15/31, prompt 128, median of 5 captures; vLLM not bit-exact):

| batch | layer | stock us | old path (small-tc) us | new (small-tc-fused) us | vLLM us | new vs old (time saved) | stock/new | vLLM time / new time |
|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 348.6 | 193.0 | 169.5 | 180.1 | 12.2% | 2.06x | 1.06 |
| 1 | 15 | 349.9 | 193.8 | 172.1 | 180.2 | 11.2% | 2.03x | 1.05 |
| 1 | 31 | 344.4 | 193.7 | 171.4 | 182.0 | 11.5% | 2.01x | 1.06 |
| 2 | 0 | 491.6 | 273.5 | 255.7 | 273.7 | 6.5% | 1.92x | 1.07 |
| 2 | 15 | 614.7 | 337.1 | 319.1 | 335.5 | 5.3% | 1.93x | 1.05 |
| 2 | 31 | 616.0 | 337.5 | 319.9 | 336.2 | 5.2% | 1.93x | 1.05 |

End to end (3 processes × 3 repeats, 64 new tokens, hybrid limit 128 / prefill 64). Old = `hybrid@adaptive-mix-fused/32+graph`, new = `hybrid@adaptive-all-fused/32+graph`:

| prompt | batch | n | TPOT old ms | TPOT new ms | TPOT new/old | TTFT old ms | TTFT new ms | TTFT new/old | total new/old | vs stock TPOT old -> new | tokens match stock (new) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 3 | 10.34 (10.34-10.34) | 9.64 (9.63-9.64) | 0.933 (0.931-0.933) | 43.02 (43.01-43.52) | 43.17 (43.02-43.51) | 1.000 (1.000-1.004) | 0.937 (0.936-0.937) | 3.26x -> 3.49x | 3/3 |
| 128 | 2 | 3 | 14.09 (14.09-14.09) | 13.56 (13.56-13.56) | 0.963 (0.963-0.963) | 44.21 (43.91-44.39) | 44.03 (43.74-44.18) | 0.996 (0.995-0.996) | 0.964 (0.964-0.965) | 2.40x -> 2.49x | 3/3 |
| 512 | 1 | 3 | 10.73 (10.72-10.73) | 10.00 (9.99-10.01) | 0.933 (0.932-0.933) | 58.66 (58.66-58.99) | 58.61 (58.46-58.63) | 0.997 (0.994-1.000) | 0.938 (0.937-0.938) | 3.09x -> 3.32x | 3/3 |
| 512 | 2 | 3 | 14.70 (14.70-14.71) | 14.20 (14.18-14.21) | 0.966 (0.964-0.966) | 72.47 (72.22-72.51) | 72.27 (72.25-72.65) | 1.001 (0.997-1.002) | 0.968 (0.967-0.968) | 2.28x -> 2.36x | 3/3 |
| 2048 | 1 | 3 | 11.88 (11.88-11.90) | 11.13 (11.11-11.14) | 0.937 (0.934-0.938) | 121.24 (121.13-121.44) | 121.24 (121.12-121.63) | 1.000 (0.998-1.003) | 0.946 (0.943-0.947) | 2.84x -> 3.03x | 3/3 |
| 2048 | 2 | 3 | 16.73 (16.73-16.74) | 16.21 (16.21-16.23) | 0.969 (0.969-0.970) | 219.83 (218.61-220.45) | 220.30 (220.00-221.43) | 1.002 (0.998-1.013) | 0.975 (0.975-0.976) | 2.02x -> 2.08x | 3/3 |

Result: **pass.**
- Exact at both gates.
- Decode TPOT is 6.3-6.7% lower at batch 1 and 3.1-3.7% lower at batch 2, at all three prompt lengths and in every process.
- TTFT unchanged (0.996-1.002 median). Generated tokens match stock in 3/3 processes everywhere.
- Against stock, batch-1 TPOT goes from 3.26x to 3.49x (p128), 3.09x to 3.32x (p512) and 2.84x to 3.03x (p2048).
- Per layer we now beat vLLM at batch 1 (vLLM 5-6% slower) and batch 2 (5-7% slower). In §96 vLLM was faster at batch 1.

## 106. Final configuration, all changes together (H200)

Final: `hybrid@adaptive-all-fused/128+graph`.
- Decode: fused per-route kernels for 1-2 rows (§105), the fused kernel for 3-128 rows with the tall settings (§104), stock above 128 rows.
- Prefill: above 64 rows on stock (§102).
- CUDA-graph decode.
- Tuned launch settings are the code defaults.

Worker allocation 26393975, script `30_final_check` (19 min). Results in `results/final_26393975/`.

Gates:
1. Bitwise, fused vs grouped-small, tokens 1-128: True.
2. Route-locked replay with adaptive-all-fused threshold 128: 256/256 exact at batch 1, 2, 4, 16, 64, 96 and 128 (7/7).

End to end, prompt 128, 64 new tokens, 3 processes × 3 repeats. TPOT is the median over processes (min-max in brackets); ratios are medians of per-process ratios. "§99 config" = `hybrid@adaptive-mix-fused/16+graph`, run here with limit 128 / prefill 64, so it shows the kernel changes of §104-105 only:

| batch | stock ms | stock+graph ms | §99 config ms | final ms | final vs stock | final vs stock+graph | final vs §99 config | TTFT final ms (vs stock) |
|---|---|---|---|---|---|---|---|---|
| 1 | 34.00 (32.78-34.14) | 14.62 (14.62-14.64) | 10.34 (10.34-10.35) | 9.64 (9.63-9.64) | 3.53x | 1.52x | 6.8% less time | 43.16 (1.004) |
| 4 | 33.57 (32.62-33.95) | 28.11 (28.11-28.11) | 17.87 (17.86-17.88) | 17.87 (17.87-17.87) | 1.88x | 1.57x | 0.0% less time | 58.17 (1.004) |
| 16 | 42.61 (42.23-42.69) | 40.07 (40.06-40.07) | 25.99 (25.98-25.99) | 26.00 (25.99-26.00) | 1.64x | 1.54x | 0.0% less time | 118.82 (1.002) |
| 64 | 50.67 (50.35-50.91) | 47.83 (47.81-47.83) | 38.99 (38.99-39.02) | 35.11 (35.11-35.13) | 1.44x | 1.36x | 10.0% less time | 414.37 (1.006) |
| 128 | 60.56 (60.23-60.78) | 57.59 (57.58-57.59) | 52.42 (52.41-52.44) | 48.44 (48.42-48.45) | 1.25x | 1.19x | 7.6% less time | 838.78 (1.008) |

- Exact throughout.
- Final TPOT vs stock: 3.53x at batch 1, 1.88x at batch 4, 1.64x at batch 16, 1.44x at batch 64 and 1.25x at batch 128.
- Vs stock with CUDA graphs: 1.19-1.57x.
- Vs the §99 configuration: 6.8% less decode time at batch 1, 10.0% at batch 64 and 7.6% at batch 128. Batch 4 and 16 are unchanged (same kernels).
- TTFT is within 0.8% of stock at every batch. Batch 64-128 TTFT is 0.6-0.8% above stock (the small batch-128 prefill difference noted in §102).
- Generated tokens match stock in 3/3 processes at batch 1 and 4. At batch 16+ stock itself is not repeatable (§96), and exactness rests on gate 2.

The allocation was released after this run (queue/STOP).

## 107. Final numbers, part 1: end-to-end speed matrix with error bars (H200)

The final configuration (§106, `hybrid@adaptive-all-fused/128+graph`) against stock Transformers (`stock-default`, grouped_mm experts, eager) and stock with CUDA-graph decode (`stock-grouped_mm+graph`). This replaces the §99 table as the report table.

Setup:
- One worker allocation, 26412093, for the whole refresh (§107 onward).
- Gates first, both passed:
  - bitwise fused vs grouped-small at 1-128 tokens: True;
  - route-locked replay of adaptive-all-fused at batch 1, 2, 4, 16, 64, 96 and 128: 256/256 exact at all 7.
- Matrix: 5 independent processes (script `41_matrix`, 78 min); each process runs every implementation 3 times at every point, and its median is one sample. Points: prompts 128, 512, 1024 and 2048 × batch 1, 2, 4, 8, 16 (2048: 1-8), and prompt 128 × batch 32, 64, 96, 128. 64 new tokens, greedy.
- Results in `results/refresh_26412093/` (`errorbars.md`, `ttft_vs_stock.md`); figure `results/plots/refresh_e2e_errorbars_h200.png`. Process 1 also saved every implementation's generated tokens (for the vLLM agreement check).
- Columns: medians over the 5 processes with min-max; speedups are medians (min-max) of per-process ratios.

| prompt | batch | impl | n | TPOT ms median (min-max) | TTFT ms | total s | TPOT speedup vs stock (per-process min-max) | vs stock+graph | tokens match stock |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | stock | 5 | 32.934 (32.513-33.648) | 43.1 (42.9-43.1) | 2.120 (2.091-2.167) | - | - | 5/5 |
| 128 | 1 | stock+graph | 5 | 14.613 (14.611-14.618) | 43.6 (43.3-43.6) | 0.964 (0.964-0.965) | 2.25 (2.22-2.30)x | - | 5/5 |
| 128 | 1 | ours | 5 | 9.733 (9.714-9.736) | 43.4 (43.2-43.6) | 0.656 (0.655-0.657) | 3.38 (3.34-3.46)x | 1.50 (1.50-1.50)x | 5/5 |
| 128 | 2 | stock | 5 | 32.968 (32.734-33.279) | 43.7 (43.6-44.1) | 2.121 (2.106-2.141) | - | - | 5/5 |
| 128 | 2 | stock+graph | 5 | 21.813 (21.813-21.816) | 44.3 (44.1-44.7) | 1.419 (1.418-1.419) | 1.51 (1.50-1.53)x | - | 5/5 |
| 128 | 2 | ours | 5 | 13.690 (13.678-13.714) | 44.4 (43.9-44.7) | 0.906 (0.906-0.908) | 2.41 (2.39-2.43)x | 1.59 (1.59-1.59)x | 5/5 |
| 128 | 4 | stock | 5 | 32.712 (32.393-32.898) | 57.8 (57.5-58.0) | 2.119 (2.099-2.130) | - | - | 5/5 |
| 128 | 4 | stock+graph | 5 | 28.068 (28.061-28.069) | 58.6 (57.6-58.7) | 1.827 (1.825-1.827) | 1.17 (1.15-1.17)x | - | 5/5 |
| 128 | 4 | ours | 5 | 18.100 (18.097-18.108) | 58.6 (57.7-58.7) | 1.199 (1.198-1.200) | 1.81 (1.79-1.82)x | 1.55 (1.55-1.55)x | 5/5 |
| 128 | 8 | stock | 5 | 38.433 (38.133-38.601) | 72.5 (72.3-72.7) | 2.494 (2.475-2.505) | - | - | 5/5 |
| 128 | 8 | stock+graph | 5 | 35.875 (35.849-35.887) | 73.1 (72.3-73.5) | 2.333 (2.332-2.334) | 1.07 (1.06-1.08)x | - | 0/5 |
| 128 | 8 | ours | 5 | 22.920 (22.862-22.945) | 73.1 (72.7-73.3) | 1.516 (1.513-1.519) | 1.68 (1.66-1.69)x | 1.57 (1.56-1.57)x | 0/5 |
| 128 | 16 | stock | 5 | 42.630 (42.358-42.716) | 119.8 (119.7-120.2) | 2.806 (2.788-2.811) | - | - | 5/5 |
| 128 | 16 | stock+graph | 5 | 39.970 (39.942-40.003) | 120.9 (120.3-121.0) | 2.640 (2.637-2.641) | 1.07 (1.06-1.07)x | - | 0/5 |
| 128 | 16 | ours | 5 | 26.307 (26.297-26.326) | 120.3 (120.0-121.7) | 1.778 (1.777-1.779) | 1.62 (1.61-1.62)x | 1.52 (1.52-1.52)x | 0/5 |
| 128 | 32 | stock | 5 | 46.198 (45.956-46.348) | 219.4 (217.6-220.6) | 3.133 (3.114-3.140) | - | - | 5/5 |
| 128 | 32 | stock+graph | 5 | 43.311 (43.302-43.339) | 218.3 (217.7-219.2) | 2.947 (2.945-2.949) | 1.07 (1.06-1.07)x | - | 0/5 |
| 128 | 32 | ours | 5 | 30.635 (30.619-30.636) | 219.9 (219.4-220.5) | 2.150 (2.149-2.151) | 1.51 (1.50-1.51)x | 1.41 (1.41-1.42)x | 0/5 |
| 128 | 64 | stock | 5 | 50.605 (50.262-50.772) | 418.5 (417.2-418.7) | 3.606 (3.585-3.618) | - | - | 5/5 |
| 128 | 64 | stock+graph | 5 | 47.598 (47.529-47.627) | 420.1 (418.6-420.7) | 3.419 (3.413-3.422) | 1.06 (1.06-1.07)x | - | 0/5 |
| 128 | 64 | ours | 5 | 35.605 (35.581-35.633) | 427.1 (425.1-428.3) | 2.670 (2.669-2.671) | 1.42 (1.41-1.43)x | 1.34 (1.33-1.34)x | 0/5 |
| 128 | 96 | stock | 5 | 55.802 (55.493-55.891) | 624.7 (623.8-626.1) | 4.140 (4.117-4.146) | - | - | 5/5 |
| 128 | 96 | stock+graph | 5 | 52.924 (52.872-52.997) | 628.8 (626.6-629.9) | 3.964 (3.959-3.969) | 1.05 (1.05-1.06)x | - | 0/5 |
| 128 | 96 | ours | 5 | 42.754 (42.728-42.782) | 630.3 (628.4-631.7) | 3.324 (3.320-3.327) | 1.31 (1.30-1.31)x | 1.24 (1.24-1.24)x | 0/5 |
| 128 | 128 | stock | 5 | 60.005 (59.774-60.322) | 852.2 (849.6-855.1) | 4.631 (4.618-4.652) | - | - | 5/5 |
| 128 | 128 | stock+graph | 5 | 57.202 (57.085-57.234) | 855.3 (853.2-857.6) | 4.458 (4.447-4.462) | 1.05 (1.05-1.05)x | - | 0/5 |
| 128 | 128 | ours | 5 | 48.561 (48.540-48.605) | 860.0 (856.8-860.8) | 3.917 (3.914-3.922) | 1.24 (1.23-1.24)x | 1.18 (1.18-1.18)x | 0/5 |
| 512 | 1 | stock | 5 | 33.702 (33.046-34.059) | 58.1 (58.0-58.6) | 2.184 (2.145-2.208) | - | - | 5/5 |
| 512 | 1 | stock+graph | 5 | 14.189 (14.185-14.191) | 58.6 (58.4-59.9) | 0.953 (0.952-0.954) | 2.38 (2.33-2.40)x | - | 5/5 |
| 512 | 1 | ours | 5 | 10.100 (10.073-10.104) | 58.6 (58.2-59.3) | 0.695 (0.693-0.696) | 3.34 (3.27-3.37)x | 1.40 (1.40-1.41)x | 5/5 |
| 512 | 2 | stock | 5 | 33.901 (33.372-34.966) | 72.8 (72.6-73.1) | 2.208 (2.175-2.276) | - | - | 5/5 |
| 512 | 2 | stock+graph | 5 | 22.257 (22.253-22.259) | 73.4 (73.2-73.9) | 1.476 (1.475-1.476) | 1.52 (1.50-1.57)x | - | 5/5 |
| 512 | 2 | ours | 5 | 14.297 (14.290-14.322) | 73.4 (73.2-73.8) | 0.974 (0.974-0.975) | 2.37 (2.33-2.45)x | 1.56 (1.55-1.56)x | 5/5 |
| 512 | 4 | stock | 5 | 33.194 (32.944-33.842) | 120.4 (119.9-121.0) | 2.211 (2.194-2.252) | - | - | 5/5 |
| 512 | 4 | stock+graph | 5 | 26.503 (26.497-26.509) | 121.5 (120.7-121.9) | 1.791 (1.790-1.793) | 1.25 (1.24-1.28)x | - | 5/5 |
| 512 | 4 | ours | 5 | 17.640 (17.633-17.642) | 121.1 (120.5-121.8) | 1.233 (1.232-1.233) | 1.88 (1.87-1.92)x | 1.50 (1.50-1.50)x | 5/5 |
| 512 | 8 | stock | 5 | 36.199 (36.188-36.501) | 220.0 (219.5-220.5) | 2.500 (2.500-2.520) | - | - | 5/5 |
| 512 | 8 | stock+graph | 5 | 33.559 (33.545-33.568) | 219.1 (218.5-219.8) | 2.334 (2.333-2.334) | 1.08 (1.08-1.09)x | - | 5/5 |
| 512 | 8 | ours | 5 | 22.514 (22.498-22.532) | 220.2 (219.1-220.7) | 1.639 (1.638-1.639) | 1.61 (1.61-1.62)x | 1.49 (1.49-1.49)x | 5/5 |
| 512 | 16 | stock | 5 | 42.127 (41.992-42.294) | 419.8 (419.7-420.8) | 3.074 (3.066-3.084) | - | - | 5/5 |
| 512 | 16 | stock+graph | 5 | 39.975 (39.663-40.001) | 423.0 (422.2-423.9) | 2.940 (2.920-2.944) | 1.06 (1.05-1.06)x | - | 5/5 |
| 512 | 16 | ours | 5 | 27.741 (27.705-27.752) | 421.7 (421.2-422.9) | 2.169 (2.167-2.170) | 1.52 (1.52-1.52)x | 1.44 (1.43-1.44)x | 5/5 |
| 1024 | 1 | stock | 5 | 33.304 (33.096-34.585) | 73.1 (73.0-73.2) | 2.171 (2.158-2.255) | - | - | 5/5 |
| 1024 | 1 | stock+graph | 5 | 14.425 (14.420-15.194) | 73.5 (73.4-73.9) | 0.982 (0.982-1.030) | 2.31 (2.18-2.40)x | - | 5/5 |
| 1024 | 1 | ours | 5 | 10.533 (10.509-10.580) | 73.4 (73.2-74.0) | 0.737 (0.735-0.740) | 3.16 (3.14-3.28)x | 1.37 (1.37-1.44)x | 5/5 |
| 1024 | 2 | stock | 5 | 33.508 (33.102-34.909) | 120.5 (119.7-120.9) | 2.231 (2.207-2.320) | - | - | 5/5 |
| 1024 | 2 | stock+graph | 5 | 22.810 (22.629-22.815) | 121.2 (120.7-122.3) | 1.558 (1.546-1.560) | 1.48 (1.45-1.53)x | - | 5/5 |
| 1024 | 2 | ours | 5 | 14.951 (14.929-14.962) | 121.1 (120.8-121.9) | 1.063 (1.062-1.064) | 2.24 (2.21-2.33)x | 1.53 (1.52-1.53)x | 5/5 |
| 1024 | 4 | stock | 5 | 33.130 (32.892-34.072) | 219.2 (219.0-220.8) | 2.306 (2.293-2.367) | - | - | 5/5 |
| 1024 | 4 | stock+graph | 5 | 27.559 (27.526-27.580) | 220.2 (220.1-220.7) | 1.957 (1.955-1.958) | 1.20 (1.19-1.24)x | - | 5/5 |
| 1024 | 4 | ours | 5 | 18.841 (18.823-18.882) | 220.6 (220.5-221.3) | 1.408 (1.407-1.410) | 1.76 (1.75-1.81)x | 1.46 (1.46-1.46)x | 5/5 |
| 1024 | 8 | stock | 5 | 39.047 (38.751-39.185) | 421.7 (421.2-421.9) | 2.882 (2.863-2.890) | - | - | 5/5 |
| 1024 | 8 | stock+graph | 5 | 36.119 (35.929-36.216) | 424.4 (421.8-425.8) | 2.700 (2.687-2.707) | 1.08 (1.07-1.09)x | - | 5/5 |
| 1024 | 8 | ours | 5 | 25.127 (25.099-25.148) | 422.7 (422.1-424.6) | 2.006 (2.005-2.009) | 1.55 (1.54-1.56)x | 1.44 (1.43-1.44)x | 5/5 |
| 1024 | 16 | stock | 5 | 47.774 (47.498-47.958) | 856.5 (856.0-857.5) | 3.869 (3.846-3.879) | - | - | 5/5 |
| 1024 | 16 | stock+graph | 5 | 45.243 (45.224-45.336) | 859.2 (853.4-860.3) | 3.708 (3.700-3.708) | 1.06 (1.05-1.06)x | - | 5/5 |
| 1024 | 16 | ours | 5 | 33.171 (33.165-33.192) | 861.0 (857.3-864.9) | 2.951 (2.948-2.954) | 1.44 (1.43-1.45)x | 1.36 (1.36-1.37)x | 5/5 |
| 2048 | 1 | stock | 5 | 33.763 (32.898-34.612) | 121.8 (121.4-122.8) | 2.250 (2.194-2.302) | - | - | 5/5 |
| 2048 | 1 | stock+graph | 5 | 15.103 (15.101-15.119) | 122.9 (122.1-123.4) | 1.075 (1.074-1.076) | 2.23 (2.18-2.29)x | - | 5/5 |
| 2048 | 1 | ours | 5 | 11.205 (11.202-11.209) | 122.9 (122.1-122.9) | 0.829 (0.829-0.829) | 3.01 (2.94-3.09)x | 1.35 (1.35-1.35)x | 5/5 |
| 2048 | 2 | stock | 5 | 33.835 (32.760-34.241) | 221.8 (221.7-223.7) | 2.354 (2.286-2.378) | - | - | 5/5 |
| 2048 | 2 | stock+graph | 5 | 23.949 (23.935-23.971) | 222.6 (221.8-224.0) | 1.731 (1.730-1.734) | 1.41 (1.37-1.43)x | - | 5/5 |
| 2048 | 2 | ours | 5 | 16.273 (16.267-16.295) | 222.7 (222.0-224.1) | 1.248 (1.247-1.251) | 2.08 (2.01-2.10)x | 1.47 (1.47-1.47)x | 5/5 |
| 2048 | 4 | stock | 5 | 33.313 (32.895-33.980) | 425.3 (423.6-425.6) | 2.525 (2.497-2.566) | - | - | 5/5 |
| 2048 | 4 | stock+graph | 5 | 30.862 (30.462-30.874) | 427.4 (426.1-428.8) | 2.372 (2.345-2.374) | 1.08 (1.07-1.10)x | - | 5/5 |
| 2048 | 4 | ours | 5 | 21.712 (21.702-21.721) | 426.5 (424.3-427.0) | 1.794 (1.793-1.795) | 1.53 (1.52-1.56)x | 1.42 (1.40-1.42)x | 5/5 |
| 2048 | 8 | stock | 5 | 44.074 (44.052-44.405) | 865.1 (863.8-866.1) | 3.641 (3.639-3.663) | - | - | 5/5 |
| 2048 | 8 | stock+graph | 5 | 41.553 (41.529-41.564) | 867.4 (859.8-870.0) | 3.485 (3.478-3.487) | 1.06 (1.06-1.07)x | - | 5/5 |
| 2048 | 8 | ours | 5 | 30.619 (30.597-30.641) | 869.3 (866.8-873.1) | 2.797 (2.796-2.801) | 1.44 (1.44-1.45)x | 1.36 (1.36-1.36)x | 5/5 |
Saved results/plots/refresh_e2e_errorbars_h200.png

Findings:
- Ours is faster than stock at every point: 1.24x (p128 b128) to 3.38x (p128 b1). It is faster than stock with CUDA graphs at every point too: 1.18x to 1.59x.
- Per-process spread of our TPOT is at most 0.5%. Stock's spread at batch 1-4 is up to 4% (eager launches); the ratios use matched processes.
- Speedup falls with batch size (3.4x → 1.2x at prompt 128) and, more slowly, with prompt length: batch 1 goes 3.38x → 3.34x → 3.16x → 3.01x from prompt 128 to 2048, as stock attention (unchanged) grows.
- TTFT: ours / stock is 1.000-1.021 (medians; `ttft_vs_stock.md`). It is 0.0-1.4% at every point except prompt 128 batch 64 (+2.1%, per-process 1.6-2.4%). Prefill MoE uses stock kernels at these sizes, so the difference likely comes from the dispatch wrapper around prefill; not isolated further.
- Generated tokens match stock in 5/5 processes at every prompt-512/1024/2048 point and at prompt 128 batch 1-4. At prompt 128 batch 8 and above they match in 0/5, for stock+graph as well as for ours: stock itself produces different tokens there depending on the execution path (eager vs CUDA graph; see also §96, §99). Exactness rests on the route-locked replay gate.

## 108. Final numbers, part 2: energy per generated token (H200)

Same allocation, 26412093, script `42_energy` (63 min). Setup:
- 3 independent processes; each runs every implementation 3 times per point.
- 256 new tokens, so decode lasts long enough for the power sampler. Because of this, TPOT here is higher than in §107 at large batch: the KV cache grows over 256 tokens.
- Power sampled with nvidia-smi during decode.
- J/token = mean W × decode time / generated tokens.
- Idle-subtracted J/token = J/token × (1 − idle W / mean W). Idle is the median of 12 readings taken before the model loads: 119.2 W (range 118.3-119.8).
- Points: prompt 128 × batch 1, 2, 4, 16, 64, 128; prompt 512 × batch 8; prompt 1024 × batch 1, 4.
- Files: `results/refresh_26412093/energy.md` and `refresh_energy_*.csv`; figure `results/plots/refresh_energy_h200.png`.

| prompt | batch | impl | n | decode J/token median (min-max) | mean W | TPOT ms | J/token vs stock | vs stock+graph | tokens match stock | idle-subtracted J/token | idle-subtracted vs stock |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | stock | 3 | 8.7481 (8.6615-8.7909) | 265.9 (264.6-269.6) | 33.068 (32.127-33.305) | - | - | 3/3 | 4.8320 (4.8069-4.8493) | - |
| 128 | 1 | stock+graph | 3 | 6.6475 (6.6417-6.6630) | 448.9 (448.6-450.2) | 14.806 (14.800-14.807) | 0.76 (0.76-0.77)x | - | 0/3 | 4.8823 (4.8767-4.8989) | 1.01 (1.01-1.01)x |
| 128 | 1 | ours | 3 | 4.6008 (4.5581-4.6329) | 463.4 (458.8-466.0) | 9.937 (9.931-9.940) | 0.53 (0.52-0.53)x | 0.69 (0.69-0.70)x | 1/3 | 3.4173 (3.3739-3.4478) | 0.71 (0.70-0.71)x |
| 128 | 2 | stock | 3 | 6.0705 (6.0247-6.1061) | 367.0 (362.5-372.7) | 33.084 (32.146-33.657) | - | - | 3/3 | 4.0983 (4.0978-4.0987) | - |
| 128 | 2 | stock+graph | 3 | 5.5347 (5.5248-5.5365) | 482.6 (481.0-485.6) | 22.893 (22.889-22.975) | 0.91 (0.91-0.92)x | - | 0/3 | 4.1676 (4.1644-4.1687) | 1.02 (1.02-1.02)x |
| 128 | 2 | ours | 3 | 3.8277 (3.8131-3.8316) | 546.7 (544.8-547.0) | 14.014 (14.001-14.018) | 0.63 (0.62-0.64)x | 0.69 (0.69-0.69)x | 0/3 | 2.9936 (2.9788-2.9961) | 0.73 (0.73-0.73)x |
| 128 | 4 | stock | 3 | 4.1864 (4.1141-4.2012) | 509.4 (502.3-513.3) | 32.721 (32.290-33.450) | - | - | 3/3 | 3.2042 (3.1514-3.2143) | - |
| 128 | 4 | stock+graph | 3 | 4.0743 (4.0387-4.0921) | 554.0 (550.0-554.3) | 29.418 (29.371-29.508) | 0.98 (0.97-0.98)x | - | 0/3 | 3.1976 (3.1635-3.2121) | 1.00 (1.00-1.00)x |
| 128 | 4 | ours | 3 | 2.7516 (2.7477-2.7838) | 577.6 (575.8-582.2) | 19.118 (19.084-19.121) | 0.66 (0.66-0.67)x | 0.68 (0.67-0.68)x | 0/3 | 2.1837 (2.1789-2.2139) | 0.69 (0.68-0.69)x |
| 128 | 16 | stock | 3 | 1.5918 (1.5886-1.5926) | 559.1 (558.2-559.3) | 45.546 (45.533-45.557) | - | - | 3/3 | 1.2524 (1.2494-1.2531) | - |
| 128 | 16 | stock+graph | 3 | 1.5639 (1.5635-1.5709) | 582.2 (581.9-584.1) | 43.020 (42.988-43.046) | 0.98 (0.98-0.99)x | - | 0/3 | 1.2437 (1.2433-1.2503) | 1.00 (0.99-1.00)x |
| 128 | 16 | ours | 3 | 1.1126 (1.1121-1.1156) | 613.9 (613.2-614.4) | 29.016 (29.008-29.042) | 0.70 (0.70-0.70)x | 0.71 (0.71-0.71)x | 0/3 | 0.8965 (0.8959-0.8992) | 0.72 (0.71-0.72)x |
| 128 | 64 | stock | 3 | 0.5358 (0.5355-0.5365) | 581.1 (579.8-584.4) | 59.084 (58.648-59.143) | - | - | 3/3 | 0.4263 (0.4256-0.4265) | - |
| 128 | 64 | stock+graph | 3 | 0.5310 (0.5299-0.5334) | 606.6 (605.6-609.7) | 56.013 (56.007-56.022) | 0.99 (0.99-0.99)x | - | 0/3 | 0.4267 (0.4256-0.4291) | 1.00 (1.00-1.01)x |
| 128 | 64 | ours | 3 | 0.4496 (0.4464-0.4504) | 655.6 (650.6-656.7) | 43.901 (43.886-43.911) | 0.84 (0.83-0.84)x | 0.85 (0.84-0.85)x | 0/3 | 0.3678 (0.3646-0.3686) | 0.86 (0.85-0.87)x |
| 128 | 128 | stock | 3 | 0.3544 (0.3539-0.3583) | 596.0 (593.7-599.3) | 76.418 (75.989-76.529) | - | - | 3/3 | 0.2832 (0.2831-0.2870) | - |
| 128 | 128 | stock+graph | 3 | 0.3532 (0.3526-0.3536) | 615.1 (614.5-616.3) | 73.440 (73.439-73.459) | 1.00 (0.99-1.00)x | - | 0/3 | 0.2847 (0.2842-0.2852) | 1.00 (0.99-1.01)x |
| 128 | 128 | ours | 3 | 0.3149 (0.3142-0.3156) | 628.0 (626.3-629.1) | 64.207 (64.187-64.218) | 0.89 (0.88-0.89)x | 0.89 (0.89-0.90)x | 0/3 | 0.2551 (0.2544-0.2558) | 0.90 (0.89-0.90)x |
| 512 | 8 | stock | 3 | 2.4494 (2.4441-2.4511) | 525.7 (524.1-529.2) | 37.305 (37.022-37.310) | - | - | 3/3 | 1.8953 (1.8882-1.8976) | - |
| 512 | 8 | stock+graph | 3 | 2.4114 (2.4050-2.4168) | 555.6 (554.4-556.9) | 34.712 (34.706-34.713) | 0.98 (0.98-0.99)x | - | 3/3 | 1.8941 (1.8879-1.8995) | 1.00 (1.00-1.00)x |
| 512 | 8 | ours | 3 | 1.7159 (1.7052-1.7284) | 583.6 (580.2-588.1) | 23.513 (23.512-23.522) | 0.70 (0.70-0.71)x | 0.71 (0.71-0.72)x | 3/3 | 1.3654 (1.3548-1.3780) | 0.72 (0.72-0.73)x |
| 1024 | 1 | stock | 3 | 9.0637 (8.8812-9.1519) | 275.2 (267.7-279.6) | 32.988 (31.584-34.200) | - | - | 3/3 | 5.0952 (5.0771-5.1377) | - |
| 1024 | 1 | stock+graph | 3 | 6.8317 (6.7906-6.9331) | 467.6 (453.5-470.2) | 14.527 (14.524-15.288) | 0.76 (0.75-0.76)x | - | 3/3 | 5.1000 (5.0594-5.1107) | 0.99 (0.99-1.01)x |
| 1024 | 1 | ours | 3 | 4.9700 (4.9546-4.9825) | 465.8 (465.2-468.5) | 10.637 (10.635-10.682) | 0.55 (0.54-0.56)x | 0.73 (0.72-0.73)x | 3/3 | 3.6967 (3.6867-3.7149) | 0.73 (0.72-0.73)x |
| 1024 | 4 | stock | 3 | 3.9228 (3.8954-3.9503) | 476.4 (467.1-500.7) | 32.858 (31.223-33.881) | - | - | 3/3 | 2.9423 (2.9412-2.9681) | - |
| 1024 | 4 | stock+graph | 3 | 3.7736 (3.7571-3.7899) | 537.2 (534.0-538.2) | 28.145 (28.113-28.167) | 0.96 (0.96-0.97)x | - | 3/3 | 2.9363 (2.9184-2.9505) | 0.99 (0.99-1.00)x |
| 1024 | 4 | ours | 3 | 2.7367 (2.7275-2.7385) | 564.7 (563.9-565.4) | 19.363 (19.357-19.397) | 0.70 (0.69-0.70)x | 0.72 (0.72-0.73)x | 3/3 | 2.1597 (2.1510-2.1605) | 0.73 (0.72-0.73)x |
Saved results/plots/refresh_energy_h200.png
Findings:
- Ours uses less energy per token than stock at every point: 0.53-0.70x at batch 1-16, 0.84x at batch 64 and 0.89x at batch 128.
- With idle power subtracted, ours is 0.69-0.73x at batch 1-16, 0.86x at batch 64 and 0.90x at batch 128.
- Ours draws more power than stock (e.g. 463 vs 266 W at p128 b1) because it keeps the GPU busier, but it finishes much sooner, so energy per token falls.
- Stock with CUDA graphs saves total energy only at small batch (0.76x at batch 1), and none once idle power is removed (0.99-1.02x): it shortens the idle-dominated launch gaps rather than the GPU work.
- Token agreement over 256 tokens:
  - Prompts 512 and 1024: ours matches stock in 3/3 processes at every point.
  - Prompt 128: ours matches in 0-1/3, as does stock with CUDA graphs. Stock's own output changes with the execution path at prompt 128 over long generations (as at batch ≥ 8 in §107).
  - Exactness rests on the replay gate (§107).

## 109. Final numbers, part 3: ablation, what each design step adds (H200)

Same allocation, 26412093, script `43_ablation` (41 min). Setup:
- 3 independent processes. Prompt 128 at batch 1, 4, 16, 64 and 128; prompt 512 at batch 8.
- The stages are added one at a time, in the order the work was done.
- The first six stages run without the §94 tuned launch configs ("untuned"). The last three run with them ("tuned").
- At batch 64 and 128 the four untuned middle stages were first left out; they were added by script `45_ablation_big` in the same allocation (3 processes, same untuned setup; files `ablation_untuned_p128bigstages_r*`). In those rows the token column compares with the first Triton stage, which was the reference in that run, not with stock.
- Command shape: `mixtral_cuda_graph_decode_benchmark.py --implementations <stages> --batch-sizes ... --prompt-length ... --new-tokens 64 --repeats 3`.
- Table, figure and files: `results/refresh_26412093/ablation.md`, `results/plots/refresh_ablation_h200.png`, `ablation_*.csv`.

Recovered data:
- In this job, the tuned call at prompt 128 batch 64/128 wrote to the same CSV name as the tuned call at batch 1/4/16 and overwrote it.
- I rebuilt the batch 1/4/16 rows from the job log (each process prints its median TTFT, TPOT and token comparison) with `tools/recover_csv_from_log.py`. They are in `ablation_tuned_p128small_r*_26412093.csv`.
- Check: the same parser, run on the 15 invocations whose CSVs survived, reproduces them to within 1.2e-4 relative (log rounding) with identical token results.
- The script now carries a note on the name clash.

### prompt 128, batch 1
| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 33.284 (32.784-33.745) | - | 2.140 (2.108-2.169) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 14.613 (14.612-14.620) | -56.1% | 0.964 (0.964-0.965) | 2.28x | 3/3 |
| + Triton grouped experts (prefill too) | 3 | 18.197 (18.197-18.207) | +24.5% | 1.195 (1.194-1.196) | 1.83x | 3/3 |
| + stock prefill (hybrid) | 3 | 18.204 (18.199-18.205) | +0.0% | 1.190 (1.190-1.191) | 1.83x | 3/3 |
| + small-batch kernels | 3 | 10.421 (10.413-10.421) | -42.8% | 0.700 (0.700-0.700) | 3.19x | 3/3 |
| + fused SwiGLU/combine (untuned) | 3 | 10.419 (10.417-10.420) | -0.0% | 0.700 (0.699-0.700) | 3.19x | 3/3 |
| + launch tuning (section 99 configuration) | 3 | 10.419 (10.417-10.422) | -0.0% | 0.700 (0.700-0.700) | 3.19x | n/a (separate process) |
| + fused kernel for 33-128 rows (A, s104) | 3 | 10.420 (10.415-10.422) | +0.0% | 0.700 (0.700-0.700) | 3.19x | n/a (separate process) |
| + fused 1-2 row path (B, s105) = final | 3 | 9.730 (9.716-9.737) | -6.6% | 0.657 (0.655-0.657) | 3.42x | n/a (separate process) |

### prompt 128, batch 4
| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 32.756 (32.374-33.117) | - | 2.121 (2.098-2.144) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 28.070 (28.066-28.077) | -14.3% | 1.827 (1.827-1.828) | 1.17x | 3/3 |
| + Triton grouped experts (prefill too) | 3 | 23.544 (23.535-23.545) | -16.1% | 1.557 (1.557-1.558) | 1.39x | 3/3 |
| + stock prefill (hybrid) | 3 | 23.522 (23.511-23.525) | -0.1% | 1.540 (1.539-1.540) | 1.39x | 3/3 |
| + small-batch kernels | 3 | 19.338 (19.338-19.340) | -17.8% | 1.277 (1.276-1.277) | 1.69x | 3/3 |
| + fused SwiGLU/combine (untuned) | 3 | 18.845 (18.839-18.847) | -2.5% | 1.246 (1.246-1.246) | 1.74x | 3/3 |
| + launch tuning (section 99 configuration) | 3 | 18.093 (18.092-18.098) | -4.0% | 1.198 (1.198-1.198) | 1.81x | n/a (separate process) |
| + fused kernel for 33-128 rows (A, s104) | 3 | 18.100 (18.092-18.101) | +0.0% | 1.199 (1.198-1.199) | 1.81x | n/a (separate process) |
| + fused 1-2 row path (B, s105) = final | 3 | 18.096 (18.095-18.100) | -0.0% | 1.199 (1.198-1.199) | 1.81x | n/a (separate process) |

### prompt 128, batch 16
| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 42.504 (42.494-42.504) | - | 2.797 (2.797-2.798) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 39.979 (39.954-39.995) | -5.9% | 2.639 (2.637-2.640) | 1.06x | 0/3 |
| + Triton grouped experts (prefill too) | 3 | 30.619 (30.612-30.630) | -23.4% | 2.163 (2.163-2.165) | 1.39x | 0/3 |
| + stock prefill (hybrid) | 3 | 30.604 (30.584-30.606) | -0.1% | 2.049 (2.048-2.050) | 1.39x | 0/3 |
| + small-batch kernels | 3 | 27.597 (27.594-27.616) | -9.8% | 1.859 (1.858-1.860) | 1.54x | 0/3 |
| + fused SwiGLU/combine (untuned) | 3 | 26.745 (26.743-26.759) | -3.1% | 1.805 (1.805-1.806) | 1.59x | 0/3 |
| + launch tuning (section 99 configuration) | 3 | 26.313 (26.303-26.318) | -1.6% | 1.779 (1.777-1.780) | 1.62x | n/a (separate process) |
| + fused kernel for 33-128 rows (A, s104) | 3 | 26.306 (26.291-26.323) | -0.0% | 1.778 (1.777-1.779) | 1.62x | n/a (separate process) |
| + fused 1-2 row path (B, s105) = final | 3 | 26.295 (26.295-26.297) | -0.0% | 1.778 (1.777-1.778) | 1.62x | n/a (separate process) |

### prompt 128, batch 64
| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 50.466 (50.217-50.496) | - | 3.599 (3.586-3.599) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 47.537 (47.527-47.569) | -5.8% | 3.415 (3.413-3.416) | 1.06x | 0/3 |
| + Triton grouped experts (prefill too) | 3 | 39.465 (39.461-39.469) | -17.0% | 3.430 (3.428-3.432) | 1.28x | 3/3 |
| + stock prefill (hybrid) | 3 | 39.434 (39.407-39.452) | -0.1% | 2.907 (2.907-2.908) | 1.28x | 0/3 |
| + small-batch kernels | 3 | 39.441 (39.418-39.457) | +0.0% | 2.908 (2.906-2.909) | 1.28x | 0/3 |
| + fused SwiGLU/combine (untuned) | 3 | 39.447 (39.419-39.452) | +0.0% | 2.908 (2.904-2.909) | 1.28x | 0/3 |
| + launch tuning (section 99 configuration) | 3 | 39.444 (39.437-39.464) | -0.0% | 2.907 (2.906-2.908) | 1.28x | n/a (separate process) |
| + fused kernel for 33-128 rows (A, s104) | 3 | 35.566 (35.552-35.580) | -9.8% | 2.670 (2.668-2.672) | 1.42x | n/a (separate process) |
| + fused 1-2 row path (B, s105) = final | 3 | 35.569 (35.543-35.579) | +0.0% | 2.667 (2.666-2.668) | 1.42x | n/a (separate process) |

### prompt 128, batch 128
| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 60.116 (59.854-60.252) | - | 4.642 (4.623-4.644) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 57.132 (57.112-57.196) | -5.0% | 4.458 (4.455-4.459) | 1.05x | 0/3 |
| + Triton grouped experts (prefill too) | 3 | 52.342 (52.340-52.404) | -8.4% | 5.180 (5.179-5.181) | 1.15x | 3/3 |
| + stock prefill (hybrid) | 3 | 52.411 (52.349-52.478) | +0.1% | 4.162 (4.158-4.167) | 1.15x | 0/3 |
| + small-batch kernels | 3 | 52.394 (52.362-52.425) | -0.0% | 4.162 (4.160-4.163) | 1.15x | 0/3 |
| + fused SwiGLU/combine (untuned) | 3 | 52.393 (52.368-52.398) | -0.0% | 4.163 (4.161-4.164) | 1.15x | 0/3 |
| + launch tuning (section 99 configuration) | 3 | 52.343 (52.329-52.391) | -0.1% | 4.161 (4.159-4.164) | 1.15x | n/a (separate process) |
| + fused kernel for 33-128 rows (A, s104) | 3 | 48.500 (48.493-48.548) | -7.3% | 3.913 (3.912-3.913) | 1.24x | n/a (separate process) |
| + fused 1-2 row path (B, s105) = final | 3 | 48.520 (48.495-48.521) | +0.0% | 3.914 (3.913-3.915) | 1.24x | n/a (separate process) |

### prompt 512, batch 8
| stage | n | TPOT ms median (min-max) | step change | total s median (min-max) | TPOT speedup vs stock | tokens match stock |
|---|---|---|---|---|---|---|
| stock Transformers (eager) | 3 | 36.376 (36.338-36.699) | - | 2.512 (2.509-2.532) | 1.00x | 3/3 |
| + CUDA-graph decode | 3 | 33.626 (33.608-33.649) | -7.6% | 2.337 (2.336-2.339) | 1.08x | 3/3 |
| + Triton grouped experts (prefill too) | 3 | 27.609 (27.608-27.613) | -17.9% | 2.205 (2.204-2.205) | 1.32x | 3/3 |
| + stock prefill (hybrid) | 3 | 27.584 (27.582-27.595) | -0.1% | 1.958 (1.957-1.958) | 1.32x | 3/3 |
| + small-batch kernels | 3 | 23.798 (23.784-23.815) | -13.7% | 1.719 (1.719-1.721) | 1.53x | 3/3 |
| + fused SwiGLU/combine (untuned) | 3 | 23.141 (23.119-23.148) | -2.8% | 1.678 (1.676-1.679) | 1.57x | 3/3 |
| + launch tuning (section 99 configuration) | 3 | 22.522 (22.511-22.524) | -2.7% | 1.639 (1.637-1.639) | 1.62x | n/a (separate process) |
| + fused kernel for 33-128 rows (A, s104) | 3 | 22.519 (22.517-22.524) | -0.0% | 1.638 (1.638-1.639) | 1.62x | n/a (separate process) |
| + fused 1-2 row path (B, s105) = final | 3 | 22.516 (22.511-22.528) | -0.0% | 1.639 (1.638-1.639) | 1.62x | n/a (separate process) |

Findings (TPOT step changes, medians):
- CUDA-graph decode alone: -56% at batch 1, then only -5 to -14% from batch 4 up. Launch overhead dominates only at batch 1.
- Triton grouped experts (the first kernel): -16 to -23% at batch 4-16 and prompt 512 batch 8. At batch 1 it is +24.5% slower than stock with CUDA graphs.
- Stock prefill (hybrid): no TPOT change. It cuts the total time at longer prompts (prompt 512 batch 8: 2.205 → 1.958 s).
- Small-batch kernels: -43% at batch 1, -18% at batch 4, -10% at batch 16, -14% at prompt 512 batch 8. The largest kernel step.
- Fused SwiGLU/combine: -2.5 to -3.1% at batch 4-16 (none at batch 1). Launch tuning: another -1.6 to -4.0%.
- A (fused kernel for 33-128 rows): -9.8% at batch 64 and -7.3% at batch 128. No change at batch 1-16, as designed.
- B (fused 1-2 row path): -6.6% at batch 1. No change elsewhere, as designed.
- Final vs stock: 3.42x, 1.81x, 1.62x, 1.42x, 1.24x at batch 1, 4, 16, 64, 128; 1.62x at prompt 512 batch 8. These agree with §107 to within 0.04x.
- Batch 64/128 fill-in: the Triton grouped kernel gives the whole step (-17.0% and -8.4%). Stock prefill, the small-batch kernels, fusion and tuning each change TPOT by at most 0.1%, as predicted from the dispatch (above 16 rows all of them run `grouped`). Stock prefill cuts total time (3.430 → 2.907 s and 5.180 → 4.162 s) because Triton prefill of 8-16k rows was slower than stock.
- Every step of our own kernels helps where it is designed to act and leaves the other batch sizes unchanged.
- Tokens: every stage matches stock 3/3 at batch 1, 4 and prompt 512 batch 8. At batch 16 and above, stock with CUDA graphs already differs from stock (0/3), as in §107.

## 110. Final numbers, part 4: per-layer MoE time and energy, stock vs ours vs vLLM (H200)

Same allocation, 26412093, script `44_layer` (42 min). Setup:
- Real MoE layer inputs captured from Mixtral decode at batch 1-128 (layers 0, 15 and 31; 5 captures).
- Each call is replayed through stock Transformers (`grouped_mm`), our §99 kernels (threshold 16), our final kernels (`adaptive-all-fused`, threshold 128) and vLLM 0.35's `fused_experts`, which runs in its own venv on the same saved inputs.
- Time per call is the median over captures. Energy per call is the median of 3 graph-replay measurements.
- Commands: `moe_layer_capture_bench.py --batch-sizes 1,...,128 --threshold 16 --fused-execution adaptive-all-fused --fused-threshold 128 --captures 5 --energy 3`, then `moe_layer_vllm_bench.py --load <capture> --captures 5 --energy 3`.
- Files: `results/refresh_26412093/44_layer_26412093.out` (full tables, including per-capture ranges), `layer_tables_raw.txt`, `layer_summary.md` (made by `tools/summarize_layer_log.py`), and `refresh_layer_energy_26412093.csv`.
- Ranges below are over the three layers.

| batch | stock us (layer 0/15/31) | final us | vLLM us | final vs stock | final vs §99 kernels | vLLM time / final time | final energy / stock | vLLM energy / final |
|---|---|---|---|---|---|---|---|---|
| 1 | 349/349/344 | 173/174/174 | 183/183/185 | 1.97-2.02x | 1.12-1.14x | 1.05-1.06 | 0.63-0.63 | 1.01-1.02 |
| 2 | 491/616/616 | 258/327/324 | 277/342/342 | 1.88-1.91x | 1.05-1.07x | 1.04-1.08 | 0.63-0.67 | 1.06-1.08 |
| 4 | 604/738/738 | 334/408/408 | 342/436/435 | 1.81-1.81x | 1.10-1.11x | 1.02-1.07 | 0.64-0.65 | 1.03-1.07 |
| 8 | 1034/953/856 | 563/564/485 | 578/578/506 | 1.69-1.84x | 1.07-1.09x | 1.03-1.04 | 0.63-0.65 | 1.02-1.03 |
| 16 | 959/988/873 | 566/566/487 | 584/580/506 | 1.69-1.79x | 1.07-1.09x | 1.02-1.04 | 0.64-0.65 | 1.02-1.04 |
| 32 | 1077/945/993 | 650/576/576 | 688/596/596 | 1.64-1.72x | 1.20-1.23x | 1.04-1.06 | 0.64-0.65 | 1.04-1.06 |
| 48 | 1111/965/974 | 700/620/617 | 666/594/594 | 1.56-1.59x | 1.17-1.19x | 0.95-0.96 | 0.68-0.69 | 0.96-0.96 |
| 64 | 1082/1014/955 | 703/621/622 | 668/598/609 | 1.53-1.63x | 1.17-1.22x | 0.95-0.98 | 0.67-0.67 | 0.96-0.98 |
| 96 | 1092/970/969 | 772/687/684 | 790/726/710 | 1.41-1.42x | 1.19-1.27x | 1.02-1.06 | 0.72-0.73 | 1.04-1.06 |
| 128 | 1068/983/942 | 787/706/717 | 698/623/691 | 1.31-1.39x | 1.22-1.33x | 0.88-0.96 | 0.73-0.76 | 0.88-0.97 |

Findings:
- Exactness: the final kernels are bit-exact against stock at all 30 batch × layer points (max abs 0), and equal to our §99 kernels. vLLM is not exact anywhere: relative L2 error 2.1e-3 to 3.3e-3, max abs up to 1.0.
- Final vs stock, per layer call: 1.97-2.02x at batch 1, 1.69-1.91x at batch 2-16, 1.53-1.72x at batch 32-64, 1.31-1.42x at batch 96-128.
- Energy per call: 0.63-0.67x of stock at batch 1-32 and 0.67-0.76x at batch 48-128.
- Final vs vLLM: vLLM takes 1.02-1.08x our time at batch 1-32 and at batch 96, so ours is faster.
  - vLLM is faster at batch 48 and 64 (0.95-0.98) and at batch 128 (0.88-0.96).
  - Energy follows time: vLLM uses 1.01-1.08x our energy where we are faster and 0.88-0.98x where it is faster.
- Gain over our own §99 kernels: 1.05-1.14x at batch 1-16 (B and tuning) and 1.17-1.33x at batch 32-128 (A).
- This agrees with §104-§105: ours is faster at batch 1-32 and 96, and vLLM is faster at 48-64 and 128.

## 111. Final numbers, part 5: serving simulation (H200)

Same allocation, 26412093, script `46_serving` (13 min).

Setup:
- Script: `mixtral_serving_sim.py --hybrid-max-rows 64 --implementations stock-default,stock-grouped_mm+graph,hybrid@adaptive-all-fused/128+graph --rates 0.5,1,2,4 --requests 64`.
- Same trace as §95:
  - 64 Poisson arrivals per rate;
  - prompt mix 128/512/2048 tokens at 50/35/15%;
  - 32-128 output tokens.
- Static batching: up to 16 requests per batch (8 for 2048-token prompts), padded to buckets 1/2/4/8/16. Seed 0.
- Setup time (cache allocation, warm-up, graph capture) is excluded from latencies.
- `--hybrid-max-rows 64` is the serving setting from §95. Batches never exceed 16 requests, so decode calls stay below both 64 and 128 rows, and the dispatch is the same as the 128 limit.
- One process.
- Files: `results/refresh_26412093/refresh_serving_26412093.csv`, `46_serving_26412093.out`, `serving.md`.

| rate req/s | impl | batches (mean size) | throughput tok/s | vs stock | TTFT p50 / p95 ms | TPOT p50 / p95 ms | E2E p50 / p95 s |
|---|---|---|---|---|---|---|---|
| 0.5 | stock | 43 (1.49) | 38.8 | 1.00x | 2539 / 7014 | 32.55 / 33.37 | 5.39 / 9.03 |
| 0.5 | stock+graph | 62 (1.03) | 40.3 | 1.04x | 165 / 2800 | 15.77 / 20.54 | 1.66 / 4.05 |
| 0.5 | ours | 62 (1.03) | 41.0 | 1.06x | 58 / 1516 | 10.13 / 13.49 | 1.01 / 2.60 |
| 1.0 | stock | 21 (3.05) | 65.9 | 1.00x | 5467 / 10912 | 34.44 / 42.63 | 8.59 / 14.11 |
| 1.0 | stock+graph | 31 (2.06) | 71.8 | 1.09x | 3133 / 7028 | 23.73 / 34.00 | 4.88 / 9.02 |
| 1.0 | ours | 48 (1.33) | 77.2 | 1.17x | 1134 / 2688 | 11.24 / 16.80 | 2.18 / 3.91 |
| 2.0 | stock | 11 (5.82) | 111.2 | 1.00x | 5675 / 12181 | 41.61 / 43.39 | 8.05 / 15.57 |
| 2.0 | stock+graph | 13 (4.92) | 114.6 | 1.03x | 3144 / 10864 | 33.72 / 38.70 | 5.95 / 13.05 |
| 2.0 | ours | 22 (2.91) | 130.5 | 1.17x | 1909 / 5461 | 18.27 / 22.99 | 3.17 / 6.95 |
| 4.0 | stock | 9 (7.11) | 138.8 | 1.00x | 8529 / 18343 | 42.93 / 44.59 | 11.20 / 20.92 |
| 4.0 | stock+graph | 9 (7.11) | 153.3 | 1.10x | 7287 / 15941 | 40.06 / 41.48 | 10.19 / 19.33 |
| 4.0 | ours | 10 (6.40) | 190.6 | 1.37x | 5851 / 10439 | 26.34 / 30.84 | 8.22 / 12.47 |

Findings:
- Ours serves the same trace fastest at every rate.
  - Throughput is 1.06x / 1.17x / 1.17x / 1.37x of stock at 0.5 / 1 / 2 / 4 req/s; stock with CUDA graphs reaches 1.04-1.10x.
  - Median end-to-end latency per request is 1.01 / 2.18 / 3.17 / 8.22 s for ours, against 5.39 / 8.59 / 8.05 / 11.20 s for stock. p95 is 2.60-12.47 s against 9.03-20.92 s.
- Faster service also changes the batches the server forms. At 1 req/s ours runs 48 batches of mean size 1.33, against 21 of 3.05 for stock, because requests wait less. Per-request TPOT therefore mixes kernel speed with batch size.
- Tokens: per-request tokens differ from the stock run for 9/19/19/14 of 64 requests (ours) and 8/17/17/17 (stock+graph). Different batch compositions change the numerics of stock attention as well (§95).
- Batch-1 spot check (the first 8 requests run alone through the same server code):
  - stock vs stock+graph: 8/8 identical;
  - ours vs either: 7/8 identical. Request 5 (prompt 128, 94 tokens) first differs at token 73.
  - In §95's spot check, the same request 5 differed at token 73 between stock and stock+graph, and stock against itself differed on 4 of 16 requests (all 128-token prompts).
  - So this is stock's own run-to-run variation on 128-token prompts, not a kernel difference. Kernel exactness rests on the route-locked replay (§107: 256/256 at 7 batch sizes).

## 112. Tuned short-call launch configs are now code defaults (no GPU run)

- The §94 fused launch configs (gate_up 32,256,4,4; down 128,128,4,0) were the code defaults only through `logs/fused_best.env` on the cluster, which is not in the repository. A fresh checkout therefore ran the untuned first guess (64,128,2,4 / 128,128,2,4).
- They are now the defaults in `FUSED_CONFIGS` (`moe_fixed_triton_baseline.py`). The old values are kept as `FUSED_CONFIGS_UNTUNED`. `MOE_FUSED_GATE_UP_CONFIG` / `MOE_FUSED_DOWN_CONFIG` still override them.
- No result changes: every reported run since §94 sourced `fused_best.env`, which holds exactly these values.
- Checked without a GPU (resolution logic run on its own, outside the module):
  - with no environment set, the short-call configs resolve to the §94 values;
  - the tall-call settings (§104, 64,64,4,3) and the 1-2 row configs (§105, `SMALL_TC_FUSED_CONFIGS`) are unchanged;
  - environment overrides still win.
  - The module compiles.
- The ablation scripts (`jobs/run_ablation.sbatch`, `jobs/queue_final/43_ablation.sh`, `45_ablation_big.sh`) used to get the untuned stages by unsetting the variables. That would now give the tuned values, so they set the untuned values explicitly. Job 26412093 ran with the old code, where unsetting gave the untuned values, so §109 is unaffected.
- This idea was also in a teammate's branch `tuned-defaults` (commit 92c7a21). That branch is based on §95 code, so it was re-done here rather than merged.
- Future work, not done: per-expert tile selection for calls above 64 routes, in the same branch (commit d49e3f5, opt-in, never run on a GPU). It uses a 16-row tile for experts with few rows and the tall tile for busy experts. It would need a redesign on top of the §104 tile-parallel grid, new bitwise gates and a rerun of batch 64-128. The expected gain is small, because decode MoE time is set by weight reads, not by padded rows.

## 113. Final numbers, part 6: speed extension (big batches at long prompts, long context, above 128 rows)

Same allocation, 26412093, script `47_matrix_ext` (00:58-02:22 UTC, 84 min). Setup:
- Same method as §107: stock / stock+graph / final, 64 new tokens, 3 independent processes, each running every implementation 3 times.
- Each large prompt × batch point runs in its own process, so an out-of-memory failure stays local.
- Process 1 saved the prompts and tokens to `logs/tokens_26412093/` for the vLLM comparison.
- Files: `results/refresh_26412093/refresh_ext_*.csv`, `47_matrix_ext_26412093.out`, `ext.md`.

| prompt | batch | n | stock TPOT ms | stock+graph | ours | ours vs stock | vs stock+graph | TTFT ours/stock | ours tokens = stock | graph tokens = stock |
|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 192 | 3 | 69.60 | 66.45 | 66.47 | 1.05x | 1.00x | 0.994 | 0/3 | 0/3 |
| 128 | 256 | 3 | 79.13 | 76.18 | 76.22 | 1.04x | 1.00x | 1.001 | 0/3 | 0/3 |
| 512 | 32 | 3 | 52.10 | 49.14 | 39.22 | 1.33x | 1.25x | 1.000 | 3/3 | 3/3 |
| 512 | 64 | 3 | 64.53 | 61.64 | 50.43 | 1.28x | 1.22x | 1.005 | 3/3 | 3/3 |
| 512 | 128 | 3 | 90.00 | 87.39 | 80.30 | 1.12x | 1.09x | 1.001 | 3/3 | 3/3 |
| 1024 | 32 | 3 | 62.70 | 60.28 | 49.98 | 1.25x | 1.21x | 1.000 | 3/3 | 3/3 |
| 1024 | 64 | 3 | 85.70 | 83.26 | 71.77 | 1.19x | 1.16x | 1.001 | 3/3 | 3/3 |
| 1024 | 128 | 0 | out of memory in prefill for all three (3/3 processes) | | | | | | | |
| 2048 | 16 | 3 | 58.39 | 55.52 | 43.79 | 1.33x | 1.27x | 0.998 | 3/3 | 3/3 |
| 2048 | 32 | 3 | 83.90 | 81.23 | 71.46 | 1.17x | 1.14x | 1.001 | 3/3 | 3/3 |
| 2048 | 64 | 0 | out of memory in prefill for all three (3/3 processes) | | | | | | | |
| 2048 | 128 | 0 | out of memory in prefill for all three (3/3 processes) | | | | | | | |
| 8192 | 1 | 3 | 32.12 | 20.45 | 15.23 | 2.11x | 1.34x | 1.004 | 3/3 | 3/3 |
| 8192 | 2 | 3 | 34.05 | 31.67 | 24.24 | 1.40x | 1.31x | 1.003 | 3/3 | 3/3 |
| 8192 | 4 | 3 | 48.98 | 46.75 | 37.36 | 1.31x | 1.25x | 0.997 | 3/3 | 3/3 |
| 8192 | 8 | 3 | 75.37 | 72.70 | 61.77 | 1.22x | 1.18x | 1.002 | 3/3 | 3/3 |
| 32768 | 1 | 3 | 38.92 | 36.51 | 31.37 | 1.24x | 1.16x | 1.001 | 3/3 | 3/3 |

Findings:
- Out of memory: prompt 1024 at batch 128, and prompt 2048 at batch 64 and 128.
  - These are 131k-262k prompt tokens in one prefill. All three implementations fail in every process, in stock Transformers' single-shot prefill (it tried to allocate 7-14 GiB with about 4-6 GiB free of 140 GiB).
  - It is a limit of the stock prefill path and the H200's memory, not of our kernels (our prefill at these sizes is stock). Chunked prefill would remove it; not in scope.
  - Measured detail: 120-126 GiB was already allocated by PyTorch when the failing request came (7.00 GiB at 131,072 tokens, 14.00 GiB at 262,144). The model weights are ~87 GiB of the 140 GiB, so the rest is prefill activations. The largest prefill that ran is 65,536 tokens (prompt 1024 × batch 64, prompt 2048 × batch 32). 27 failures in total (3 points × 3 implementations × 3 processes), all with the same error before decode starts. So neither speed nor energy can be measured there for any implementation.
  - Report wording: batch × prompt ≥ 131k tokens exceeds H200 memory in stock Transformers' one-shot prefill, for all implementations; not measured. Future work: chunked prefill (as vLLM does by default).
- Big batches at longer prompts:
  - ours vs stock: 1.12-1.33x;
  - ours vs stock with CUDA graphs: 1.09-1.27x.
  - The gain shrinks as batch and prompt grow (prompt 512: 1.25x / 1.22x / 1.09x vs stock+graph at batch 32 / 64 / 128), because attention, which we do not change, takes a larger share of each step.
- Long context:
  - prompt 8192: 2.11x / 1.40x / 1.31x / 1.22x vs stock at batch 1 / 2 / 4 / 8, and 1.18-1.34x vs stock+graph;
  - prompt 32768 at batch 1: 1.24x vs stock and 1.16x vs stock+graph.
  - Note (found 2026-12-13 from the vLLM run, §117): prompt 32768 + 64 new tokens = 32,832 positions, 64 past Mixtral's 32,768-position limit (`max_position_embeddings`). Stock Transformers does not check this; vLLM refuses it. The timing is valid, but this point is at the context limit, not inside it.
  - The MoE gain holds even when attention dominates.
- Above the hand-over (prompt 128, batch 192 and 256): ours runs stock's MoE in decode, as designed. It equals stock+graph (1.00x, 66.47 vs 66.45 ms and 76.22 vs 76.18 ms), so the dispatch costs nothing measurable.
- TTFT: ours / stock is 0.994-1.006 at every point.
- Tokens: ours matches stock in 3/3 processes at every measured point with prompt ≥ 512, including batch 128 at prompt 512. At prompt 128 batch 192/256 neither ours nor stock+graph matches stock (0/3). There ours runs stock's own MoE, so the difference is stock's execution path (eager vs CUDA graph), as at prompt 128 batch ≥ 8 in §107.

vLLM step (`48_vllm_all`, 02:22-02:53 UTC): failed at engine start in every call.
- Cause: `/home/sa9876` is at its file-count quota (30,009 of 30,000 files). vLLM, FlashInfer and torch.compile write caches under `~/.cache` and `~/.config`, and got "Disk quota exceeded". No vLLM result was produced.
- Fixed in `jobs/queue_final/48_vllm_all.sh`: `HOME`, `XDG_CACHE_HOME`, `XDG_CONFIG_HOME`, `VLLM_CACHE_ROOT`, `TORCHINDUCTOR_CACHE_DIR` and `FLASHINFER_WORKSPACE_BASE` now point to `/scratch/sa9876/moehotspot/`. On the login node (no GPU) the FlashInfer cache, vLLM cache and home directory resolve to `/scratch`.
- Re-queued in the same allocation as `48c_vllm_all_rerun` after the energy extension.

## 114. Final numbers, part 7: energy per token at every speed-table point (H200)

Same allocation, 26412093, script `48b_energy_ext` (02:53-04:22 UTC, 89 min). Same method as §108 (3 processes, 256 new tokens, nvidia-smi power during decode).
- New points: prompt 128 × batch 8, 32, 96; prompt 512 × batch 1, 2, 4, 16; prompt 1024 × batch 2, 8, 16; prompt 2048 × batch 1, 2, 4, 8. No errors.
- Merged with §108 into one table covering all 23 points of §107.
- Idle power is the median of all 24 readings taken before model load: 118.9 W (118.3-119.9). §108's idle-subtracted values used the median of its first 12 readings (119.2 W), so this table supersedes them; the change is at most 0.01x.
- Files: `results/refresh_26412093/energy_all.md`, `refresh_energy_*.csv`, `refresh_energyext_*.csv`, `48b_energy_ext_26412093.out`; figure `results/plots/refresh_energy_all_h200.png`.

| prompt | batch | impl | n | decode J/token median (min-max) | mean W | TPOT ms | J/token vs stock | vs stock+graph | tokens match stock | idle-subtracted J/token | idle-subtracted vs stock |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | stock | 3 | 8.7481 (8.6615-8.7909) | 265.9 (264.6-269.6) | 33.068 (32.127-33.305) | - | - | 3/3 | 4.8416 (4.8168-4.8592) | - |
| 128 | 1 | stock+graph | 3 | 6.6475 (6.6417-6.6630) | 448.9 (448.6-450.2) | 14.806 (14.800-14.807) | 0.76 (0.76-0.77)x | - | 0/3 | 4.8868 (4.8812-4.9033) | 1.01 (1.01-1.01)x |
| 128 | 1 | ours | 3 | 4.6008 (4.5581-4.6329) | 463.4 (458.8-466.0) | 9.937 (9.931-9.940) | 0.53 (0.52-0.53)x | 0.69 (0.69-0.70)x | 1/3 | 3.4203 (3.3769-3.4508) | 0.71 (0.70-0.71)x |
| 128 | 2 | stock | 3 | 6.0705 (6.0247-6.1061) | 367.0 (362.5-372.7) | 33.084 (32.146-33.657) | - | - | 3/3 | 4.1034 (4.1026-4.1037) | - |
| 128 | 2 | stock+graph | 3 | 5.5347 (5.5248-5.5365) | 482.6 (481.0-485.6) | 22.893 (22.889-22.975) | 0.91 (0.91-0.92)x | - | 0/3 | 4.1711 (4.1679-4.1721) | 1.02 (1.02-1.02)x |
| 128 | 2 | ours | 3 | 3.8277 (3.8131-3.8316) | 546.7 (544.8-547.0) | 14.014 (14.001-14.018) | 0.63 (0.62-0.64)x | 0.69 (0.69-0.69)x | 0/3 | 2.9957 (2.9809-2.9982) | 0.73 (0.73-0.73)x |
| 128 | 4 | stock | 3 | 4.1864 (4.1141-4.2012) | 509.4 (502.3-513.3) | 32.721 (32.290-33.450) | - | - | 3/3 | 3.2067 (3.1538-3.2167) | - |
| 128 | 4 | stock+graph | 3 | 4.0743 (4.0387-4.0921) | 554.0 (550.0-554.3) | 29.418 (29.371-29.508) | 0.98 (0.97-0.98)x | - | 0/3 | 3.1998 (3.1657-3.2143) | 1.00 (1.00-1.00)x |
| 128 | 4 | ours | 3 | 2.7516 (2.7477-2.7838) | 577.6 (575.8-582.2) | 19.118 (19.084-19.121) | 0.66 (0.66-0.67)x | 0.68 (0.67-0.68)x | 0/3 | 2.1852 (2.1804-2.2153) | 0.69 (0.68-0.69)x |
| 128 | 8 | stock | 3 | 2.7246 (2.7205-2.7257) | 548.9 (546.7-549.7) | 39.707 (39.592-39.931) | - | - | 3/3 | 2.1329 (2.1320-2.1344) | - |
| 128 | 8 | stock+graph | 3 | 2.6818 (2.6730-2.7018) | 570.0 (566.4-572.0) | 37.761 (37.665-37.789) | 0.98 (0.98-0.99)x | - | 0/3 | 2.1224 (2.1119-2.1402) | 1.00 (0.99-1.00)x |
| 128 | 8 | ours | 3 | 1.8539 (1.8354-1.8605) | 607.4 (599.6-609.2) | 24.430 (24.406-24.474) | 0.68 (0.67-0.68)x | 0.69 (0.69-0.69)x | 0/3 | 1.4910 (1.4714-1.4974) | 0.70 (0.69-0.70)x |
| 128 | 16 | stock | 3 | 1.5918 (1.5886-1.5926) | 559.1 (558.2-559.3) | 45.546 (45.533-45.557) | - | - | 3/3 | 1.2533 (1.2502-1.2540) | - |
| 128 | 16 | stock+graph | 3 | 1.5639 (1.5635-1.5709) | 582.2 (581.9-584.1) | 43.020 (42.988-43.046) | 0.98 (0.98-0.99)x | - | 0/3 | 1.2445 (1.2441-1.2511) | 1.00 (0.99-1.00)x |
| 128 | 16 | ours | 3 | 1.1126 (1.1121-1.1156) | 613.9 (613.2-614.4) | 29.016 (29.008-29.042) | 0.70 (0.70-0.70)x | 0.71 (0.71-0.71)x | 0/3 | 0.8971 (0.8965-0.8997) | 0.72 (0.71-0.72)x |
| 128 | 32 | stock | 3 | 0.9010 (0.8958-0.9011) | 569.3 (562.4-570.7) | 50.649 (50.510-50.961) | - | - | 3/3 | 0.7129 (0.7064-0.7133) | - |
| 128 | 32 | stock+graph | 3 | 0.8872 (0.8850-0.8911) | 592.6 (590.8-596.8) | 47.916 (47.788-47.932) | 0.98 (0.98-0.99)x | - | 0/3 | 0.7092 (0.7069-0.7136) | 0.99 (0.99-1.01)x |
| 128 | 32 | ours | 3 | 0.6670 (0.6660-0.6671) | 618.0 (617.2-618.7) | 34.530 (34.501-34.548) | 0.74 (0.74-0.74)x | 0.75 (0.75-0.75)x | 0/3 | 0.5387 (0.5377-0.5389) | 0.76 (0.75-0.76)x |
| 128 | 64 | stock | 3 | 0.5358 (0.5355-0.5365) | 581.1 (579.8-584.4) | 59.084 (58.648-59.143) | - | - | 3/3 | 0.4266 (0.4259-0.4267) | - |
| 128 | 64 | stock+graph | 3 | 0.5310 (0.5299-0.5334) | 606.6 (605.6-609.7) | 56.013 (56.007-56.022) | 0.99 (0.99-0.99)x | - | 0/3 | 0.4269 (0.4259-0.4294) | 1.00 (1.00-1.01)x |
| 128 | 64 | ours | 3 | 0.4496 (0.4464-0.4504) | 655.6 (650.6-656.7) | 43.901 (43.886-43.911) | 0.84 (0.83-0.84)x | 0.85 (0.84-0.85)x | 0/3 | 0.3680 (0.3648-0.3688) | 0.86 (0.85-0.87)x |
| 128 | 96 | stock | 3 | 0.4162 (0.4158-0.4167) | 588.7 (586.0-590.3) | 67.875 (67.795-68.126) | - | - | 3/3 | 0.3322 (0.3315-0.3328) | - |
| 128 | 96 | stock+graph | 3 | 0.4144 (0.4139-0.4152) | 608.3 (608.1-610.0) | 65.333 (65.330-65.389) | 1.00 (1.00-1.00)x | - | 0/3 | 0.3334 (0.3330-0.3342) | 1.00 (1.00-1.00)x |
| 128 | 96 | ours | 3 | 0.3596 (0.3594-0.3599) | 628.3 (627.6-628.8) | 54.953 (54.947-54.970) | 0.86 (0.86-0.87)x | 0.87 (0.87-0.87)x | 0/3 | 0.2916 (0.2913-0.2918) | 0.88 (0.88-0.88)x |
| 128 | 128 | stock | 3 | 0.3544 (0.3539-0.3583) | 596.0 (593.7-599.3) | 76.418 (75.989-76.529) | - | - | 3/3 | 0.2834 (0.2833-0.2872) | - |
| 128 | 128 | stock+graph | 3 | 0.3532 (0.3526-0.3536) | 615.1 (614.5-616.3) | 73.440 (73.439-73.459) | 1.00 (0.99-1.00)x | - | 0/3 | 0.2849 (0.2844-0.2854) | 1.00 (0.99-1.01)x |
| 128 | 128 | ours | 3 | 0.3149 (0.3142-0.3156) | 628.0 (626.3-629.1) | 64.207 (64.187-64.218) | 0.89 (0.88-0.89)x | 0.89 (0.89-0.90)x | 0/3 | 0.2553 (0.2546-0.2560) | 0.90 (0.89-0.90)x |
| 512 | 1 | stock | 3 | 8.8214 (8.6628-9.1922) | 268.8 (264.5-277.4) | 32.760 (31.233-34.759) | - | - | 3/3 | 4.9492 (4.9199-5.0604) | - |
| 512 | 1 | stock+graph | 3 | 6.6720 (6.6454-6.6957) | 466.3 (464.4-468.1) | 14.308 (14.307-14.310) | 0.76 (0.73-0.77)x | - | 3/3 | 4.9708 (4.9439-4.9950) | 1.00 (0.99-1.01)x |
| 512 | 1 | ours | 3 | 4.7606 (4.7418-4.7664) | 465.3 (463.1-466.0) | 10.236 (10.231-10.236) | 0.54 (0.52-0.55)x | 0.71 (0.71-0.71)x | 3/3 | 3.5442 (3.5244-3.5501) | 0.71 (0.70-0.72)x |
| 512 | 2 | stock | 3 | 6.1185 (6.0049-6.2336) | 382.3 (361.4-383.0) | 31.970 (31.588-34.557) | - | - | 3/3 | 4.1828 (4.1371-4.2189) | - |
| 512 | 2 | stock+graph | 3 | 5.5510 (5.4906-5.5795) | 494.5 (488.9-496.7) | 22.460 (22.459-22.465) | 0.91 (0.90-0.91)x | - | 3/3 | 4.2162 (4.1553-4.2440) | 1.00 (1.00-1.01)x |
| 512 | 2 | ours | 3 | 3.9659 (3.9469-3.9810) | 546.5 (543.6-548.6) | 14.515 (14.507-14.522) | 0.65 (0.64-0.66)x | 0.72 (0.71-0.72)x | 3/3 | 3.1031 (3.0837-3.1183) | 0.74 (0.74-0.75)x |
| 512 | 4 | stock | 3 | 3.7504 (3.6934-3.7942) | 465.9 (446.8-476.9) | 32.119 (30.981-34.021) | - | - | 3/3 | 2.7846 (2.7725-2.7933) | - |
| 512 | 4 | stock+graph | 3 | 3.5840 (3.5659-3.6363) | 531.7 (529.0-539.8) | 26.961 (26.954-26.963) | 0.97 (0.94-0.97)x | - | 3/3 | 2.7826 (2.7644-2.8353) | 1.00 (1.00-1.02)x |
| 512 | 4 | ours | 3 | 2.5312 (2.5210-2.5324) | 559.5 (556.6-559.7) | 18.106 (18.094-18.115) | 0.68 (0.66-0.69)x | 0.70 (0.70-0.71)x | 3/3 | 1.9933 (1.9824-1.9945) | 0.71 (0.71-0.72)x |
| 512 | 8 | stock | 3 | 2.4494 (2.4441-2.4511) | 525.7 (524.1-529.2) | 37.305 (37.022-37.310) | - | - | 3/3 | 1.8967 (1.8896-1.8990) | - |
| 512 | 8 | stock+graph | 3 | 2.4114 (2.4050-2.4168) | 555.6 (554.4-556.9) | 34.712 (34.706-34.713) | 0.98 (0.98-0.99)x | - | 3/3 | 1.8954 (1.8892-1.9008) | 1.00 (1.00-1.00)x |
| 512 | 8 | ours | 3 | 1.7159 (1.7052-1.7284) | 583.6 (580.2-588.1) | 23.513 (23.512-23.522) | 0.70 (0.70-0.71)x | 0.71 (0.71-0.72)x | 3/3 | 1.3663 (1.3557-1.3789) | 0.72 (0.72-0.73)x |
| 512 | 16 | stock | 3 | 1.4953 (1.4934-1.4995) | 542.7 (539.1-545.5) | 43.986 (43.985-44.375) | - | - | 3/3 | 1.1663 (1.1655-1.1727) | - |
| 512 | 16 | stock+graph | 3 | 1.4830 (1.4828-1.4885) | 568.0 (567.6-569.3) | 41.819 (41.794-41.834) | 0.99 (0.99-1.00)x | - | 3/3 | 1.1724 (1.1724-1.1776) | 1.01 (1.00-1.01)x |
| 512 | 16 | ours | 3 | 1.1087 (1.1039-1.1100) | 596.5 (593.6-597.5) | 29.740 (29.740-29.748) | 0.74 (0.74-0.74)x | 0.74 (0.74-0.75)x | 3/3 | 0.8877 (0.8828-0.8891) | 0.76 (0.76-0.76)x |
| 1024 | 1 | stock | 3 | 9.0637 (8.8812-9.1519) | 275.2 (267.7-279.6) | 32.988 (31.584-34.200) | - | - | 3/3 | 5.1047 (5.0874-5.1476) | - |
| 1024 | 1 | stock+graph | 3 | 6.8317 (6.7906-6.9331) | 467.6 (453.5-470.2) | 14.527 (14.524-15.288) | 0.76 (0.75-0.76)x | - | 3/3 | 5.1043 (5.0638-5.1153) | 0.99 (0.99-1.01)x |
| 1024 | 1 | ours | 3 | 4.9700 (4.9546-4.9825) | 465.8 (465.2-468.5) | 10.637 (10.635-10.682) | 0.55 (0.54-0.56)x | 0.73 (0.72-0.73)x | 3/3 | 3.6999 (3.6899-3.7180) | 0.73 (0.72-0.73)x |
| 1024 | 2 | stock | 3 | 6.2720 (6.1499-6.2979) | 392.8 (384.6-399.2) | 31.845 (30.776-32.653) | - | - | 3/3 | 4.3331 (4.3182-4.3915) | - |
| 1024 | 2 | stock+graph | 3 | 5.7332 (5.6901-5.7564) | 498.4 (494.4-500.5) | 23.008 (23.006-23.020) | 0.91 (0.91-0.93)x | - | 3/3 | 4.3656 (4.3215-4.3888) | 1.00 (1.00-1.01)x |
| 1024 | 2 | ours | 3 | 4.1724 (4.1308-4.1815) | 551.5 (545.7-552.7) | 15.132 (15.123-15.141) | 0.66 (0.66-0.68)x | 0.73 (0.73-0.73)x | 3/3 | 3.2729 (3.2307-3.2819) | 0.75 (0.75-0.76)x |
| 1024 | 4 | stock | 3 | 3.9228 (3.8954-3.9503) | 476.4 (467.1-500.7) | 32.858 (31.223-33.881) | - | - | 3/3 | 2.9449 (2.9437-2.9704) | - |
| 1024 | 4 | stock+graph | 3 | 3.7736 (3.7571-3.7899) | 537.2 (534.0-538.2) | 28.145 (28.113-28.167) | 0.96 (0.96-0.97)x | - | 3/3 | 2.9384 (2.9205-2.9526) | 0.99 (0.99-1.00)x |
| 1024 | 4 | ours | 3 | 2.7367 (2.7275-2.7385) | 564.7 (563.9-565.4) | 19.363 (19.357-19.397) | 0.70 (0.69-0.70)x | 0.72 (0.72-0.73)x | 3/3 | 2.1612 (2.1524-2.1619) | 0.73 (0.72-0.73)x |
| 1024 | 8 | stock | 3 | 2.6349 (2.6267-2.6416) | 530.6 (526.2-532.6) | 39.717 (39.714-39.952) | - | - | 3/3 | 2.0445 (2.0332-2.0519) | - |
| 1024 | 8 | stock+graph | 3 | 2.6073 (2.6056-2.6075) | 560.6 (556.8-561.0) | 37.190 (37.178-37.446) | 0.99 (0.99-0.99)x | - | 3/3 | 2.0530 (2.0507-2.0547) | 1.01 (1.00-1.01)x |
| 1024 | 8 | ours | 3 | 1.9075 (1.9018-1.9164) | 584.0 (582.5-587.0) | 26.125 (26.119-26.132) | 0.72 (0.72-0.73)x | 0.73 (0.73-0.73)x | 3/3 | 1.5191 (1.5136-1.5282) | 0.74 (0.74-0.74)x |
| 1024 | 16 | stock | 3 | 1.6904 (1.6851-1.6949) | 549.4 (547.5-552.2) | 49.103 (49.071-49.417) | - | - | 3/3 | 1.3233 (1.3204-1.3299) | - |
| 1024 | 16 | stock+graph | 3 | 1.6804 (1.6783-1.6838) | 572.7 (571.8-573.6) | 46.965 (46.952-46.968) | 0.99 (0.99-1.00)x | - | 3/3 | 1.3316 (1.3293-1.3348) | 1.01 (1.00-1.01)x |
| 1024 | 16 | ours | 3 | 1.3015 (1.2980-1.3051) | 596.2 (594.7-597.5) | 34.924 (34.923-34.930) | 0.77 (0.77-0.77)x | 0.77 (0.77-0.78)x | 3/3 | 1.0420 (1.0385-1.0454) | 0.79 (0.78-0.79)x |
| 2048 | 1 | stock | 3 | 9.3067 (9.1706-9.5195) | 284.6 (278.3-295.9) | 32.897 (31.088-34.012) | - | - | 3/3 | 5.4530 (5.4187-5.4862) | - |
| 2048 | 1 | stock+graph | 3 | 7.2227 (7.2148-7.2474) | 475.1 (474.4-476.7) | 15.203 (15.201-15.206) | 0.78 (0.76-0.79)x | - | 3/3 | 5.4151 (5.4066-5.4398) | 1.00 (0.99-1.00)x |
| 2048 | 1 | ours | 3 | 5.3634 (5.3282-5.3803) | 475.2 (472.0-477.7) | 11.288 (11.263-11.289) | 0.58 (0.56-0.58)x | 0.74 (0.74-0.74)x | 3/3 | 4.0215 (3.9860-4.0412) | 0.74 (0.73-0.75)x |
| 2048 | 2 | stock | 3 | 6.6059 (6.4565-6.6877) | 396.9 (393.3-416.4) | 33.462 (31.145-33.875) | - | - | 3/3 | 4.6268 (4.6131-4.6658) | - |
| 2048 | 2 | stock+graph | 3 | 6.0791 (5.9914-6.0951) | 503.0 (495.6-504.2) | 24.176 (24.164-24.180) | 0.92 (0.91-0.93)x | - | 3/3 | 4.6421 (4.5539-4.6578) | 0.99 (0.99-1.01)x |
| 2048 | 2 | ours | 3 | 4.5501 (4.5248-4.5695) | 552.7 (550.0-554.4) | 16.462 (16.457-16.487) | 0.69 (0.68-0.70)x | 0.75 (0.75-0.76)x | 3/3 | 3.5713 (3.5466-3.5895) | 0.77 (0.77-0.77)x |
| 2048 | 4 | stock | 3 | 4.2250 (4.2157-4.2603) | 498.4 (488.5-503.2) | 34.136 (33.635-34.498) | - | - | 3/3 | 3.2268 (3.1896-3.2439) | - |
| 2048 | 4 | stock+graph | 3 | 4.1970 (4.1707-4.2000) | 538.2 (537.7-541.3) | 31.214 (30.811-31.221) | 0.99 (0.99-1.00)x | - | 3/3 | 3.2690 (3.2545-3.2721) | 1.01 (1.01-1.02)x |
| 2048 | 4 | ours | 3 | 3.1116 (3.1025-3.1152) | 563.7 (561.6-564.1) | 22.088 (22.080-22.099) | 0.73 (0.73-0.74)x | 0.74 (0.74-0.74)x | 3/3 | 2.4552 (2.4456-2.4586) | 0.76 (0.76-0.77)x |
| 2048 | 8 | stock | 3 | 3.0345 (3.0229-3.0460) | 540.4 (538.6-541.4) | 45.020 (44.717-45.063) | - | - | 3/3 | 2.3646 (2.3578-2.3771) | - |
| 2048 | 8 | stock+graph | 3 | 3.0012 (2.9992-3.0048) | 568.3 (568.1-570.3) | 42.255 (42.087-42.314) | 0.99 (0.99-0.99)x | - | 3/3 | 2.3739 (2.3733-2.3759) | 1.00 (1.00-1.01)x |
| 2048 | 8 | ours | 3 | 2.3130 (2.3055-2.3239) | 589.3 (586.8-591.9) | 31.418 (31.412-31.428) | 0.76 (0.76-0.77)x | 0.77 (0.77-0.77)x | 3/3 | 1.8463 (1.8384-1.8570) | 0.78 (0.78-0.78)x |
Saved results/plots/refresh_energy_all_h200.png
Findings:
- Ours uses less energy per generated token than stock at all 23 points:
  - 0.53-0.58x at batch 1;
  - 0.63-0.77x at batch 2-16;
  - 0.74x at batch 32, 0.84x at 64, 0.86x at 96 and 0.89x at 128.
- Against stock with CUDA graphs it is 0.68-0.77x at batch 1-32 and 0.85-0.89x at batch 64-128.
- With idle power removed, ours is 0.69-0.79x of stock at batch 1-32 and 0.86-0.90x at batch 64-128. The saving therefore comes from the decode work itself, not from shorter idle time.
- The saving follows the speedup: it shrinks with batch size and slowly with prompt length (batch 1: 0.53x → 0.54x → 0.55x → 0.58x from prompt 128 to 2048), as in §107.
- Tokens match stock in 3/3 processes at every prompt-512/1024/2048 point. At prompt 128, over 256 tokens, ours matches in 0-1/3 and stock+graph in 0/3, as in §108.

## 115. Plan A diagnosis: where ours loses to vLLM at batch 48-128 (H200, measurement only)

New allocation 26452627 (approved by the owner 2026-12-13), step `50_planA_diag` (04:43-04:51 UTC). Script `moe_planA_diag.py`, no kernel code changed.
- Fresh capture of real decode MoE calls (prompt 128, batch 48/64/96/128, layers 0/15/31) with `moe_layer_capture_bench.py`.
- Each call timed in CUDA graphs (median of 5 captures) for ours (code defaults, `adaptive-all-fused`, hand-over 128) and for vLLM 0.35.0 `fused_experts` (its own venv).
- Kernel breakdown from torch.profiler over 20 eager calls. Bandwidth = active experts × 352.3 MB / graph time; H200 HBM peak taken as 4.8 TB/s.
- Files: `results/planA_26452627/` (`planA_diag_ours/vllm_26452627.json`, `diag.md`, `50_planA_diag_26452627.out`).

| batch | layer | routes per expert | ours us | vLLM us | vLLM/ours | ours % HBM peak | vLLM % | ours route sort us | ours gate_up + down us | vLLM 2 × fused_moe us | ours − vLLM, without the sort | ours exact |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 48 | 0 | 20 17 16 15 10 9 6 3 | 697.6 | 666.9 | 0.956 | 84.2 | 88.1 | 6.1 | 671.0 | 650.0 | +24.6 | True |
| 48 | 15 | 24 17 17 13 12 11 2 0 | 614.7 | 593.8 | 0.966 | 83.6 | 86.5 | 8.0 | 617.5 | 586.4 | +12.9 | True |
| 48 | 31 | 25 21 14 13 12 7 4 0 | 622.1 | 596.2 | 0.959 | 82.6 | 86.2 | 6.7 | 600.1 | 585.0 | +19.1 | True |
| 64 | 0 | 27 22 21 21 13 12 9 3 | 699.3 | 672.1 | 0.961 | 84.0 | 87.4 | 6.7 | 682.0 | 654.7 | +20.5 | True |
| 64 | 15 | 32 25 22 17 16 14 2 0 | 630.4 | 600.7 | 0.953 | 81.5 | 85.5 | 8.1 | 618.6 | 581.6 | +21.6 | True |
| 64 | 31 | 34 29 18 18 14 10 5 0 | 630.4 | 612.2 | 0.971 | 81.5 | 83.9 | 8.0 | 622.1 | 592.8 | +10.1 | True |
| 96 | 0 | 41 34 33 29 19 18 15 3 | 764.8 | 806.7 | 1.055 | 76.8 | 72.8 | 78.6 | 694.7 | 779.6 | -120.5 | True |
| 96 | 15 | 48 39 34 25 24 19 3 0 | 690.1 | 737.8 | 1.069 | 74.5 | 69.6 | 75.5 | 602.6 | 731.2 | -123.3 | True |
| 96 | 31 | 52 44 28 26 19 16 7 0 | 691.1 | 719.5 | 1.041 | 74.3 | 71.4 | 78.3 | 612.1 | 702.6 | -106.8 | True |
| 128 | 0 | 55 46 45 37 25 24 21 3 | 790.8 | 704.2 | 0.890 | 74.3 | 83.4 | 92.8 | 694.0 | 681.7 | -6.1 | True |
| 128 | 15 | 63 51 48 35 33 23 3 0 | 706.8 | 634.2 | 0.897 | 72.7 | 81.0 | 91.1 | 605.3 | 611.4 | -18.5 | True |
| 128 | 31 | 70 60 38 34 23 22 9 0 | 724.4 | 700.3 | 0.967 | 70.9 | 73.4 | 93.7 | 622.7 | 680.2 | -69.6 | True |

Findings:
- Both use 5 launches per call. Ours: route sort, zero-fill, conversion copy, gate_up+SwiGLU, down+combine. vLLM: align, 2 × fused_moe_kernel, act_and_mul, sum. So launch count is not the gap.
- **The route sort is the main loss at batch 96-128.** Our one-program sort compares all route pairs (`fused_route_sort_kernel`, RB × RB). It costs 6-8 us at ≤128 routes (batch ≤ 64), but 75-79 us at batch 96 and 91-94 us at batch 128 (RB = 256). That is 11-13% of the call.
  - Without it, ours would be 6-70 us faster than vLLM at batch 128 (all 3 layers) and 107-123 us faster at batch 96.
  - Ours already beats vLLM at batch 96 despite the sort (vLLM/ours 1.04-1.07) and loses at batch 128 (0.89-0.97).
- **At batch 48-64 the gap is in the matrix kernels:** ours takes 10-25 us longer (3-4%) without the sort. Ours reaches 81.5-84.2% of HBM peak, vLLM 83.9-88.1%.
  - Padding: our 64-row tiles leave 320-416 padded rows per call (16-row tiles would leave 48-64). Every expert still fits in one tile, so each expert's weights are read once and the padding costs compute, not memory traffic.
  - The remaining gap is the kernel's own streaming efficiency, about 4 points of bandwidth.
- vLLM is not bit-exact (0/12); ours is bit-exact (12/12).
Consequence for Plan A:
1. A faster exact route sort (for example a blocked comparison or a histogram + prefix sum) is the clear first fix. Sorting integers by expert id with stable ties has one result, so any correct stable sort is bit-identical. Expected gain is ~75-90 us per layer at batch 96-128; over 32 layers about 2.4-3.0 ms per token on 42.8-48.6 ms, i.e. ~5-6% end to end.
2. Batch 48-64: a smaller (4%) kernel-efficiency gap. Candidates are 16/32-row tiles below 64 routes per expert and the launch config. Lower priority.
Not implemented yet (awaiting the owner's go).

## 116. Counting route sort: exactness gates, per-layer and end-to-end timing (H200; not the default)

Job 26452627 (worker 2, step `53_routesort`, 03:20-04:35 cluster time = 08:20-09:35 UTC on 2026-12-13). Follows §115: at batch 96/128 the all-pairs route sort took 75-94 µs of a ~700 µs MoE call.
- Change: `fused_route_sort_counting_kernel` in `moe_fixed_triton_baseline.py` replaces the O(routes²) all-pairs rank with an O(experts × routes) one-hot count + prefix sum. It is selected with `MOE_ROUTE_SORT=counting`; the default stays `pairs`, so every earlier number is unchanged.
- Why exactness can't change: both kernels compute the stable sort of the expert ids. A stable integer sort has exactly one result, so the kernels downstream see the same order and compute the same bits.
- Order inside the step (a failed gate stops the step):
  1. `moe_route_sort_check.py`: pairs vs counting vs PyTorch's stable sort on 64 routings (2-512 routes; uniform, skewed, one expert, distinct top-2).
  2. `moe_fused_check.py` with counting: fused kernels vs the unfused reference, bitwise.
  3. Route-locked all-layer replay vs stock at batch 1, 2, 4, 16, 48, 64, 96, 128.
  4. Per-layer CUDA-graph time on real captured calls (`moe_planA_diag.py`, batch 48-128, layers 0/15/31) for pairs, counting and vLLM's Triton `fused_experts`.
  5. End to end: final config with pairs vs with counting, plus stock+graph, 3 processes each, at prompt 128 × 64/96/128, prompt 512 × 96/128 and prompt 1024 × 96, with tokens saved.
- Files: `results/routesort_26452627/` (logs, diag JSONs, `e2e_*_p*_r*.csv`, `tokens_*_r*/`, `53_routesort_26452627.out`); tables by `tools/routesort_report.py` → `routesort.md`.

#### Gates

- Gate 1 (sort check, 2-512 routes): `route sort identical for all cases: True`; `64 cases on the GPU (pairs kernel, counting kernel, torch stable sort)`
- Gate 2 (bitwise kernel check, counting sort): `fused bitwise equal to grouped-small for all cases: True`
- Gate 3 (route-locked replay, counting sort): 8/8 batches 256/256

#### Route sort alone (CUDA graph, us per call)

| routes | pairs us | counting us |
|---|---|---|
| 2 | 3.38 | 3.37 |
| 32 | 3.41 | 3.35 |
| 64 | 3.48 | 3.35 |
| 96 | 6.87 | 3.40 |
| 128 | 7.08 | 3.39 |
| 192 | 50.47 | 3.42 |
| 256 | 62.47 | 3.44 |
| 512 | 243.68 | 3.37 |

#### Per MoE layer, real calls (CUDA graph us, median of 5 captures)

| batch | layer | pairs us | counting us | counting / pairs | sort us pairs -> counting | vLLM us | vLLM / counting | exact (pairs, counting) |
|---|---|---|---|---|---|---|---|---|
| 48 | 0 | 695.2 | 691.5 | 0.995 | 6.2 -> 1.6 | 664.8 | 0.961 | True, True |
| 48 | 15 | 615.4 | 615.3 | 1.000 | 7.0 -> 2.0 | 596.0 | 0.969 | True, True |
| 48 | 31 | 627.6 | 619.1 | 0.986 | 7.1 -> 1.8 | 595.2 | 0.961 | True, True |
| 64 | 0 | 701.3 | 703.4 | 1.003 | 6.7 -> 1.7 | 671.2 | 0.954 | True, True |
| 64 | 15 | 630.5 | 624.8 | 0.991 | 8.0 -> 1.9 | 600.4 | 0.961 | True, True |
| 64 | 31 | 631.1 | 626.7 | 0.993 | 8.0 -> 1.9 | 612.0 | 0.977 | True, True |
| 96 | 0 | 765.4 | 706.7 | 0.923 | 82.5 -> 2.1 | 805.3 | 1.140 | True, True |
| 96 | 15 | 689.0 | 628.7 | 0.913 | 75.2 -> 2.3 | 735.1 | 1.169 | True, True |
| 96 | 31 | 693.4 | 632.0 | 0.911 | 79.5 -> 2.5 | 720.2 | 1.140 | True, True |
| 128 | 0 | 791.5 | 716.6 | 0.905 | 92.4 -> 2.1 | 703.4 | 0.982 | True, True |
| 128 | 15 | 706.9 | 635.0 | 0.898 | 92.2 -> 2.5 | 636.3 | 1.002 | True, True |
| 128 | 31 | 723.8 | 655.9 | 0.906 | 92.7 -> 2.4 | 700.0 | 1.067 | True, True |

#### End to end (TPOT ms, median over processes; stock+graph pooled from both runs)

| prompt | batch | n | stock+graph | final, pairs sort | final, counting sort | counting vs pairs | counting vs stock+graph | tokens counting = pairs | control: stock+graph tokens, run A = run B |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 64 | 3 | 47.55 | 35.58 | 35.43 | 1.004x | 1.34x | 0/3 | 0/3 |
| 128 | 96 | 3 | 52.94 | 42.83 | 40.50 | 1.058x | 1.31x | 0/3 | 0/3 |
| 128 | 128 | 3 | 57.22 | 48.57 | 45.86 | 1.059x | 1.25x | 0/3 | 0/3 |
| 512 | 96 | 3 | 75.05 | 65.93 | 63.60 | 1.037x | 1.18x | 3/3 | 3/3 |
| 512 | 128 | 3 | 87.47 | 80.34 | 77.62 | 1.035x | 1.13x | 3/3 | 3/3 |
| 1024 | 96 | 3 | 107.26 | 97.97 | 95.72 | 1.024x | 1.12x | 3/3 | 3/3 |

Findings:
- **Exactness: all three gates pass.**
  - The counting sort equals the pairs sort and PyTorch's stable sort in 64/64 cases.
  - The fused kernels are bitwise equal with it.
  - The route-locked replay is 256/256 exact at all 8 batch sizes.
  - Per layer, both sorts are exact vs stock in 12/12 real calls.
- **Sort time:**
  - Counting: 3.4 µs flat from 2 to 512 routes.
  - Pairs: 3.4 µs up to 64 routes, 6.9-7.1 µs at 96-128, 50 µs at 192, 62 µs at 256 and 244 µs at 512.
  - Inside the real MoE call at batch 96/128 (192/256 routes), the sort drops from 75-93 µs to 2.1-2.5 µs.
- **Per MoE layer:**
  - Counting/pairs is 0.91-0.92x at batch 96 and 0.90-0.91x at 128, and 0.99-1.00x at 48-64 (no change, as expected).
  - With counting, vLLM's kernel takes 14-17% longer than ours at batch 96. At batch 128 it ranges from 2% faster (layer 0) to 7% slower (layer 31).
  - At batch 48/64, vLLM stays 2-5% faster: that gap is in the matmuls, as §115 found.
- **End to end (TPOT):**
  - Counting is faster than pairs by 5.8-5.9% at prompt 128 × 96/128, 3.5-3.7% at prompt 512 × 96/128 and 2.4% at prompt 1024 × 96.
  - At batch 64 (128 routes) it is 0.4% (noise level).
  - Against stock+graph, the final config with counting reaches 1.31x / 1.25x at prompt 128 × 96 / 128 (it was 1.24x / 1.18x in §107).
- **Tokens:**
  - At prompt ≥ 512, counting and pairs give identical tokens in 3/3 processes.
  - At prompt 128 they differ (0/3), but so does stock+graph between the two runs (0/3, control column), and two runs of the *same* pairs config differ by as many rows (19-41 of 64-128 sequences).
  - So the prompt-128 differences come from the run-to-run nondeterminism outside the MoE layer that §107/§108 already show at prompt 128. They are not caused by the sort; gates 1-3 show the MoE output is bit-identical.
- **Not adopted as the default.** The owner decides. Adopting it would change only the batch-96/128 rows (and 192/256 are unaffected: those use stock above 128 rows). Those rows would need re-measuring under the 5-process protocol of §107.

## 117. Final numbers, part 8: vLLM engine end to end (reference, not bit-exact)

Job 26412093 (step `48d_vllm_fix`, 23:50-01:02 cluster time = 04:50-06:02 UTC on 2026-12-13).
- vLLM 0.35.0, its default engine settings (CUDA graphs, chunked prefill, default MoE backend `auto` = FlashInfer CuteDSL on H200), BF16, greedy, 64 new tokens.
- Same saved prompts as sections 107/113. 3 processes per point; each process times 3 repeats.
- Files: `results/refresh_26412093/refresh_vllm_p*_r{1,2,3}_26412093.csv`, logs `48c_vllm_all_rerun_26412093.out` (failed run), `48d_vllm_fix_26412093.out`. Table by `tools/vllm_compare.py` → `vllm_e2e.md`.
- Two failed attempts before this one (no results):
  1. `48_vllm_all`: the /home file-count quota.
  2. `48c`: FlashInfer's JIT-built `moe_utils.so` needs GLIBCXX_3.4.32, but the conda Python loaded an older libstdc++.
  - Fix for 48d: caches on /scratch, and `LD_PRELOAD=/usr/lib64/libstdc++.so.6`. The Triton-backend fallback was never needed.
- Prompt 32768 was not run: vLLM refuses prompt + 64 > 32,768 positions (Mixtral's `max_position_embeddings`); see the note added to §113.
- vLLM ran prompt 1024 × batch 128 and prompt 2048 × batch 64/128, where stock Transformers runs out of memory (vLLM prefills in chunks), so those rows have no stock/ours reference.

vLLM 0.35.0 engine, BF16, greedy, 64 new tokens, the prompts saved by the section 107/113 runs.
15 files; n = vLLM processes per point. Ours/stock/stock+graph TPOT from sections 107 (5 processes) and 113 (3).
vLLM is not bit-exact: 'identical to stock' counts sequences equal to stock Transformers' 64 tokens.

| prompt | batch | n | vLLM TPOT ms | ours | stock+graph | stock | ours / vLLM time | ours vs stock | vLLM vs stock | vLLM TTFT ms | ours TTFT ms | vLLM sequences identical to stock | mean first differing token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 3 | 7.55 | 9.73 | 14.61 | 32.93 | 1.29x | 3.38x | 4.36x | 27.7 | 43.40 | 1/1, 1/1, 1/1 | 64.0, 64.0, 64.0 |
| 128 | 2 | 3 | 11.48 | 13.69 | 21.81 | 32.97 | 1.19x | 2.41x | 2.87x | 29.9 | 44.40 | 1/2, 1/2, 1/2 | 55.5, 55.5, 55.5 |
| 128 | 4 | 3 | 15.94 | 18.10 | 28.07 | 32.71 | 1.14x | 1.81x | 2.05x | 59.7 | 58.60 | 3/4, 3/4, 3/4 | 59.8, 59.8, 59.8 |
| 128 | 8 | 3 | 20.27 | 22.92 | 35.88 | 38.43 | 1.13x | 1.68x | 1.90x | 80.0 | 73.10 | 3/8, 3/8, 3/8 | 43.5, 43.5, 43.5 |
| 128 | 16 | 3 | 22.39 | 26.31 | 39.97 | 42.63 | 1.17x | 1.62x | 1.90x | 125.7 | 120.30 | 8/16, 8/16, 8/16 | 47.9, 47.9, 47.9 |
| 128 | 32 | 3 | 23.60 | 30.64 | 43.31 | 46.20 | 1.30x | 1.51x | 1.96x | 209.7 | 219.90 | 16/32, 16/32, 16/32 | 49.8, 49.8, 49.8 |
| 128 | 64 | 3 | 24.09 | 35.60 | 47.60 | 50.60 | 1.48x | 1.42x | 2.10x | 383.1 | 427.10 | 31/64, 31/64, 31/64 | 49.4, 49.4, 49.4 |
| 128 | 96 | 3 | 25.02 | 42.75 | 52.92 | 55.80 | 1.71x | 1.31x | 2.23x | 569.6 | 630.30 | 51/96, 50/96, 50/96 | 50.9, 50.7, 50.7 |
| 128 | 128 | 3 | 26.23 | 48.56 | 57.20 | 60.01 | 1.85x | 1.24x | 2.29x | 736.2 | 860.00 | 67/128, 67/128, 66/128 | 50.2, 50.2, 50.0 |
| 128 | 192 | 3 | 28.72 | 66.47 | 66.45 | 69.60 | 2.31x | 1.05x | 2.42x | 1076.3 | - | 98/192, 98/192, 98/192 | 50.7, 50.7, 50.7 |
| 128 | 256 | 3 | 30.97 | 76.22 | 76.18 | 79.13 | 2.46x | 1.04x | 2.56x | 1429.6 | - | 149/256, 149/256, 149/256 | 52.9, 52.9, 52.9 |
| 512 | 1 | 3 | 7.67 | 10.10 | 14.19 | 33.70 | 1.32x | 3.34x | 4.40x | 41.5 | 58.60 | 1/1, 1/1, 1/1 | 64.0, 64.0, 64.0 |
| 512 | 2 | 3 | 11.52 | 14.30 | 22.26 | 33.90 | 1.24x | 2.37x | 2.94x | 57.3 | 73.40 | 2/2, 2/2, 2/2 | 64.0, 64.0, 64.0 |
| 512 | 4 | 3 | 15.79 | 17.64 | 26.50 | 33.19 | 1.12x | 1.88x | 2.10x | 115.9 | 121.10 | 4/4, 4/4, 4/4 | 64.0, 64.0, 64.0 |
| 512 | 8 | 3 | 18.01 | 22.51 | 33.56 | 36.20 | 1.25x | 1.61x | 2.01x | 206.7 | 220.20 | 8/8, 8/8, 8/8 | 64.0, 64.0, 64.0 |
| 512 | 16 | 3 | 19.70 | 27.74 | 39.98 | 42.13 | 1.41x | 1.52x | 2.14x | 380.1 | 421.70 | 16/16, 16/16, 16/16 | 64.0, 64.0, 64.0 |
| 512 | 32 | 3 | 22.16 | 39.22 | 49.14 | 52.10 | 1.77x | 1.33x | 2.35x | 723.7 | - | 32/32, 32/32, 32/32 | 64.0, 64.0, 64.0 |
| 512 | 64 | 3 | 23.57 | 50.43 | 61.64 | 64.53 | 2.14x | 1.28x | 2.74x | 1417.8 | - | 64/64, 64/64, 64/64 | 64.0, 64.0, 64.0 |
| 512 | 128 | 3 | 28.11 | 80.30 | 87.39 | 90.00 | 2.86x | 1.12x | 3.20x | 2800.8 | - | 128/128, 128/128, 128/128 | 64.0, 64.0, 64.0 |
| 1024 | 1 | 3 | 7.72 | 10.53 | 14.43 | 33.30 | 1.36x | 3.16x | 4.32x | 56.5 | 73.40 | 1/1, 1/1, 1/1 | 64.0, 64.0, 64.0 |
| 1024 | 2 | 3 | 11.62 | 14.95 | 22.81 | 33.51 | 1.29x | 2.24x | 2.88x | 98.7 | 121.10 | 2/2, 2/2, 2/2 | 64.0, 64.0, 64.0 |
| 1024 | 4 | 3 | 15.75 | 18.84 | 27.56 | 33.13 | 1.20x | 1.76x | 2.10x | 199.1 | 220.60 | 4/4, 4/4, 4/4 | 64.0, 64.0, 64.0 |
| 1024 | 8 | 3 | 18.06 | 25.13 | 36.12 | 39.05 | 1.39x | 1.55x | 2.16x | 374.7 | 422.70 | 8/8, 8/8, 8/8 | 64.0, 64.0, 64.0 |
| 1024 | 16 | 3 | 19.93 | 33.17 | 45.24 | 47.77 | 1.66x | 1.44x | 2.40x | 717.5 | 861.00 | 16/16, 16/16, 16/16 | 64.0, 64.0, 64.0 |
| 1024 | 32 | 3 | 23.13 | 49.98 | 60.28 | 62.70 | 2.16x | 1.25x | 2.71x | 1422.5 | - | 32/32, 32/32, 32/32 | 64.0, 64.0, 64.0 |
| 1024 | 64 | 3 | 25.24 | 71.77 | 83.26 | 85.70 | 2.84x | 1.19x | 3.40x | 2813.7 | - | 64/64, 64/64, 64/64 | 64.0, 64.0, 64.0 |
| 1024 | 128 | 3 | 30.41 | - | - | - | - | - | - | 5595.8 | - | no stock reference (stock out of memory) | - |
| 2048 | 1 | 3 | 7.78 | 11.21 | 15.10 | 33.76 | 1.44x | 3.01x | 4.34x | 100.0 | 122.90 | 1/1, 1/1, 1/1 | 64.0, 64.0, 64.0 |
| 2048 | 2 | 3 | 11.63 | 16.27 | 23.95 | 33.84 | 1.40x | 2.08x | 2.91x | 184.7 | 222.70 | 2/2, 2/2, 2/2 | 64.0, 64.0, 64.0 |
| 2048 | 4 | 3 | 14.87 | 21.71 | 30.86 | 33.31 | 1.46x | 1.53x | 2.24x | 373.9 | 426.50 | 4/4, 4/4, 4/4 | 64.0, 64.0, 64.0 |
| 2048 | 8 | 3 | 18.19 | 30.62 | 41.55 | 44.07 | 1.68x | 1.44x | 2.42x | 729.3 | 869.30 | 8/8, 8/8, 8/8 | 64.0, 64.0, 64.0 |
| 2048 | 16 | 3 | 20.81 | 43.79 | 55.52 | 58.39 | 2.10x | 1.33x | 2.81x | 1430.1 | - | 16/16, 16/16, 16/16 | 64.0, 64.0, 64.0 |
| 2048 | 32 | 3 | 24.41 | 71.46 | 81.23 | 83.90 | 2.93x | 1.17x | 3.44x | 2844.5 | - | 32/32, 32/32, 32/32 | 64.0, 64.0, 64.0 |
| 2048 | 64 | 3 | 27.63 | - | - | - | - | - | - | 5681.6 | - | no stock reference (stock out of memory) | - |
| 2048 | 128 | 3 | 34.40 | - | - | - | - | - | - | 11341.1 | - | no stock reference (stock out of memory) | - |
| 8192 | 1 | 3 | 8.22 | 15.23 | 20.45 | 32.12 | 1.85x | 2.11x | 3.91x | 373.6 | - | 1/1, 1/1, 1/1 | 64.0, 64.0, 64.0 |
| 8192 | 2 | 3 | 12.10 | 24.24 | 31.67 | 34.05 | 2.00x | 1.40x | 2.81x | 765.2 | - | 2/2, 2/2, 2/2 | 64.0, 64.0, 64.0 |
| 8192 | 4 | 3 | 15.08 | 37.36 | 46.75 | 48.98 | 2.48x | 1.31x | 3.25x | 1526.7 | - | 4/4, 4/4, 4/4 | 64.0, 64.0, 64.0 |
| 8192 | 8 | 3 | 19.49 | 61.77 | 72.70 | 75.37 | 3.17x | 1.22x | 3.87x | 3034.0 | - | 8/8, 8/8, 8/8 | 64.0, 64.0, 64.0 |

MoE backend(s): auto. Not measured (vLLM): p32768 b1.

Findings:
- **Decode time:** vLLM is faster than ours at every point. Ours/vLLM time:
  - prompt 128: 1.13-1.85x at batch 1-128;
  - prompt 512-2048: 1.12-2.93x;
  - prompt 8192: 1.85-3.17x.
  The gap is smallest at batch 1-16 and grows with batch and prompt length.
- **Why the gap:** vLLM replaces the whole engine: its own attention kernels and paged KV cache, CUDA graphs over the whole step, its own MoE backend (FlashInfer CuteDSL here) and a light scheduling loop. Ours replaces only the MoE layer in stock Transformers.
  - Per MoE layer on identical inputs (§110, §115), our kernel matches or beats vLLM's Triton `fused_experts` at most batch sizes.
  - We did not time the CuteDSL backend per layer. So we can't split vLLM's end-to-end lead into MoE and non-MoE parts.
  - The lead growing with prompt length points to attention and KV-cache handling outside the MoE layer.
- **TTFT:** vLLM's is lower too, e.g. 27.7 vs 43.4 ms at prompt 128 batch 1. Prefill is stock in ours.
- **Exactness:**
  - vLLM's sequences equal stock's in every process at prompts 512-8192.
  - At prompt 128 they don't from batch 2 up: b1 1/1, b2 1/2, b4 3/4, b8 3/8, b16 8/16, b32 16/32, b64 31/64, b96 51/96, b128 67/128, b192 98/192, b256 149/256.
  - That is the regime where stock itself changes tokens with its execution path (§107: stock+graph vs stock 0/5 at batch ≥ 8).
  - vLLM's per-process results are identical to each other (deterministic for a fixed batch).
  - Our MoE layer is bit-exact by the route-locked replay; vLLM makes no such guarantee.
- **Use in the report:** context row only. vLLM is an upper reference for a re-engineered, non-exact engine; ours is an exact drop-in for Transformers. Example at batch 1, prompt 128: stock 32.93 → ours 9.73 → vLLM 7.55 ms/token.

## 118. Final numbers, part 9: energy at the 14 remaining speed-table points (H200)

Job 26452627 (worker 2, step `51_energy_ext2`, 23:50-03:20 cluster time = 04:50-08:20 UTC on 2026-12-13). Same method as §108/§114: 256 new tokens, nvidia-smi board power sampled during decode, 3 processes per point, run round by round (all 14 points, then again, then again).
- Points: prompt 128 × batch 192, 256; prompt 512 × batch 32, 64, 128; prompt 1024 × batch 32, 64; prompt 2048 × batch 16, 32; prompt 8192 × batch 1, 2, 4, 8; prompt 32768 × batch 1.
- All 42 runs finished with 256 tokens. No out-of-memory, so the 128-token fallback in the step was never used. No tracebacks.
- With §114, every point of the §113 speed table that fits in memory now has energy: 37 points. Three points run out of memory for every implementation (prompt 1024 × 128, prompt 2048 × 64/128).
- Prompt 32768 + 256 new tokens goes 256 positions past Mixtral's 32,768-position context, as in §113; reported as run.
- Idle power is now subtracted per allocation: this job ran on a different H200 whose idle power is 125.1 W (124.2-126.5, 42 readings) against 118.9 W for job 26412093. `analyze_e2e.py` was changed to take idle power from each run's own job. The 23 earlier rows are unchanged.
- Files: `results/refresh_26452627/refresh_energyext2_p*_b*_r*_26452627.csv` (42), `51_energy_ext2_26452627.out`; full table `results/refresh_26452627/energy_all.md` (`analyze_e2e.py energy "results/refresh_*/refresh_energy*_r*_*.csv" --idle-log "results/refresh_*/*energy*_2*.out" --ours "hybrid@adaptive-all-fused/128+graph"`); compact table `energy_complete.md` (`tools/energy_complete.py`), checked against the §114 table (identical on its 23 rows); figure `results/plots/refresh_energy_all_h200.png`.

> Energy per generated token, H200, decode only, 256 new tokens, medians of the processes shown (sections 108 + 114 + 118; 66 CSV files). Idle power subtracted per allocation (median of its pre-load readings): job 26412093 118.9 W (118.3-119.9, n=24); job 26452627 125.1 W (124.2-126.5, n=42).
> Ratios are medians of per-process ratios; lower is better.
| prompt | batch | processes | stock J/token | stock+graph J/token | ours J/token | ours / stock | ours / stock+graph | ours / stock, idle removed |
|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 3 | 8.7481 | 6.6475 | 4.6008 | 0.53 | 0.69 | 0.71 |
| 128 | 2 | 3 | 6.0705 | 5.5347 | 3.8277 | 0.63 | 0.69 | 0.73 |
| 128 | 4 | 3 | 4.1864 | 4.0743 | 2.7516 | 0.66 | 0.68 | 0.69 |
| 128 | 8 | 3 | 2.7246 | 2.6818 | 1.8539 | 0.68 | 0.69 | 0.70 |
| 128 | 16 | 3 | 1.5918 | 1.5639 | 1.1126 | 0.70 | 0.71 | 0.72 |
| 128 | 32 | 3 | 0.9010 | 0.8872 | 0.6670 | 0.74 | 0.75 | 0.76 |
| 128 | 64 | 3 | 0.5358 | 0.5310 | 0.4496 | 0.84 | 0.85 | 0.86 |
| 128 | 96 | 3 | 0.4162 | 0.4144 | 0.3596 | 0.86 | 0.87 | 0.88 |
| 128 | 128 | 3 | 0.3544 | 0.3532 | 0.3149 | 0.89 | 0.89 | 0.90 |
| 128 | 192 | 3 | 0.3026 | 0.3015 | 0.3023 | 1.00 | 1.00 | 1.01 |
| 128 | 256 | 3 | 0.2715 | 0.2709 | 0.2709 | 1.00 | 1.00 | 1.00 |
| 512 | 1 | 3 | 8.8214 | 6.6720 | 4.7606 | 0.54 | 0.71 | 0.71 |
| 512 | 2 | 3 | 6.1185 | 5.5510 | 3.9659 | 0.65 | 0.72 | 0.74 |
| 512 | 4 | 3 | 3.7504 | 3.5840 | 2.5312 | 0.68 | 0.70 | 0.71 |
| 512 | 8 | 3 | 2.4494 | 2.4114 | 1.7159 | 0.70 | 0.71 | 0.72 |
| 512 | 16 | 3 | 1.4953 | 1.4830 | 1.1087 | 0.74 | 0.74 | 0.76 |
| 512 | 32 | 3 | 1.0044 | 0.9978 | 0.8314 | 0.83 | 0.83 | 0.84 |
| 512 | 64 | 3 | 0.6732 | 0.6694 | 0.5897 | 0.88 | 0.88 | 0.89 |
| 512 | 128 | 3 | 0.5045 | 0.5017 | 0.4729 | 0.94 | 0.94 | 0.95 |
| 1024 | 1 | 3 | 9.0637 | 6.8317 | 4.9700 | 0.55 | 0.73 | 0.73 |
| 1024 | 2 | 3 | 6.2720 | 5.7332 | 4.1724 | 0.66 | 0.73 | 0.75 |
| 1024 | 4 | 3 | 3.9228 | 3.7736 | 2.7367 | 0.70 | 0.72 | 0.73 |
| 1024 | 8 | 3 | 2.6349 | 2.6073 | 1.9075 | 0.72 | 0.73 | 0.74 |
| 1024 | 16 | 3 | 1.6904 | 1.6804 | 1.3015 | 0.77 | 0.77 | 0.79 |
| 1024 | 32 | 3 | 1.2122 | 1.2094 | 1.0405 | 0.86 | 0.86 | 0.87 |
| 1024 | 64 | 3 | 0.8764 | 0.8738 | 0.7944 | 0.91 | 0.91 | 0.92 |
| 2048 | 1 | 3 | 9.3067 | 7.2227 | 5.3634 | 0.58 | 0.74 | 0.74 |
| 2048 | 2 | 3 | 6.6059 | 6.0791 | 4.5501 | 0.69 | 0.75 | 0.77 |
| 2048 | 4 | 3 | 4.2250 | 4.1970 | 3.1116 | 0.73 | 0.74 | 0.76 |
| 2048 | 8 | 3 | 3.0345 | 3.0012 | 2.3130 | 0.76 | 0.77 | 0.78 |
| 2048 | 16 | 3 | 2.1283 | 2.1166 | 1.7354 | 0.82 | 0.82 | 0.83 |
| 2048 | 32 | 3 | 1.6184 | 1.6081 | 1.4457 | 0.89 | 0.90 | 0.90 |
| 8192 | 1 | 3 | 11.8522 | 10.1819 | 7.9473 | 0.67 | 0.78 | 0.80 |
| 8192 | 2 | 3 | 8.8711 | 8.7593 | 7.0802 | 0.80 | 0.81 | 0.83 |
| 8192 | 4 | 3 | 6.7829 | 6.7036 | 5.6066 | 0.83 | 0.84 | 0.85 |
| 8192 | 8 | 3 | 5.5039 | 5.5034 | 4.7897 | 0.87 | 0.87 | 0.88 |
| 32768 | 1 | 3 | 20.0680 | 19.9362 | 17.7829 | 0.89 | 0.89 | 0.91 |
Out of memory for all implementations (no speed or energy): prompt 1024 batch 128; prompt 2048 batch 64/128. Prompt 32768 + 256 new tokens is 256 positions past Mixtral's 32,768-position context (max_position_embeddings); measured as run, see section 113. At prompt 128 batch 192/256 ours hands over to stock above 128 rows, so ours = stock+graph by design.

Findings:
- Ours uses less energy per generated token than stock at every point where ours runs its own kernels (batch ≤ 128), 35 points:
  - batch 1: 0.53-0.58x at prompts 128-2048, 0.67x at 8192, 0.89x at 32768;
  - batch 2-16: 0.63-0.87x;
  - batch 32-128: 0.74-0.94x.
- Prompt 128 × batch 192/256: 1.00x, as expected. Above 128 rows ours hands decode to stock grouped_mm with CUDA graphs, so it is the same as stock+graph (TPOT 90.36 vs 90.37 ms and 107.32 vs 107.28 ms).
- The saving shrinks with prompt length, as the speedup does (§113): attention, which we don't change, takes a larger share of each step. At batch 1: 0.53x (prompt 128) → 0.67x (8192) → 0.89x (32768).
- With idle power removed, ours is 0.69-0.95x of stock at batch ≤ 128 (the ratio rises most at batch 1, by up to 0.18, because stock's slower decode spends more idle energy per token). So most of the saving is in the decode work itself, not only in shorter idle time.
- Tokens match stock in 3/3 processes at every new point with prompt ≥ 512. At prompt 128 × 192/256, ours and stock+graph both differ from stock (0/3), the same prompt-128 behaviour as §107/§108 (stock's own path changes tokens there).

## 119. Exactness stress test: ours vs stock, bitwise, 72,640 cases + 8,256 with FP fusion off (H200)

Job 26452627 (worker 2, step `54_exact_stress`, 04:35-04:53 cluster time = 09:35-09:53 UTC on 2026-12-13). Owner's request at 06:00 UTC. Script `moe_exact_stress.py` (prepared earlier, queued on the owner's OK).
- What is compared: on real Mixtral weights, ours (`fixed_grouped_moe`, the final `adaptive-all-fused`, hand-over 128) and stock Transformers' own experts module get the same hidden states, expert ids and gates. The BF16 outputs are compared bit for bit (NaN positions must match).
- Every case runs twice, once with each route sort (pairs = default, counting = §116), so the cases below count both.
- Stock is run with `grouped_mm` (what stock uses for batched decode/prefill) and, up to 32 rows, with `batched_mm` (stock's per-route path). `set_stock_experts` checks that the switch took.
- Parts:
  - **A:** every row count 1-256 on all 32 layers, one input kind and one routing per row count, rotating.
  - **B:** layers 0, 15, 31: every row count × all 8 input kinds × all 4 routings.
  - **C:** real calls: the prefill and first decode step of real prompts (prompt 128, batch 1, 2, 3, 8, 33, 64, 100, 128), all 32 layers. Calls above 256 rows (prefill at batch ≥ 3) are skipped.
- Input kinds:
  - normal at the measured activation scale (std 0.118), uniform, heavy-tailed;
  - huge/tiny values with alternating signs, where the result depends on the order of additions;
  - subnormals, all zeros;
  - one +Inf per row, one NaN per row.
- Routings: random, skewed, all tokens on one expert pair, round robin. Gates: softmax of random logits, plus (1, 0) and (0.5, 0.5) rows.
- Rows 129-256 ("rows>128"): in the real system these never reach our kernels (the hybrid hands them to stock). Here they run our older Triton grouped kernel, so that part tests code the final config doesn't use and is reported separately.
- Second pass: `TRITON_DEFAULT_FP_FUSION=0` (Triton may not contract multiply-add into FMA), own Triton cache, layer 15 in full (part B), all layers in part A, rows ≤ 32, real decode calls at batch 1, 2, 8. This tests one assumption of the exactness argument: that the results don't depend on the compiler fusing operations.
- Files: `results/exactness_26452627/stress_main.{json,log}`, `stress_nofusion.{json,log}`, `54_exact_stress_26452627.out`; table by `tools/stress_report.py` → `exactness.md`.

#### Exactness stress test, Triton FP fusion on (the configuration measured everywhere)

File `stress_main.json`; 16 min. Each case is run with both route sorts.

| part | cases | output elements | cases not bit-identical |
|---|---|---|---|
| A batched_mm | 1,856 | 125,435,904 | 0 |
| A grouped_mm | 7,424 | 1,961,361,408 | 0 |
| A grouped_mm rows>128 | 7,424 | 5,853,675,520 | 0 |
| B batched_mm | 6,144 | 415,236,096 | 0 |
| B grouped_mm | 24,576 | 6,492,782,592 | 0 |
| B grouped_mm rows>128 | 24,576 | 19,377,684,480 | 0 |
| C real calls | 640 | 189,530,112 | 0 |
| **total** | **72,640** | **34,415,706,112** | **0** |


#### Exactness stress test, TRITON_DEFAULT_FP_FUSION=0 (layer 15 in full, rows <= 32)

File `stress_nofusion.json`; 1 min. Each case is run with both route sorts.

| part | cases | output elements | cases not bit-identical |
|---|---|---|---|
| A batched_mm | 1,984 | 134,086,656 | 0 |
| A grouped_mm | 1,984 | 134,086,656 | 0 |
| B batched_mm | 2,048 | 138,412,032 | 0 |
| B grouped_mm | 2,048 | 138,412,032 | 0 |
| C real calls | 192 | 2,883,584 | 0 |
| **total** | **8,256** | **547,880,960** | **0** |

Findings:
- **0 of 72,640 cases differ from stock in any bit** (34.4 billion output elements). This covers:
  - every row count 1-128 that reaches our kernels, all 32 layers, both route sorts;
  - both stock paths;
  - order-sensitive (cancellation), subnormal, zero, Inf and NaN inputs.
  Our older grouped kernel at 129-256 rows is also exact.
- **With Triton FP fusion off: 0 of 8,256 cases differ.** So exactness does not depend on Triton fusing multiply-adds, at least at rows ≤ 32 on layer 15 in full and all layers in part A.
- What this is and isn't:
  - It is a large empirical test: no proof covers cuBLAS, which is closed source.
  - It complements the route-locked replays (§64, and 256/256 at every batch size in §116) with far more inputs, including adversarial ones.
  - It does not cover other GPUs or other Triton/PyTorch versions. Real prefill calls above 256 rows were skipped; the final config sends prefill above 64 rows to stock anyway.

## 120. Batch invariance: does a row's MoE output depend on the rest of the batch? (H200)

Job 26452627 (worker 2, step `55_batch_invariance`, 04:53-04:54 cluster time = 09:53-09:54 UTC on 2026-12-13). Owner's request at 06:00 UTC. Script `moe_batch_invariance.py` (new, 108 lines).
- Real decode rows: prompt 128, batch 128, first decode step; hidden state, top-2 ids and gates captured at layers 0, 15, 31.
- For 16 random target rows per layer:
  - compute the output alone (1 row);
  - then 5 times per batch size, put the row at a random position among random other real rows, at batch 2, 3, 4, 8, 16, 32, 33, 48, 64, 65, 96, 128 (the sizes cross every kernel switch: 1-2 rows small-tc-fused, 3-128 grouped-small-fused, the tall grid above 64 routes).
  - Compare the target row's output bits with the alone output.
- Implementations:
  - ours (final config, default pairs sort);
  - stock `grouped_mm`;
  - stock `batched_mm` (batch ≤ 32 only: it copies the expert weights once per route).
- 240 placements per implementation and batch size. Files: `results/exactness_26452627/batch_invariance.{json,log}`, `55_batch_invariance_26452627.out`; table by `tools/stress_report.py`.
- The vLLM cells (default and batch-invariant mode) need the separate vLLM environment and were left for later, as the owner asked.

#### Batch invariance: one row alone vs the same row inside a batch of random real rows

| implementation | batch | placements tested | row's output changed | largest change |
|---|---|---|---|---|
| ours | 2 | 240 | 0 | 0.000e+00 |
| ours | 3 | 240 | 0 | 0.000e+00 |
| ours | 4 | 240 | 0 | 0.000e+00 |
| ours | 8 | 240 | 0 | 0.000e+00 |
| ours | 16 | 240 | 0 | 0.000e+00 |
| ours | 32 | 240 | 0 | 0.000e+00 |
| ours | 33 | 240 | 0 | 0.000e+00 |
| ours | 48 | 240 | 0 | 0.000e+00 |
| ours | 64 | 240 | 0 | 0.000e+00 |
| ours | 65 | 240 | 0 | 0.000e+00 |
| ours | 96 | 240 | 0 | 0.000e+00 |
| ours | 128 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 2 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 3 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 4 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 8 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 16 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 32 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 33 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 48 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 64 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 65 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 96 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 128 | 240 | 0 | 0.000e+00 |
| stock batched_mm | 2 | 240 | 0 | 0.000e+00 |
| stock batched_mm | 3 | 240 | 0 | 0.000e+00 |
| stock batched_mm | 4 | 240 | 0 | 0.000e+00 |
| stock batched_mm | 8 | 240 | 0 | 0.000e+00 |
| stock batched_mm | 16 | 240 | 0 | 0.000e+00 |
| stock batched_mm | 32 | 240 | 0 | 0.000e+00 |

- ours: 0/2880 placements changed the row's output bits.
- stock grouped_mm: 0/2880 placements changed the row's output bits.
- stock batched_mm: 0/1440 placements changed the row's output bits.

Findings:
- **Ours: 0 of 2,880 placements changed the row's output**, from 1 row to 128.
  - The 1-row output comes from a different kernel (small-tc-fused) than the batched one (grouped-small-fused, tall grid above 64 routes), so this also shows the kernels agree with each other bit for bit.
  - This matches the design: each output element has a fixed K order and the FP32 combine is 0 + a + b.
- **Stock grouped_mm (0/2,880) and stock batched_mm (0/1,440) are also batch-invariant on these layer calls.** So at the MoE layer, neither ours nor stock changes a row's result with batch size or position.
- Therefore the run-to-run token differences at prompt 128 (§107, §108, §116) don't come from the MoE layer of either implementation; they arise elsewhere in the model step. This is consistent with gates 1-3 of §116.
- Limits: 3 layers, decode rows at prompt 128, batch ≤ 128, one GPU. It tests the MoE layer only, not attention or the other matmuls.
