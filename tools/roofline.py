"""Section 123: energy and bandwidth per byte of expert weights, per kernel path. No GPU.

Inputs (all existing raw files):
  - results/refresh_26412093/refresh_layer_energy_26412093.csv (section 110): per real MoE call at batch
    1-128 x layers 0/15/31, time (us) and energy (mJ, median of 3) for stock grouped_mm, our final
    kernels ("fused" column) and vLLM fused_experts, plus idle power.
  - results/profile_26392424/profile_26392424.out (section 103): experts touched per layer, averaged over
    the 32 layers, at prompt 128 x batch 1/4/16/64 decode.
  - results/NUMBERS.md section 2 (sections 108/114/118/121): end-to-end J/token at prompt 128.
Bytes per MoE call (estimate, stated): experts touched x 3 x 4096 x 14336 x 2 B = 352.3 MB per expert.
Expert weights only; activations (< 2 MB per call at batch 128) and the router are ignored. At batch 1
experts touched is exactly 2. At batch 4/16/64 it is the 32-layer average of section 103, applied to
the median time over layers 0/15/31 of section 110, so those points are estimates.
Writes results/roofline_123/roofline.md and results/plots/roofline_h200.png.
"""
import csv
import os
import re
import statistics

OUT = "results/roofline_123"
FIG = "results/plots/roofline_h200.png"
PEAK = 4.8e12
EXPERT_B = 3 * 4096 * 14336 * 2
os.makedirs(OUT, exist_ok=True)

active = {}
for line in open("results/profile_26392424/profile_26392424.out"):
    m = re.match(r"=== ours\+graph, batch (\d+):.*active experts/layer ([\d.]+)", line)
    if m:
        active[int(m.group(1))] = float(m.group(2))

rows = list(csv.DictReader(open("results/refresh_26412093/refresh_layer_energy_26412093.csv")))
impls = [("stock", "stock"), ("ours (final)", "fused"), ("vLLM fused_experts", "vllm")]
res = {}
for b in sorted(active):
    rs = [r for r in rows if int(r["batch"]) == b]
    gb = active[b] * EXPERT_B / 1e9
    for name, c in impls:
        us = statistics.median(float(r[f"{c}_us"]) for r in rs)
        mj = statistics.median(float(r[f"{c}_mj"]) for r in rs)
        idle = float(rs[0]["idle_w_vllm" if c == "vllm" else "idle_w_capture"])
        dyn = statistics.median((float(r[f"{c}_w"]) - idle) * float(r[f"{c}_us"]) * 1e-3 for r in rs)  # mJ
        res[(b, name)] = {"gb": gb, "us": us, "bw": gb * 1e9 / (us * 1e-6), "mj": mj,
                          "j_per_gb": mj * 1e-3 / gb, "dyn_j_per_gb": dyn * 1e-3 / gb,
                          "w": statistics.median(float(r[f"{c}_w"]) for r in rs)}

e2e = {}
sec = open("results/NUMBERS.md").read()
sec = sec[sec.index("## 2."):sec.index("## 3.")]
for line in sec.splitlines():
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(c) > 4 and c[0] == "128" and c[1].isdigit() and int(c[1]) in active:
        e2e[int(c[1])] = {"stock": float(c[2]), "stock+graph": float(c[3]), "ours": float(c[4])}

L = ["### Section 123: bandwidth and energy per GB of expert weights, per kernel path (H200)\n",
     f"Bytes per MoE call = experts touched x {EXPERT_B / 1e6:.1f} MB (3 matrices x 4096 x 14336 x BF16); "
     "expert weights only. Experts touched: exactly 2 at batch 1; the 32-layer average of section 103 at "
     f"batch 4/16/64 ({', '.join(f'{active[b]:.2f}' for b in sorted(active) if b > 1)}), so those rows are estimates. "
     "Time and energy per call: section 110, median over layers 0/15/31. Peak = 4.8 TB/s. "
     "'Dynamic' subtracts the GPU's idle power over the call.\n",
     "#### Per MoE call\n",
     "| batch | experts touched | GB read | implementation | us/call | GB/s | % of HBM peak | W | J/GB | dynamic J/GB |",
     "|---|---|---|---|---|---|---|---|---|---|"]
for (b, name), d in sorted(res.items(), key=lambda kv: (kv[0][0], [n for n, _ in impls].index(kv[0][1]))):
    L.append(f"| {b} | {active[b]:.2f} | {d['gb']:.3f} | {name} | {d['us']:.1f} | {d['bw'] / 1e9:.0f} | "
             f"{100 * d['bw'] / PEAK:.0f}% | {d['w']:.0f} | {d['j_per_gb']:.3f} | {d['dyn_j_per_gb']:.3f} |")
L += ["\n#### End to end, prompt 128 (J per generated token vs expert bytes per generated token)\n",
      "Expert GB per token = 32 layers x experts touched x 352.3 MB / batch (estimate as above). "
      "J/token: section 2 of NUMBERS.md (sections 108/118/121; whole GPU, not only MoE).\n",
      "| batch | expert GB / token | stock J/token | ours J/token | stock J per expert GB | ours J per expert GB |",
      "|---|---|---|---|---|---|"]
for b in sorted(e2e):
    g = 32 * active[b] * EXPERT_B / 1e9 / b
    L.append(f"| {b} | {g:.3f} | {e2e[b]['stock']:.4f} | {e2e[b]['ours']:.4f} | {e2e[b]['stock'] / g:.3f} | "
             f"{e2e[b]['ours'] / g:.3f} |")
open(os.path.join(OUT, "roofline.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
bs = sorted(active)
for name, _ in impls:
    a1.plot(bs, [100 * res[(b, name)]["bw"] / PEAK for b in bs], marker="o", label=name)
    a2.plot(bs, [res[(b, name)]["j_per_gb"] for b in bs], marker="o", label=name)
for a, t, y in ((a1, "Expert-weight bandwidth per MoE call", "% of 4.8 TB/s HBM peak"),
                (a2, "Energy per GB of expert weights", "J per GB (whole GPU)")):
    a.set_xscale("log", base=2)
    a.set_xticks(bs, [str(b) for b in bs])
    a.set_xlabel("decode batch (rows)")
    a.set_ylabel(y)
    a.set_title(t, fontsize=10)
    a.grid(alpha=0.3)
a1.set_ylim(0, 100)
a2.set_ylim(0, None)
a1.legend(fontsize=8)
fig.suptitle("Mixtral-8x7B MoE layer, H200, real decode calls (batch 4-64: estimated bytes)", fontsize=10)
fig.tight_layout()
fig.savefig(FIG, dpi=150)
print("Saved", FIG)
