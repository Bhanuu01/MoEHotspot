"""Section 122 tables: batch invariance and stock equality of vLLM's fused MoE kernel.

Reads results/vllm_batchinv_26516031/vllm_default.json and vllm_bi.json (moe_batch_invariance_vllm.py)
and results/exactness_26452627/batch_invariance.json (section 120: ours and stock).
Writes results/vllm_batchinv_26516031/vllm_batchinv.md.
"""
import json
import os
import statistics

D = "results/vllm_batchinv_26516031"
OUT = os.path.join(D, "vllm_batchinv.md")
v = {m: json.load(open(os.path.join(D, f"vllm_{m}.json"))) for m in ("default", "bi")}
L = []
w = L.append


def inv(r):
    t = sum(d["tested"] for d in r["invariance"].values())
    c = sum(d["changed"] for d in r["invariance"].values())
    return t, c, max(d["max_abs"] for d in r["invariance"].values())


def stock(r):
    rows = sum(d["rows"] for d in r["vs_stock"].values())
    same = sum(d["rows_bit_identical"] for d in r["vs_stock"].values())
    return rows, same, max(d["max_abs"] for d in r["vs_stock"].values()), \
        max(d["rel_l2"] for d in r["vs_stock"].values())


w(f"### Section 122: vLLM {v['default']['vllm']} fused_experts, job 26516031\n")
w("Same real decode rows (prompt 128 x batch 128, layers 0/15/31), targets, placements and seed as section 120. "
  f"Batch-invariant mode: VLLM_BATCH_INVARIANT=1 (available: {v['bi']['mode_available']}, on: {v['bi']['mode_on']}; "
  f"default run on: {v['default']['mode_on']}).\n")
w("#### Batch invariance and equality with stock Transformers\n")
w("| implementation | placements | row output changed | largest change | rows bit-identical to stock | max abs vs stock | rel L2 vs stock |")
w("|---|---|---|---|---|---|---|")
sec = "results/exactness_26452627/batch_invariance.json"
if os.path.exists(sec):
    b = json.load(open(sec))
    for name, key in (("ours (section 120)", "ours"), ("stock grouped_mm (section 120)", "stock grouped_mm"),
                      ("stock batched_mm (section 120)", "stock batched_mm")):
        if key in b:
            r = b[key]
            t = sum(d["tested"] for d in r.values())
            c = sum(d["changed"] for d in r.values())
            mx = max(d["max_abs"] for d in r.values())
            eq = "all (sections 116, 119)" if key == "ours" else "(is stock)"
            z = "0" if key == "ours" else "-"
            w(f"| {name} | {t} | {c} | {mx:.1e} | {eq} | {z} | {z} |")
for m, name in (("default", "vLLM default"), ("bi", "vLLM batch-invariant mode")):
    t, c, mx = inv(v[m])
    rows, same, sa, rl = stock(v[m])
    w(f"| {name} | {t} | {c} | {mx:.1e} | {same} of {rows} | {sa:.2e} | {rl:.2e} |")
w("\n#### CUDA-graph time per MoE expert call (us), same rows\n")
w("| batch | layer | ours | vLLM default | vLLM batch-invariant | default / ours | batch-invariant / ours | batch-invariant / default |")
w("|---|---|---|---|---|---|---|---|")
rd, rb, rbd = [], [], []
for k in v["default"]["time_us"]:
    b_, l_ = k.split(",")
    o = v["default"]["time_us"][k]["ours"]
    d = v["default"]["time_us"][k]["vllm"]
    bi = v["bi"]["time_us"][k]["vllm"]
    rd.append(d / o); rb.append(bi / o); rbd.append(bi / d)
    w(f"| {b_} | {l_} | {o:.1f} | {d:.1f} | {bi:.1f} | {d / o:.2f} | {bi / o:.2f} | {bi / d:.2f} |")
w(f"\nRanges: vLLM default / ours {min(rd):.2f}-{max(rd):.2f} (median {statistics.median(rd):.2f}); "
  f"batch-invariant / ours {min(rb):.2f}-{max(rb):.2f} (median {statistics.median(rb):.2f}); "
  f"batch-invariant / default {min(rbd):.2f}-{max(rbd):.2f} (median {statistics.median(rbd):.2f}).")
open(OUT, "w").write("\n".join(L) + "\n")
print(open(OUT).read())
