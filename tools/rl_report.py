"""Sections 125-126 tables and figures from results/rl_<job>/score.pt (moe_rl_mismatch.py score).

125: per sampler x batch x decoding mode, the trainer's log-prob of each chosen token minus the
sampler's own (trainer = stock Transformers, one forward pass, batch 1), and the same against stock's
decode path (prefill + token by token, batch 1). Per-sequence log importance ratio = sum over the
128 tokens of (trainer - sampler), the quantity RL corrections use.
126: router near-ties on the stock greedy batch-1 sequences: margin = 2nd minus 3rd largest router
logit (and probability); for each pair of runs on the same tokens, the fraction of (token, layer)
whose top-2 expert set differs, against a prediction from the margins and the pair's own noise.
"""
import glob
import json
import os
import sys

import torch

path = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("results/rl_*/score.pt"))[-1]
D = os.path.dirname(path)
r = torch.load(path, weights_only=False)
gen, tr, dec = r["gen"], r["trainer"], r["decode"]
L = []
w = L.append
order = {"stock": 0, "ours": 1, "vllm": 2, "vllm_bi": 3}
keys = sorted(gen, key=lambda k: (k[2], k[1], order.get(k[0], 9)))
J = {"a": {}, "d1": {}, "sanity": {}}


def stats(delta):
    a = delta.abs().flatten().double()
    seq = delta.double().sum(1)
    return {"mean_abs": float(a.mean()), "median_abs": float(a.median()), "max_abs": float(a.max()),
            "pct_nonzero": float(100 * (a != 0).double().mean()),
            "seq_mean": float(seq.mean()), "seq_p5": float(seq.quantile(0.05)), "seq_p95": float(seq.quantile(0.95)),
            "seq_max_abs": float(seq.abs().max())}


w(f"### Section 125: sampler vs trainer log-prob mismatch (file `{os.path.basename(path)}`)\n")
w("16 prompts of 512 tokens, 128 generated tokens each (2,048 tokens per row). Trainer = stock Transformers, "
  "one forward pass over prompt + completion, batch 1. Delta = trainer log-prob - sampler log-prob of the "
  "chosen token. Log ratio = per-sequence sum of delta (the log importance weight an RL correction applies).\n")
w("#### Against the one-pass trainer\n")
w("| mode | batch | sampler | mean abs delta | median | max | tokens with delta != 0 | log ratio mean | p5 | p95 | max abs |")
w("|---|---|---|---|---|---|---|---|---|---|---|")
for k in keys:
    s = stats(tr[k] - gen[k]["logp"])
    J["a"][f"{k[0]},b{k[1]},{k[2]},trainer"] = s
    w(f"| {k[2]} | {k[1]} | {k[0]} | {s['mean_abs']:.2e} | {s['median_abs']:.2e} | {s['max_abs']:.2e} | "
      f"{s['pct_nonzero']:.1f}% | {s['seq_mean']:+.3f} | {s['seq_p5']:+.3f} | {s['seq_p95']:+.3f} | {s['seq_max_abs']:.3f} |")
w("\n#### Against stock's decode path (prefill + token by token, batch 1)\n")
w("| mode | batch | sampler | mean abs delta | max | tokens with delta != 0 | log ratio p5 | p95 |")
w("|---|---|---|---|---|---|---|---|")
for k in keys:
    s = stats(dec[k] - gen[k]["logp"])
    J["a"][f"{k[0]},b{k[1]},{k[2]},decode"] = s
    w(f"| {k[2]} | {k[1]} | {k[0]} | {s['mean_abs']:.2e} | {s['max_abs']:.2e} | {s['pct_nonzero']:.1f}% | "
      f"{s['seq_p5']:+.3f} | {s['seq_p95']:+.3f} |")

w("\n#### Sanity checks\n")
san = []
for k in keys:
    if k[0] == "ours":
        st = ("stock", k[1], k[2])
        same_tok = torch.equal(gen[k]["tokens"], gen[st]["tokens"])
        same_lp = same_tok and torch.equal(gen[k]["logp"], gen[st]["logp"])
        rows = int((gen[k]["tokens"] == gen[st]["tokens"]).all(1).sum())
        san.append((f"ours vs stock sampler, batch {k[1]}, {k[2]}: identical tokens in {rows}/16 sequences; "
                    f"log-probs bitwise equal: {same_lp}"))
for k in keys:
    if k[1] == 1 and k[0] in ("stock", "ours"):
        eq = int((dec[k] == gen[k]["logp"]).all(1).sum())
        san.append(f"{k[0]} sampler batch 1 {k[2]} vs stock decode path: {eq}/16 sequences bitwise equal")
for k in keys:
    if k[0] == "ours":
        st = ("stock", k[1], k[2])
        same = (gen[k]["tokens"] == gen[st]["tokens"]).all(1)
        if same.any():
            d = (dec[k][same] - dec[st][same]).abs()
            J.setdefault("stock_decode_repeat", {})[f"b{k[1]},{k[2]}"] = {
                "seqs": int(same.sum()), "mean_abs": float(d.mean()), "max_abs": float(d.max()),
                "pct_nonzero": float(100 * (d != 0).double().mean())}
            s_ = (gen[k]["logp"][same] - gen[st]["logp"][same]).abs()
            san.append(f"stock decode path run twice on the same tokens ({int(same.sum())} sequences of the batch-{k[1]} "
                       f"{k[2]} set, batch 1, same process): bitwise equal {bool((d == 0).all())}; |delta| mean "
                       f"{float(d.mean()):.2e}, max {float(d.max()):.2e}, {100 * float((d != 0).double().mean()):.1f}% of "
                       f"tokens differ. For comparison ours vs stock sampler on the same sequences: mean "
                       f"{float(s_.mean()):.2e}, max {float(s_.max()):.2e}, {100 * float((s_ != 0).double().mean()):.1f}%")
for k, v in r["trainer_repeat"].items():
    san.append(f"one-pass trainer run twice ({k[0]} b{k[1]} {k[2]} sequences): bitwise equal: {torch.equal(v, tr[k])}")
for k in keys:
    if k[0].startswith("vllm") and k[2] == "greedy":
        st = ("stock", k[1], "greedy")
        rows = int((gen[k]["tokens"] == gen[st]["tokens"]).all(1).sum())
        san.append(f"{k[0]} batch {k[1]} greedy: tokens equal to stock's in {rows}/16 sequences")
for s in san:
    w(f"- {s}")
J["sanity"] = san

# ---- D1
R = r["router"]
ref = R["one_pass"]  # [seq, layer, pos, 8]
srt = ref.sort(-1, descending=True)
margin = srt.values[..., 1] - srt.values[..., 2]
probs = ref.softmax(-1).sort(-1, descending=True).values
pmargin = probs[..., 1] - probs[..., 2]
nl = ref.shape[1]


def top2(x):
    return x.topk(2, -1).indices.sort(-1).values


pairs = [("one_pass_repeat", "one_pass", "one-pass run twice (repeatability)"),
         ("stock_decode_b1", "one_pass", "stock decode b1 vs one pass (decode vs full-sequence path)"),
         ("stock_decode_b8", "stock_decode_b1", "stock decode b8 vs b1 (batch size)"),
         ("ours_decode_b1", "stock_decode_b1", "ours vs stock, decode b1"),
         ("ours_decode_b8", "stock_decode_b8", "ours vs stock, decode b8")]
w(f"\n### Section 126: router near-ties (stock greedy batch-1 sequences: 16 x 127 positions x {nl} layers)\n")
qs = [0.01, 0.05, 0.10, 0.25, 0.5]
w("Margin = 2nd minus 3rd largest router logit (BF16 router output), and the same in softmax probability.\n")
w("| quantile | logit margin | probability margin |\n|---|---|---|")
for q in qs:
    w(f"| {q:.2f} | {float(margin.flatten().quantile(q)):.4f} | {float(pmargin.flatten().quantile(q)):.5f} |")
w(f"\nShare of (token, layer) with logit margin below 0.01 / 0.05 / 0.1: "
  f"{100 * float((margin < 0.01).double().mean()):.2f}% / {100 * float((margin < 0.05).double().mean()):.2f}% / "
  f"{100 * float((margin < 0.1).double().mean()):.2f}%.\n")
w("Noise = change in (logit of the reference's 2nd expert - logit of its 3rd) between the two runs (table: its "
  "absolute value). Predicted flips = mean over (token, layer) of P(change < -that token's margin), using the pair's "
  "own change distribution in the same layer (assumes the change does not depend on the margin). "
  "Actual = share of (token, layer) whose top-2 expert set differs.\n")
w("| pair | logits bitwise equal | noise median | noise p99 | predicted flips | actual flips | layers with any flip |")
w("|---|---|---|---|---|---|---|")
idx2, idx3 = srt.indices[..., 1:2], srt.indices[..., 2:3]
for a, b, label in pairs:
    if a not in R or b not in R:
        continue
    A, B = R[a], R[b]
    base = B.sort(-1, descending=True)
    m_b = base.values[..., 1] - base.values[..., 2]
    i2, i3 = base.indices[..., 1:2], base.indices[..., 2:3]
    change = (A.gather(-1, i2) - A.gather(-1, i3))[..., 0] - m_b  # signed change of the 2nd-3rd gap
    noise = change.abs()
    pred = []
    for l in range(nl):
        cz = change[:, l].flatten().sort().values
        m = m_b[:, l].flatten()
        # the 2nd and 3rd experts swap when the gap shrinks by more than the margin: P(change < -margin)
        below = torch.searchsorted(cz, -m, right=False).double() / cz.numel()
        pred.append(float(below.mean()))
    flips = (top2(A) != top2(B)).any(-1).double()
    per_layer = flips.mean((0, 2))
    J["d1"][label] = {"equal": bool(torch.equal(A, B)), "noise_median": float(noise.median()),
                      "noise_p99": float(noise.flatten().quantile(0.99)), "pred": sum(pred) / nl,
                      "actual": float(flips.mean()), "per_layer_actual": per_layer.tolist(), "per_layer_pred": pred}
    w(f"| {label} | {torch.equal(A, B)} | {float(noise.median()):.2e} | {float(noise.flatten().quantile(0.99)):.2e} | "
      f"{100 * sum(pred) / nl:.3f}% | {100 * float(flips.mean()):.3f}% | {int((per_layer > 0).sum())}/{nl} |")

open(os.path.join(D, "rl.md"), "w").write("\n".join(L) + "\n")
json.dump(J, open(os.path.join(D, "rl_summary.json"), "w"), indent=1)
print("\n".join(L))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
ax = axes[0]
for k in keys:
    if k[2] != "sample" or k[1] != 16:
        continue
    d = (tr[k] - gen[k]["logp"]).abs().flatten().sort().values
    ax.plot(d.clamp_min(1e-8).numpy(), torch.linspace(0, 1, d.numel()).numpy(), label=k[0])
ax.set_xscale("log")
ax.set_xlabel("|trainer - sampler| log-prob per token (floor 1e-8)")
ax.set_ylabel("share of tokens (CDF)")
ax.set_title("Mismatch per token, batch 16, temperature 1", fontsize=10)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
ax = axes[1]
m = margin.flatten().sort().values
ax.plot(m.clamp_min(1e-4).numpy(), torch.linspace(0, 1, m.numel()).numpy(), label="router margin (2nd - 3rd)", color="k")
for a, b, label in pairs[1:3]:
    if label in J["d1"]:
        A, B = R[a], R[b]
        base = B.sort(-1, descending=True)
        n = ((A.gather(-1, base.indices[..., 1:2]) - A.gather(-1, base.indices[..., 2:3]))[..., 0]
             - (base.values[..., 1] - base.values[..., 2])).abs().flatten().sort().values
        ax.plot(n.clamp_min(1e-4).numpy(), torch.linspace(0, 1, n.numel()).numpy(), label="noise: " + label.split(" (")[0])
ax.set_xscale("log")
ax.set_xlabel("router logit units (floor 1e-4)")
ax.set_title("Router margin vs numeric noise", fontsize=10)
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
ax = axes[2]
for label, d in J["d1"].items():
    if d["actual"] > 0:
        ax.plot(range(nl), [100 * x for x in d["per_layer_actual"]], marker=".", label=label.split(" (")[0])
ax.set_xlabel("layer")
ax.set_ylabel("top-2 expert set changed (%)")
ax.set_title("Expert flips per layer", fontsize=10)
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("results/plots/rl_mismatch_router_h200.png", dpi=150)
print("Saved results/plots/rl_mismatch_router_h200.png")
