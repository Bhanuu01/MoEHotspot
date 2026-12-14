"""Section 127 tables and figures from results/rlstudy_<job>/ (moe_rl_study.py, moe_rl_sampler_vllm.py).

Phase 0: one row per numeric setting (phase0_<setting>.json).
Phase 1, per numeric setting (score_<setting>.pt + the generator files):
  per sampler x trainer: per-token delta = trainer log-prob - sampler log-prob of the chosen token, over
  tokens up to and including the first EOS (an RL trainer ignores the rest). Mean |delta|, median, p99,
  max, % exactly equal, per-sequence log importance ratio (sum of delta), k3 estimate of
  KL(sampler || trainer) = mean of (r - 1 - log r) with r = exp(delta), % tokens with |r - 1| > 0.2
  (PPO clip range) and with r > 2 (a TIS cap of 2). 95% bootstrap intervals over prompts (10,000
  resamples, ratio of sums for token averages); paired intervals for ours - vLLM and ours - stock.
  Router: per layer, share of (token, layer) whose top-2 set differs between a sampler's own decode
  and T1 (and T2 vs T1), with prompt-bootstrap intervals; margin (2nd - 3rd logit) quantiles; predicted
  flips per layer = mean P(change of the 2nd-3rd gap < -margin) from the pair's own change distribution.
"""
import glob
import json
import os
import sys

import torch

D = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("results/rlstudy_*"))[-1]
NB = 10000
EOS = 2
gen = {}
for f in sorted(glob.glob(os.path.join(D, "gen_*.pt"))):
    g = torch.load(f, weights_only=False)
    tag = os.path.basename(f)[4:-3]  # hf_<setting>, vllm, vllm_bi
    for k, v in g["gen"].items():
        gen[(tag, k)] = v
L = []
w = L.append
J = {"phase0": {}, "phase1": {}}
torch.manual_seed(0)


def fmt(x, ci=None, f="{:.2e}"):
    s = f.format(x)
    return s if ci is None else f"{s} [{f.format(ci[0])}, {f.format(ci[1])}]"


# ---------------------------------------------------------------- Phase 0
w(f"### Section 127, Phase 0: why stock token-by-token decode is not repeatable (`{os.path.basename(D)}`)\n")
w("4 saved sequences (prompt 512 + 128 greedy tokens, from §125), teacher-forced decode, batch 1 and batch 4, "
  "3 runs each. First differing tensor = first of all submodule outputs (in call order) that differs between "
  "two runs of sequence 0. MoE swap alone = our MoE and stock MoE called on the same inputs inside a stock "
  "decode. Decode step = median eager step time after a 512-token prefill.\n")
w("| setting | stock decode repeatable (b1, b4) | first differing tensor | one-pass repeatable | ours = stock decode (b1 / b4) | MoE swap alone, equal calls | stock ms b1 / b4 | ours ms b1 / b4 |")
w("|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(os.path.join(D, "phase0_*.json"))):
    d = json.load(open(f))
    J["phase0"][d["setting"]] = d
    if "error" in d and "repeat_b1" not in d:
        w(f"| {d['setting']} | error: {d['error'][:80]} | | | | | | |")
        continue
    fd = d.get("first_diff")
    fds = "none" if fd is None else f"{fd['module']} (call {fd['call']} of {fd['of_calls']}, max {fd['max_abs']:.2g})"
    eq = " / ".join(str(d.get(f"ours_vs_stock_decode_b{b}", {}).get("equal")) for b in (1, 4))
    sw = " ; ".join(f"{d[k]['decode_equal'] + d[k]['prefill_equal']}/{d[k]['decode_calls'] + d[k]['prefill_calls']}"
                    for k in ("moe_swap_alone_b1", "moe_swap_alone_b4") if k in d)
    t = d.get("decode_step_ms", {})
    tm = lambda a, b: f"{t.get(a, float('nan')):.1f} / {t.get(b, float('nan')):.1f}"
    rep = f"{all(d.get('repeat_b1', [False]))}, {all(d.get('repeat_bN', [False]))}"
    err = f" (error: {d['error'][:60]})" if "error" in d else ""
    w(f"| {d['setting']}{err} | {rep} | {fds} | {d.get('one_pass_repeat')} | {eq} | {sw} | "
      f"{tm('stock_b1_ms', 'stock_b4_ms')} | {tm('ours_b1_ms', 'ours_b4_ms')} |")
chosen = open(os.path.join(D, "chosen.txt")).read().strip().split(": ")[-1] if os.path.exists(os.path.join(D, "chosen.txt")) else "?"
w(f"\nSetting chosen for Phase 1 (cheapest repeatable one): **{chosen}**.\n")


# ---------------------------------------------------------------- helpers
def valid_mask(tokens):
    eos = (tokens == EOS).int()
    before = eos.cumsum(1) - eos  # number of EOS strictly before each position
    return before == 0


def boot_ratio(num, den, idx):
    return (num[idx].sum(1) / den[idx].sum(1).clamp_min(1e-12))


def ci(x):
    return float(x.quantile(0.025)), float(x.quantile(0.975))


def per_prompt(delta, mask):
    a = delta.abs().double() * mask
    r = torch.exp(delta.double())
    k3 = ((r - 1) - delta.double()) * mask
    return {"n": mask.double().sum(1), "abs": a.sum(1), "eq": ((delta == 0) & mask).double().sum(1),
            "k3": k3.sum(1), "clip": (((r - 1).abs() > 0.2) & mask).double().sum(1),
            "tis": ((r > 2) & mask).double().sum(1), "seq": (delta.double() * mask).sum(1)}


METRICS = [("abs", "mean abs delta", 1.0, "{:.2e}"), ("eq", "% tokens equal", 100.0, "{:.1f}"),
           ("k3", "k3 KL", 1.0, "{:.2e}"), ("clip", "% |r-1|>0.2", 100.0, "{:.2f}"), ("tis", "% r>2", 100.0, "{:.3f}")]


def summarize(pp, idx):
    out = {}
    for m, _, scale, _ in METRICS:
        point = float(pp[m].sum() / pp["n"].sum()) * scale
        out[m] = (point, tuple(scale * v for v in ci(boot_ratio(pp[m], pp["n"], idx))))
    s = pp["seq"]
    out["seq_abs"] = (float(s.abs().mean()), ci(s.abs()[idx].mean(1)))
    out["seq_p5_p95"] = (float(s.quantile(0.05)), float(s.quantile(0.95)))
    return out


# ---------------------------------------------------------------- Phase 1
scores = sorted(glob.glob(os.path.join(D, "score_*.pt")))
order = {"stock": 0, "ours": 1, "vllm": 2, "vllm_bi": 3}
figdata = {}
for sf in scores:
    S = torch.load(sf, weights_only=False)
    st = S["setting"]
    stag = "hf_" + st.replace("+", "_")
    J["phase1"][st] = {"T1_repeat_equal": S.get("T1_repeat_equal")}
    w(f"\n### Section 127, Phase 1: setting `{st}` (`{os.path.basename(sf)}`)\n")
    w(f"128 GSM8K test prompts (batch 16) / first 64 (batch 1); trainer T1 = stock one pass, batch 1; T2 = stock "
      f"token-by-token decode, batch 1 (batch-1 temperature-1 seed-0 128-token sets). Tokens after the first EOS "
      f"excluded. Intervals: 95% bootstrap over prompts. T1 run twice bitwise equal: {S.get('T1_repeat_equal')}.\n")
    keys = sorted(S["T1"], key=lambda k: (k[1], k[2], k[3], k[4], order.get(k[0], 9)))

    def src(k):
        return (stag if k[0] in ("stock", "ours") else k[0], k)
    noeos = [k for k in keys if k[0].startswith("vllm") and not bool((gen[src(k)]["tokens"] == EOS).any())]
    if noeos:
        w(f"Note: the vLLM sequences contain no EOS ({len(noeos)} sets): min_tokens = max_tokens makes vLLM suppress "
          f"EOS, so after its answer vLLM keeps writing, and those tokens stay in its rows. This barely affects the "
          f"128-token sets (the Transformers samplers ended before 128 tokens in a few sequences only) but inflates "
          f"the vLLM 512-token rows, which should not be compared with the others.\n")
    w("| batch | mode | seed | tokens | sampler | trainer | prompts / tokens | mean abs delta | % equal | k3 KL | % abs(r-1)>0.2 | % r>2 | mean abs log ratio | log ratio p5 / p95 |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    pps = {}
    for k in keys:
        g = gen.get(src(k))
        if g is None:
            continue
        m = valid_mask(g["tokens"])
        for tname, T in (("T1", S["T1"]), ("T2", S["T2"])):
            if k not in T:
                continue
            pp = per_prompt(T[k] - g["logp"], m)
            n = len(pp["n"])
            idx = torch.randint(0, n, (NB, n))
            s = summarize(pp, idx)
            pps[(k, tname)] = (pp, idx)
            J["phase1"][st][f"{k}|{tname}"] = s
            w(f"| {k[1]} | {k[2]} | {k[3]} | {k[4]} | {k[0]} | {tname} | {n} / {int(pp['n'].sum())} | "
              + " | ".join(fmt(*s[mm], f=ff) for mm, _, _, ff in METRICS)
              + f" | {fmt(*s['seq_abs'], f='{:.3f}')} | {s['seq_p5_p95'][0]:+.3f} / {s['seq_p5_p95'][1]:+.3f} |")
    # paired comparisons on mean |delta| vs T1 (same prompts; ratio-of-sums per resample)
    w("\nPaired differences in mean abs delta vs T1 (same prompts, same resamples):\n")
    w("| batch | mode | seed | tokens | comparison | difference [95% CI] | ratio [95% CI] |")
    w("|---|---|---|---|---|---|---|")
    for k in keys:
        if k[0] != "ours" or (k, "T1") not in pps:
            continue
        a, idx = pps[(k, "T1")]
        for other in ("stock", "vllm", "vllm_bi"):
            ko = (other,) + k[1:]
            if (ko, "T1") not in pps:
                continue
            b = pps[(ko, "T1")][0]
            ra, rb = boot_ratio(a["abs"], a["n"], idx), boot_ratio(b["abs"], b["n"], idx)
            pa, pb = float(a["abs"].sum() / a["n"].sum()), float(b["abs"].sum() / b["n"].sum())
            J["phase1"][st][f"paired|{k}|ours-{other}"] = {"diff": pa - pb, "diff_ci": ci(ra - rb),
                                                          "ratio": pa / pb, "ratio_ci": ci(ra / rb)}
            w(f"| {k[1]} | {k[2]} | {k[3]} | {k[4]} | ours - {other} | {fmt(pa - pb, ci(ra - rb))} | "
              f"{fmt(pa / pb, ci(ra / rb), '{:.3f}')} |")
    # equality of ours and stock samplers
    w("")
    for k in keys:
        if k[0] == "ours":
            a, b = gen.get(src(k)), gen.get(src(("stock",) + k[1:]))
            if a is not None and b is not None:
                same = (a["tokens"] == b["tokens"]).all(1)
                lp = bool(torch.equal(a["logp"], b["logp"])) if bool(same.all()) else False
                w(f"- ours vs stock sampler, batch {k[1]} {k[2]} seed {k[3]} {k[4]} tokens: identical tokens in "
                  f"{int(same.sum())}/{len(same)} sequences; log-probs bitwise equal: {lp}")
    # ---------------- router
    rt1, rt2 = S["T1_router"], S["T2_router"]
    w("\nRouter, temperature-1 seed-0 128-token sets (positions whose input token is before the first EOS):\n")
    w("| batch | pair | prompts | decisions | flips [95% CI] | predicted | layers with flips | layers 0-9 / 10-21 / 22-31 | per-layer corr(pred, actual) |")
    w("|---|---|---|---|---|---|---|---|---|")
    for k in keys:
        if k[2:] != ("sample", 0, 128) or k not in rt1:
            continue
        g = gen.get(src(k))
        m = valid_mask(g["tokens"])[:, :-1]  # input token = generated token t, t < steps-1
        pairs = []
        if g.get("router") is not None:
            pairs.append((f"{k[0]} sampler vs T1", g["router"].float(), rt1[k].float()))
        if k in rt2:
            pairs.append((f"T2 vs T1 ({k[0]} tokens)", rt2[k].float(), rt1[k].float()))
        for label, A, B in pairs:
            n, nl = A.shape[0], A.shape[1]
            mm = m[:, None, :].expand(n, nl, -1)
            ta = A.topk(2, -1).indices.sort(-1).values
            tb = B.topk(2, -1).indices.sort(-1).values
            flip = (ta != tb).any(-1) & mm  # [n, layer, pos]
            cnt = mm.double().sum(2)  # [n, layer]
            fl = flip.double().sum(2)
            idx = torch.randint(0, n, (NB, n))
            tot = boot_ratio(fl.sum(1), cnt.sum(1), idx)
            per_layer = fl.sum(0) / cnt.sum(0)
            per_layer_ci = [ci(fl[idx, l].sum(1) / cnt[idx, l].sum(1)) for l in range(nl)]
            base = B.sort(-1, descending=True)
            marg = base.values[..., 1] - base.values[..., 2]
            change = (A.gather(-1, base.indices[..., 1:2]) - A.gather(-1, base.indices[..., 2:3]))[..., 0] - marg
            pred = []
            for l in range(nl):
                sel = mm[:, l]
                cz = change[:, l][sel].sort().values
                pred.append(float((torch.searchsorted(cz, -marg[:, l][sel]).double() / max(len(cz), 1)).mean()))
            actual = float(fl.sum() / cnt.sum())
            name = f"b{k[1]} {label}"
            J["phase1"][st][f"router|{name}"] = {"flips": actual, "ci": ci(tot), "pred": sum(pred) / nl,
                                                 "per_layer": per_layer.tolist(), "per_layer_ci": per_layer_ci,
                                                 "per_layer_pred": pred, "decisions": int(cnt.sum()),
                                                 "equal": bool(torch.equal(A, B))}
            figdata.setdefault(st, {})[name] = J["phase1"][st][f"router|{name}"]
            pt, at = torch.tensor(pred), per_layer
            J["phase1"][st][f"router|{name}"]["pred_actual_corr"] = float(torch.corrcoef(torch.stack([pt, at.float()]))[0, 1])
            J["phase1"][st][f"router|{name}"]["thirds"] = [float(fl[:, a:b].sum() / cnt[:, a:b].sum()) for a, b in ((0, 10), (10, 22), (22, nl))]
            w(f"| {k[1]} | {label} | {n} | {int(cnt.sum())} | {100 * actual:.3f}% [{100 * ci(tot)[0]:.3f}, "
              f"{100 * ci(tot)[1]:.3f}] | {100 * sum(pred) / nl:.3f}% | {int((per_layer > 0).sum())}/{nl} | "
              + " / ".join(f"{100 * x:.2f}%" for x in J["phase1"][st][f"router|{name}"]["thirds"])
              + f" | {J['phase1'][st][f'router|{name}']['pred_actual_corr']:.3f} |")
    ref = rt1.get(("stock", 16, "sample", 0, 128))
    if ref is not None:
        mg = ref.float().sort(-1, descending=True).values
        mg = (mg[..., 1] - mg[..., 2]).flatten()
        w("\nRouter margin (2nd - 3rd logit, T1, stock batch-16 seed-0 sequences, all positions): quantiles "
          + ", ".join(f"q{q:g} {float(mg.quantile(q)):.4f}" for q in (0.01, 0.05, 0.1, 0.5))
          + f"; below 0.01 / 0.05: {100 * float((mg < 0.01).double().mean()):.2f}% / {100 * float((mg < 0.05).double().mean()):.2f}%.")
    # figure data: delta CDFs
    figdata.setdefault(st, {})["cdf"] = {}
    for k in keys:
        if k[1:] == (16, "sample", 0, 128):
            g = gen.get(src(k))
            figdata[st]["cdf"][k[0]] = (S["T1"][k] - g["logp"])[valid_mask(g["tokens"])].abs()
    figdata[st]["seq"] = {k[0]: pps[(k, "T1")][0]["seq"] for k in keys
                          if k[1:] == (16, "sample", 0, 128) and (k, "T1") in pps}

open(os.path.join(D, "rlstudy.md"), "w").write("\n".join(L) + "\n")
json.dump(J, open(os.path.join(D, "rlstudy_summary.json"), "w"), indent=1, default=str)
print("\n".join(L))

# ---------------------------------------------------------------- figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sets = list(figdata)
fig, axes = plt.subplots(len(sets), 4, figsize=(19, 4.2 * len(sets)), squeeze=False)
colors = {"stock": "C0", "ours": "C1", "vllm": "C2", "vllm_bi": "C3"}
for r, st in enumerate(sets):
    fd = figdata[st]
    ax = axes[r][0]
    for s, d in fd.get("cdf", {}).items():
        d = d.sort().values
        ax.plot(d.clamp_min(1e-8).numpy(), torch.linspace(0, 1, len(d)).numpy(), label=s, color=colors.get(s))
    ax.set_xscale("log")
    ax.set_xlabel("|T1 - sampler| log-prob per token (floor 1e-8)")
    ax.set_ylabel("share of tokens")
    ax.set_title(f"[{st}] per-token mismatch, batch 16, T=1", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[r][1]
    seq = fd.get("seq", {})
    if seq:
        ax.boxplot([v.numpy() for v in seq.values()], tick_labels=list(seq), showfliers=True)
    ax.set_ylabel("sequence log importance ratio (T1 - sampler)")
    ax.set_title(f"[{st}] per-sequence log ratio, 128 prompts", fontsize=9)
    ax.grid(alpha=0.3)
    ax = axes[r][2]
    for name, d in fd.items():
        if name in ("cdf", "seq"):
            continue
        y = torch.tensor(d["per_layer"]) * 100
        lo = torch.tensor([c[0] for c in d["per_layer_ci"]]) * 100
        hi = torch.tensor([c[1] for c in d["per_layer_ci"]]) * 100
        ax.plot(range(len(y)), y.numpy(), marker=".", label=name)
        ax.fill_between(range(len(y)), lo.numpy(), hi.numpy(), alpha=0.2)
    ax.set_xlabel("layer")
    ax.set_ylabel("top-2 expert set differs (%)")
    ax.set_title(f"[{st}] router flips per layer (95% CI)", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    ax = axes[r][3]
    mx = 0
    for name, d in fd.items():
        if name in ("cdf", "seq"):
            continue
        p, a = [100 * x for x in d["per_layer_pred"]], [100 * x for x in d["per_layer"]]
        ax.scatter(p, a, s=12, label=name)
        mx = max([mx] + p + a)
    ax.plot([0, mx], [0, mx], "k--", lw=0.8)
    ax.set_xlabel("predicted flips per layer (%)")
    ax.set_ylabel("actual flips per layer (%)")
    ax.set_title(f"[{st}] margin model calibration", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
fig.tight_layout()
os.makedirs("results/plots", exist_ok=True)
fig.savefig("results/plots/rl_study_h200.png", dpi=150)
print("Saved results/plots/rl_study_h200.png")
