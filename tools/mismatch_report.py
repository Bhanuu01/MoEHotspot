"""Tables and figure of the one-pass vs decode breakdown (moe_mismatch_components.py).

Usage: python tools/mismatch_report.py <components.pt> [<second file with reference arms>] --out <folder>

The mismatch of a configuration is the mean absolute log-prob difference to T2 over the tokens up to
the first EOS. Single components are reported as "switched alone" and "all but this one": effects
saturate through the layers, so shares of the total are not reported. Intervals: 95% bootstrap over
prompts (10,000 resamples), paired between configurations.
"""
import argparse
import json
import os

import torch

RESAMPLES = 10_000
FACTORS = ("attn", "dense", "router", "experts", "norm")
LABELS = {"none": "one pass (nothing switched)", "attn": "attention", "dense": "dense layers", "router": "router",
          "experts": "experts", "norm": "norms", "qkv": "q, k, v projections", "o": "output projection", "head": "lm_head"}


def before_eos(tokens, eos):
    """True up to and including the first EOS."""
    ended = torch.isin(tokens, torch.tensor(eos)).int()
    return ended.cumsum(1) - ended == 0


class Study:
    def __init__(self, path, seed=0):
        self.data = torch.load(path, weights_only=False)
        self.mask = before_eos(self.data["tokens"], self.data["eos"])
        self.t2 = self.data["t2_logp"].double()
        n = len(self.mask)
        self.resample = torch.randint(n, (RESAMPLES, n), generator=torch.Generator().manual_seed(seed))

    def ratio(self, numerator, denominator):
        """Ratio of sums over prompts with its interval."""
        samples = numerator[self.resample].sum(1) / denominator[self.resample].sum(1)
        return (float(numerator.sum() / denominator.sum()), *(float(samples.quantile(q)) for q in (0.025, 0.975)))

    def signed(self, name):
        """Log-prob differences to T2; for the repeated one pass, to the first one."""
        against = self.data["results"]["none"]["logp"].double() if name == "repeat-T1" else self.t2
        return self.data["results"][name]["logp"].double() - against

    def difference(self, name):
        return self.signed(name).abs() * self.mask

    def summary(self, name):
        r, mask = self.data["results"][name], self.mask
        delta, count = self.difference(name), mask.double().sum(1)
        flips, rows = r["flips"].double(), mask[:, :-1].double()  # flips: [prompt, layer, position]
        layers = flips.shape[1]
        values = delta[mask]
        signed = self.signed(name)[mask]
        return {
            "mean": self.ratio(delta.sum(1), count),
            "kl": self.ratio((r["kl"] * mask).sum(1), count),
            "equal": self.ratio(((delta == 0) & mask).double().sum(1), count),
            "top1": self.ratio((~r["top1"] & mask).double().sum(1), count),
            "flips": self.ratio((flips * rows[:, None]).sum((1, 2)), rows.sum(1) * layers),
            "p99": float(values.quantile(0.99)), "max": float(values.max()),
            "outside_half_to_two": float((signed.abs() > torch.tensor(2.0).log()).double().mean()),
            "closed": sum(a and b for a, b in zip(r["logits_equal"], r["router_equal"])), "prompts": len(mask),
            "flips_per_layer": ((flips * rows[:, None]).sum((0, 2)) / rows.sum()).tolist()}

    def relative(self, name, base="none"):
        """Paired ratio of the mean absolute difference to the base's."""
        return self.ratio(self.difference(name).sum(1), self.difference(base).sum(1))


def interval(x, scale=1.0, digits=2, kind="f"):
    return "{:.{d}{k}} [{:.{d}{k}}, {:.{d}{k}}]".format(*(v * scale for v in x), d=digits, k=kind)


def describe(name):
    if name.startswith("only-"):
        return LABELS[name[5:]] + " alone"
    if name.startswith("all-but-"):
        return "all but " + LABELS[name[8:]]
    parts = name.split("+")
    if len(parts) == len(FACTORS):
        return "everything"
    if len(parts) == len(FACTORS) - 1:
        return "all but " + next(LABELS[f] for f in FACTORS if f not in parts)
    return " + ".join(LABELS.get(p, p) for p in parts)


def table(study, names, label=describe):
    lines = ["| switched to decode arithmetic | mean abs log-prob difference | relative to one pass | tokens bit-equal % | "
             "KL(decode, this) | top-1 differs % | routing flips % | p99 | max | ratio outside 0.5-2 % | prompts all bits equal |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in names:
        s = study.summary(name)
        rel = interval(study.relative(name)) if "none" in study.data["results"] else "-"
        lines.append(f"| {label(name)} | {interval(s['mean'], kind='e')} | {rel} | {interval(s['equal'], 100, 1)} | "
                     f"{interval(s['kl'], kind='e')} | {interval(s['top1'], 100)} | {interval(s['flips'], 100)} | "
                     f"{s['p99']:.3f} | {s['max']:.2f} | {100 * s['outside_half_to_two']:.2f} | {s['closed']}/{s['prompts']} |")
    return lines


ARMS = {"repeat-T1": "one pass twice", "repeat-T2": "decoding twice", "T2-ulp": "decoding, one embedding element moved one BF16 step",
        "T1-replay": "one pass with decoding's expert choices forced"}


def figure(study, path, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    everything = "+".join(FACTORS)
    rows = [("one pass", "none")] + [(f"{LABELS[f]} only", f) for f in FACTORS] \
        + [(f"all but {LABELS[f]}", "+".join(x for x in FACTORS if x != f)) for f in FACTORS] + [("everything", everything)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True, constrained_layout=True)
    colors = ["#555555"] + ["#2a78d6"] * len(FACTORS) + ["#eb6834"] * len(FACTORS) + ["#008300"]
    for ax, key, scale, title in ((axes[0], "mean", 1, "mean |log-prob difference| to decoding"),
                                  (axes[1], "flips", 100, "expert choices that differ, %")):
        for i, ((_, name), color) in enumerate(zip(rows, colors)):
            mid, low, high = (scale * v for v in study.summary(name)[key])
            ax.barh(i, mid, color=color, height=0.65)
            ax.plot([low, high], [i, i], color="black", lw=1)
            ax.annotate(f"{mid:.3g}", (high, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
        ax.set_title(title, fontsize=10, loc="left")
        ax.margins(x=0.15)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(rows)), [label for label, _ in rows])
    axes[0].invert_yaxis()
    fig.suptitle(f"One-pass forward with parts switched to decode arithmetic, {model}", fontsize=11, x=0.01, ha="left")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("components")
    ap.add_argument("arms", nargs="?", help="a run of the same sequences that has the reference arms")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    study = Study(args.components)
    model = os.path.basename(study.data["model"])
    single = list(FACTORS)
    but_one = ["+".join(x for x in FACTORS if x != f) for f in FACTORS]
    pairs = [n for n in study.data["configs"] if len(n.split("+")) == 2]
    projections = [n for n in study.data["configs"] if n.startswith(("only-", "all-but-"))]
    out = [f"### {model}: which part of the one-pass forward differs from decoding?", "",
           f"{len(study.mask)} GSM8K sequences, {int(study.mask.sum())} tokens up to the first EOS, {study.data['env']['gpu']}, "
           f"attention backend pinned. T2 equals the sampler's own log-probs bit for bit: "
           f"{bool(torch.equal(study.data['t2_logp'], study.data['sampler_logp']))}. Intervals: 95% bootstrap over prompts. "
           "Effects saturate, so they do not add up.", ""]
    out += table(study, ["none", *single, *but_one, "+".join(FACTORS)])
    out += ["", "Pairs, and the dense projections one at a time:", ""] + table(study, pairs + projections)
    arms = Study(args.arms) if args.arms else study
    names = [a for a in ARMS if a in arms.data["results"]]
    if names:
        assert torch.equal(arms.data["tokens"], study.data["tokens"]) and torch.equal(arms.t2, study.t2)
        out += ["", "Reference arms:", ""] + table(arms, names, ARMS.get)
    os.makedirs(args.out, exist_ok=True)
    open(os.path.join(args.out, "components.md"), "w").write("\n".join(out) + "\n")
    summaries = {n: study.summary(n) for n in study.data["configs"]} | {n: arms.summary(n) for n in names}
    json.dump({"model": model, "env": study.data["env"], "summaries": summaries,
               "seconds": {k: sorted(v)[len(v) // 2] for k, v in study.data["seconds"].items()}},
              open(os.path.join(args.out, "components.json"), "w"), indent=1)
    figure(study, os.path.join(args.out, "components.png"), model)
    print("\n".join(out))


if __name__ == "__main__":
    main()
