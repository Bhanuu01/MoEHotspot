"""Tables of one jobs/consistency.sh run: equality suites, speed, error against FP64.

Usage: python3 tools/consistency_report.py <folder with the json files> [title]   -> <folder>/consistency.md
"""
import json
import os
import statistics
import sys
from collections import defaultdict

ORDER = ["stock", "minimal", "grouped", "kernels"]


def table(head, rows):
    return ["| " + " | ".join(map(str, r)) + " |" for r in (head, ["---"] * len(head), *rows)] + [""]


def load(folder, name):
    path = os.path.join(folder, name)
    return json.load(open(path)) if os.path.exists(path) else None


def equality(runs):
    """One column per run; a cell is sequences whose logits and router logits are all equal / sequences."""
    names = list(dict.fromkeys(suite for run in runs.values() for suite in run["suites"]))
    short = lambda s: s.split(", batches of")[0] + ", batched" + s.split(", batches of", 1)[1].lstrip(" 0123456789") \
        if ", batches of" in s else s
    rows = defaultdict(dict)
    for label, run in runs.items():
        for suite in names:
            if suite in run["suites"]:
                c = run["suites"][suite]
                rows[short(suite)][label] = f"{min(c['logits_equal'], c['router_equal'])}/{c['sequences']}"
    return table(["computed as", *runs], [[suite, *(cells.get(l, "-") for l in runs)] for suite, cells in rows.items()])


def speed(runs, what, size, value):
    cells = defaultdict(list)
    for run in runs:
        for r in run["results"]:
            if r["what"] == what:
                cells[r[size], r["mode"], r.get("moehotspot_experts", False)].append(r[value])
    sizes = sorted({k[0] for k in cells})
    columns = [(m, e) for e in (False, True) for m in ORDER if any((s, m, e) in cells for s in sizes)]
    rows = []
    for s in sizes:
        base = statistics.median(cells[s, "stock", False])
        row = [s]
        for m, e in columns:
            ms = statistics.median(cells[s, m, e])
            row.append(f"{ms:.2f}" if (m, e) == ("stock", False) else f"{ms:.2f} ({ms / base:.2f}x)")
        rows.append(row)
    names = [m + (" + our experts" if e else "") for m, e in columns]
    return table(["tokens" if size == "length" else size, *names], rows)


def accuracy(run):
    cells = defaultdict(list)
    for r in run["rows"]:
        for kernel in ("stock", "grouped_mm", "ours"):
            if kernel in r:
                cells[r["operation"], kernel].append(r[kernel])
    rows = []
    for op in dict.fromkeys(r["operation"] for r in run["rows"]):
        row = [op]
        for kernel in ("stock", "grouped_mm", "ours"):
            e = cells.get((op, kernel))
            row.append(f"{statistics.mean(x['mean'] for x in e):.4e} / {max(x['max'] for x in e):.4e}" if e else "-")
        rows.append(row)
    return table(["operation", "stock", "grouped_mm", "ours"], rows)


def report(folder, title):
    lines = [f"#### {title}", ""]
    exact = {label: run for label, name in (("stock (control)", "control"), ("minimal", "exact_minimal"),
                                            ("grouped", "exact_grouped"), ("kernels", "exact_kernels"),
                                            ("kernels, batch 64", "exact_kernels_b64"),
                                            ("kernels, 276-955 tokens", "exact_kernels_276to955"),
                                            ("kernels, about 2,050 tokens", "exact_kernels_long"))
             if (run := load(folder, name + ".json"))}
    if exact:
        lines += ["Sequences bit-equal to the same mode's one-pass forward (logits and all router logits).", ""]
        lines += equality(exact)
        rows = [[label, name, f"{c['top1_logprob_gap_mean']:.3g}", f"{c['top1_logprob_gap_max']:.3g}", f"{c['kl_mean']:.3g}"]
                for label, run in exact.items() for name, c in run["distance"].items()]
        lines += ["Distance between forwards: log-prob of the reference's most likely token, and KL.", ""]
        lines += table(["run", "pair", "mean gap", "largest gap", "mean KL"], rows)
    speeds = [r for i in range(1, 10) if (r := load(folder, f"speed_r{i}.json"))]
    if speeds:
        lines += [f"One pass, ms (processes: {len(speeds)}; in brackets, time / stock's).", ""]
        lines += speed(speeds, "one pass", "length", "ms")
        if any(r["what"] == "decode" for run in speeds for r in run["results"]):
            lines += [f"Decoding from a CUDA graph, prompt 128, ms per token (processes: {len(speeds)}).", ""]
            lines += speed(speeds, "decode", "batch", "ms_per_token")
    if run := load(folder, "accuracy.json"):
        lines += ["Relative error of a row against FP64, mean / largest, over three layers.", ""] + accuracy(run)
    return "\n".join(lines).strip() + "\n"


if __name__ == "__main__":
    out = os.path.join(sys.argv[1], "consistency.md")
    open(out, "w").write(report(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.basename(sys.argv[1])))
    print("wrote", out)
