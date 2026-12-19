"""Tables for the comparison with tuned SonicMoE and tuned vLLM kernels (jobs/queue15).

    python tools/fair_report.py results/fair_<job>

Reads <model>_transformers_r<n>.json and <model>_vllm_r<n>.json (moe_layer_fair_bench.py), and
<model>_generate_r<n>.csv and <model>_loop_r<n>.csv (the two decode benchmarks); writes fair.md there.
A ratio is the other kernel's time over ours from the same numbered process, so above 1 ours is
faster. Per layer it is the median over the processes; the table gives the range over the layers.
"""
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

OURS = "moehotspot"
TUNED_CUTEDSL = ("vllm-cutedsl-engine", "vllm-cutedsl-tuned")
COLUMNS = (("grouped_mm", "stock"), ("sonicmoe", "SonicMoE, tuned"), ("vllm-triton", "vLLM Triton"),
           ("vllm-cutedsl", "vLLM CuteDSL, tuned"), ("vllm-cutedsl-untuned", "vLLM CuteDSL, untuned"))
MODELS = {"mixtral": "Mixtral-8x7B", "qwen": "Qwen3-30B-A3B"}


def load_layers(folder, model):
    """{(batch, layer): {implementation: {process: us}}}; every process must hold the same points."""
    times, points = defaultdict(lambda: defaultdict(dict)), {}
    for environment in ("transformers", "vllm"):
        for path in sorted(folder.glob(f"{model}_{environment}_r*.json")):
            process = int(path.stem.rsplit("_r", 1)[1])
            rows = json.loads(path.read_text())["rows"]
            points[environment, process] = {(r["batch"], r["layer"], r["implementation"]) for r in rows}
            for row in rows:
                times[row["batch"], row["layer"]][row["implementation"]][process] = row["us"]
    for environment in ("transformers", "vllm"):
        runs = {process: p for (e, process), p in points.items() if e == environment}
        if len({frozenset(p) for p in runs.values()}) > 1:
            raise ValueError(f"{model}, {environment}: the processes measured different points")
    processes = [{process for (e, process) in points if e == env} for env in ("transformers", "vllm")]
    if processes[0] != processes[1]:
        raise ValueError(f"{model}: processes {processes[0]} and {processes[1]} do not pair up")
    for point in times.values():  # the better of the two tuned ways, chosen per process for vLLM's benefit
        if all(name in point for name in TUNED_CUTEDSL):
            point["vllm-cutedsl"] = {p: min(point[name][p] for name in TUNED_CUTEDSL)
                                     for p in point[TUNED_CUTEDSL[0]]}
    return times


def verdict(ratios):
    """One word for all processes and layers together, only when they agree."""
    if min(ratios) > 1:
        return "ours faster"
    return "ours slower" if max(ratios) < 1 else "mixed"


def compare_layers(times):
    """{batch: {implementation: (mean us over layers, [ratio per layer], verdict)}}"""
    table = defaultdict(dict)
    for batch in sorted({b for b, _ in times}):
        layers = [times[b, i] for b, i in sorted(times) if b == batch]
        for name in {n for point in layers for n in point}:
            ratios = [{p: point[name][p] / point[OURS][p] for p in point[OURS]} for point in layers]
            table[batch][name] = (
                statistics.mean(statistics.median(point[name].values()) for point in layers),
                [statistics.median(r.values()) for r in ratios],
                verdict([v for r in ratios for v in r.values()]))
    return table


def layer_table(table):
    lines = ["| batch | ours, us | " + " | ".join(f"{title}, us (ratio)" for _, title in COLUMNS) + " |",
             "|" + "---|" * (len(COLUMNS) + 2)]
    for batch, entry in table.items():
        cells = [f"{entry[OURS][0]:.1f}"]
        for name, _ in COLUMNS:
            if name not in entry:
                cells.append("-")
                continue
            mean, ratios, word = entry[name]
            cells.append(f"{mean:.1f} ({min(ratios):.2f}-{max(ratios):.2f}, {word})")
        lines.append(f"| {batch} | " + " | ".join(cells) + " |")
    return lines


def decode_table(folder, pattern):
    """Median ms per token over the processes: one row per batch, one column per implementation."""
    values, order, count = defaultdict(list), [], 0
    for path in sorted(folder.glob(pattern)):
        count += 1
        with open(path) as handle:
            for row in csv.DictReader(handle):
                name = row["implementation"]
                if name not in order:
                    order.append(name)
                values[int(row["batch"]), name].append(
                    float(row["tpot_ms"]) if row["status"] == "ok" else None)
    if not values:
        return []
    source = f"Median of {count} processes" if count > 1 else "One process"
    lines = [f"{source}, ms per output token after the first:", "",
             "| batch | " + " | ".join(order) + " |", "|" + "---|" * (len(order) + 1)]
    for batch in sorted({b for b, _ in values}):
        cells = []
        for name in order:
            times = values[batch, name]
            if len(times) != count:
                raise ValueError(f"{pattern}: batch {batch}, {name} is missing in a process")
            failed = sum(t is None for t in times)
            cells.append(f"{statistics.median(times):.2f}" if not failed else f"failed {failed}/{count}")
        lines.append(f"| {batch} | " + " | ".join(cells) + " |")
    return lines


def tuning_lines(folder, model):
    """What proves that each kernel was tuned, from the tools' own records."""
    lines = []
    for path in sorted(folder.glob(f"{model}_transformers_r*.json"))[-1:]:
        records = json.loads(path.read_text())["sonicmoe_records"]
        lines.append(f"SonicMoE: {len(records)} tunings, {sum(r['failed'] for r in records)} of "
                     f"{sum(r['candidates'] for r in records)} candidates failed; its slowest candidate takes "
                     f"{statistics.median(r['slowest_ms'] / r['best_ms'] for r in records):.2f}x the chosen "
                     "one (median).")
    for path in sorted(folder.glob(f"{model}_vllm_r*.json"))[-1:]:
        for name, found in json.loads(path.read_text())["lookups"].items():
            lines.append(f"{name}: {found['hits']} lookups found a tuned setting, {found['misses']} did not.")
    return lines


def report(folder):
    out = ["# Tuned SonicMoE and tuned vLLM kernels against ours", "", __doc__.split("\n\n")[2].strip(), ""]
    for model, title in MODELS.items():
        if list(folder.glob(f"{model}_transformers_r*.json")):
            out += [f"## {title}: one expert layer, real decode calls", "",
                    *layer_table(compare_layers(load_layers(folder, model))), "",
                    *tuning_lines(folder, model), ""]
        for kind, text in (("generate", "`model.generate()`"), ("loop", "our static-cache loop, CUDA graph")):
            lines = decode_table(folder, f"{model}_{kind}_r*.csv")
            if lines:
                out += [f"## {title}: {text}", "", *lines, ""]
    return "\n".join(out)


if __name__ == "__main__":
    target = Path(sys.argv[1])
    (target / "fair.md").write_text(report(target))
    print(f"wrote {target / 'fair.md'}")
