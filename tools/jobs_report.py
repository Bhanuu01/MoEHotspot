"""Tables of the December 17-18 jobs from their raw CSV files (log sections 130-133).

Every cell is the median over processes of each process's median. Writes tables.md into the folders
of the three jobs; tools/make_numbers.py includes them in results/NUMBERS.md.

Usage: python tools/jobs_report.py
"""
import csv
import glob
import os
import re
import statistics
from collections import defaultdict

NAMES = {"stock-default": "stock", "stock-default+dyn": "stock, dynamic KV", "stock-grouped_mm+graph": "stock + graph",
         "stock-grouped_mm+graph+xkv": "stock + graph, expanded KV", "ours+graph": "ours",
         "ours+graph+xkv": "ours, expanded KV", "ours+graph+fkv": "ours, folded KV",
         "generate": "`generate()` as shipped", "generate+grouped": "`generate()`, grouped_mm kept",
         "generate+sonicmoe": "`generate()`, SonicMoE (untuned)", "generate+moehotspot": "`generate()` after `patch()`",
         "moehotspot": "`moehotspot.generate`", "moehotspot+fkv": "`moehotspot.generate`, folded KV"}


def canonical(name):
    """The scripts' names for our kernels (two generations) and the order of their options, unified."""
    base, *options = name.replace("hybrid@adaptive-all-fused/128", "ours").split("+")
    if base == "moehotspot" and "graph" in options:
        base = "ours"
    return "+".join([base, *sorted(options, key=lambda o: (o != "graph", o))])


def read(pattern):
    """{(prompt, batch): {implementation: [one row per process]}}"""
    table = defaultdict(lambda: defaultdict(list))
    for path in sorted(glob.glob(pattern)):
        for row in csv.DictReader(open(path)):
            prompt = row["prompt_length"] or re.search(r"_p(\d+)_", path).group(1)  # failed rows lack it
            table[int(prompt), int(row["batch"])][canonical(row["implementation"])].append(row)
    return table


def cell(rows, column="tpot_ms"):
    values = [float(r[column]) for r in rows or [] if r["status"] == "ok" and r[column]]
    if not values:
        return ("out of memory" if rows and all("memory" in r["status"].lower() for r in rows)
                else "-"), None
    middle = statistics.median(values)
    return f"{middle:.2f}", middle


def implementations(table):
    found = {name for point in table.values() for name in point}
    unknown = found - set(NAMES)
    assert not unknown, unknown
    return [name for name in NAMES if name in found]


def speed_table(pattern, title, stock, ours):
    """The last column is the fastest stock variant over the fastest of ours, at that point."""
    table = read(pattern)
    if not table:
        return []
    impls = implementations(table)
    counts = {len(rows) for point in table.values() for rows in point.values()}
    lines = [f"#### {title}", "", f"ms per output token after the first; processes per cell: {min(counts)}"
             + (f"-{max(counts)}" if len(counts) > 1 else "") + ".", "",
             "| prompt | batch | " + " | ".join(NAMES[i] for i in impls) + " | fastest stock / fastest ours |",
             "|---|---|" + "---|" * (len(impls) + 1)]
    for (prompt, batch), point in sorted(table.items()):
        cells = {i: cell(point.get(i)) for i in impls}
        base, best = (min((cells[i][1] for i in group if i in cells and cells[i][1]), default=None)
                      for group in (stock, ours))
        ratio = f"{base / best:.2f}x" if base and best else "-"
        lines.append(f"| {prompt} | {batch} | " + " | ".join(cells[i][0] for i in impls) + f" | {ratio} |")
    return lines + [""]


def same_tokens(pattern, title):
    """In how many of the runs an implementation gave exactly the reference's tokens."""
    table = read(pattern)
    same, runs = defaultdict(int), defaultdict(int)
    for point in table.values():
        for name, rows in point.items():
            for r in rows:
                if r["status"] == "ok" and r["tokens_match_reference"] in ("True", "False"):
                    runs[name] += 1
                    same[name] += r["tokens_match_reference"] == "True"
    if not runs:
        return []
    return [f"{title}: " + ", ".join(f"{NAMES[n]} {same[n]}/{runs[n]}" for n in NAMES if n in runs) + ".", ""]


def against_vllm(ours, vllm, text, impls):
    """Each of our implementations next to vLLM; the range over vLLM's processes shows how repeatable it is."""
    a, b = read(ours), read(vllm)
    lines = [f"#### Against the vLLM engine, {text} text, same prompt token ids", "",
             "ms per output token after the first, median over processes (vLLM: lowest-highest process).", "",
             "| prompt | batch | " + " | ".join(NAMES[i] for i in impls) + " | vLLM 0.35 | "
             + " | ".join(f"{NAMES[i]} / vLLM" for i in impls) + " |", "|---|---|" + "---|" * (2 * len(impls) + 1)]
    for point in sorted(b):
        rows = b[point]["vllm"]
        (vtext, y), each = cell(rows), [float(r["tpot_ms"]) for r in rows]
        cells = [cell(a[point][i]) for i in impls]
        lines.append(f"| {point[0]} | {point[1]} | " + " | ".join(c[0] for c in cells)
                     + f" | {vtext} ({min(each):.2f}-{max(each):.2f}) | "
                     + " | ".join(f"{c[1] / y:.2f}x" if c[1] else "-" for c in cells) + " |")
    return lines + [""]


def write(folder, lines):
    if os.path.isdir(folder):
        open(os.path.join(folder, "tables.md"), "w").write("\n".join(lines).strip() + "\n")
        print("wrote", folder)


OURS = ["ours+graph", "ours+graph+xkv", "ours+graph+fkv"]
STOCK = ["stock-default", "stock-default+dyn", "stock-grouped_mm+graph", "stock-grouped_mm+graph+xkv"]
SHIPPED = ["generate", "generate+grouped"]
GENERATE = ["moehotspot", "moehotspot+fkv"]
M, V, Q = "results/mixtral_26981673", "results/vllm_27023081", "results/qwen_27024312"

mixtral = speed_table(f"{M}/realtext/ours_*.csv", "Mixtral, real text (GSM8K), our static-cache loop", STOCK, OURS)
mixtral += same_tokens(f"{M}/realtext/ours_*.csv", "Runs whose tokens equal stock's (default attention backend)")
for backend, label in (("efficient", "attention pinned to one backend"), ("default", "default attention backend")):
    mixtral += speed_table(f"{M}/kvexp/speed_{backend}_*.csv", f"Mixtral, KV caches, filler text, {label}",
                           STOCK, OURS)
    mixtral += same_tokens(f"{M}/kvexp/speed_{backend}_*.csv", "Runs whose tokens equal stock's")
for text in ("filler", "real"):
    mixtral += speed_table(f"{M}/generate/generate_{text}_*.csv", f"Mixtral, ordinary `generate()`, {text} text", SHIPPED, GENERATE)
write(M, mixtral)
write(V, against_vllm(f"{M}/realtext/ours_*.csv", f"{V}/realtext/vllm_*.csv", "real", ["ours+graph"]))
qwen = []
for text in ("real", "filler"):
    qwen += speed_table(f"{Q}/speed/speed_{text}_*.csv", f"Qwen3-30B-A3B, {text} text, our static-cache loop", STOCK, OURS)
    qwen += same_tokens(f"{Q}/speed/speed_{text}_*.csv", "Runs whose tokens equal stock's (default attention backend)")
for text in ("real", "filler"):
    qwen += speed_table(f"{Q}/generate/generate_{text}_*.csv", f"Qwen3-30B-A3B, ordinary `generate()`, {text} text", SHIPPED, GENERATE)
qwen += against_vllm(f"{Q}/speed/speed_filler_*.csv", f"{Q}/generate/vllm_*.csv", "filler", ["ours+graph", "ours+graph+fkv"])
write(Q, qwen)
