"""Tables of jobs/run_olmoe_full.sbatch: time per output token, to the first token and in total, against the fastest stock setting.

Every number is the median over the processes (files ..._r1, _r2, _r3) of each process' median; brackets give the lowest and
highest process. "Fastest stock" is chosen at each point from all stock settings that ran. "In each process" is the same ratio
within one process at a time, lowest and highest: a machine that slows down between processes moves the times, not these.

Usage: python3 tools/full_setup_report.py h200=<folder> a100=<folder> l40s=<folder> --out <folder>   -> full_setup.md, .json
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics

LOOP_STOCK = ("stock-default", "stock-grouped_mm", "stock-grouped_mm+graph", "stock-switched+graph")
LOOP_OURS = ("moehotspot", "moehotspot+graph")
GENERATE_STOCK = ("generate", "generate+grouped")
GENERATE_OURS = ("generate+moehotspot", "generate+moehotspot+rows512", "moehotspot", "moehotspot+rows512", "moehotspot+fkv")


def read(folder, pattern, first):
    """{(prompt, batch): {implementation: {"tpot": [per process], "first": [...], "total": [...]}}};
    implementations whose rows failed are listed under "failed"."""
    table = {}
    for path in sorted(glob.glob(os.path.join(folder, pattern))):
        found = re.search(r"_p(\d+)_r\d+\.csv$", path)
        for row in csv.DictReader(open(path)):
            key = int(found[1]) if found else int(row.get("prompt_length") or 128), int(row["batch"])
            if row.get("status") != "ok":
                table.setdefault(key, {}).setdefault("failed", set()).add(row["implementation"])
                continue
            entry = table.setdefault(key, {}).setdefault(row["implementation"], {"tpot": [], "first": [], "total": []})
            entry["tpot"].append(float(row["tpot_ms"]))
            entry["first"].append(float(row[first]))
            entry["new_tokens"] = int(row.get("new_tokens") or 64)
            if row.get("total_s"):
                entry["total"].append(float(row["total_s"]))
    return table


def best(cell, names, column):
    """(name, median) of the fastest of `names` here, or None."""
    found = [(statistics.median(cell[n][column]), n) for n in names if n in cell]
    return (min(found)[1], min(found)[0]) if found else None


def per_process(cell, stock, ours, column):
    """(lowest, highest) ratio of fastest stock to our fastest within one process, or None if a process has gaps."""
    s, o = ([cell[n][column] for n in names if n in cell] for names in (stock, ours))
    if not s or not o or len({len(v) for v in s + o}) != 1:
        return None
    ratios = [min(a) / min(b) for a, b in zip(zip(*s), zip(*o))]
    return min(ratios), max(ratios)


def show(values):
    return f"{statistics.median(values):.2f} ({min(values):.2f}-{max(values):.2f})"


def section(table, title, stock, ours, column="tpot", vllm=None):
    """Markdown lines and records: one row per point, ratio above 1 = ours is faster."""
    names = [n for n in (*stock, *ours) if any(n in cell for cell in table.values())]
    lines = [title, "", "| prompt | batch | " + " | ".join(names) + " | fastest stock / ours | in each process |" + (" vLLM | ours / vLLM |" if vllm else ""),
             "|---|---|" + "---|" * (len(names) + 2 + 2 * bool(vllm))]
    records = []
    for point, cell in sorted(table.items()):
        s, o = best(cell, stock, column), best(cell, ours, column)
        ratio, within = s[1] / o[1] if s and o else None, per_process(cell, stock, ours, column)
        row = [*map(str, point), *(show(cell[n][column]) if n in cell else "failed" if n in cell.get("failed", ()) else "not run" for n in names), f"{ratio:.2f}x" if ratio else "",
               "{:.2f}-{:.2f}x".format(*within) if within else ""]
        record = {"prompt": point[0], "batch": point[1], "stock": s, "ours": o, "ratio": ratio, "each_process": within}
        if vllm:
            v = vllm.get(point, {}).get("vllm")
            record["ours_over_vllm"] = o[1] / statistics.median(v[column]) if v and o else None
            row += [show(v[column]), f"{record['ours_over_vllm']:.2f}x"] if v and o else ["", ""]
        lines.append("| " + " | ".join(row) + " |")
        records.append(record)
    return lines + [""], records


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="name=folder")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lines, data = [], {}
    for name, folder in (f.split("=", 1) for f in args.folders):
        loop, gen, vllm = read(folder, "loop*_p*_r*.csv", "ttft_ms"), read(folder, "generate*_r*.csv", "first_token_ms"), read(folder, "vllm_p*_r*.csv", "ttft_ms")
        lines += [f"## {name}: {open(os.path.join(folder, 'gpu.txt')).read().strip()}", ""]
        data[name], made = {}, {entry["new_tokens"] for cell in gen.values() for key, entry in cell.items() if key != "failed"}
        made = " or ".join(map(str, sorted(made)))
        for key, table, title, stock, ours, column, v in (
                ("loop", loop, "Static-cache loop, ms per output token", LOOP_STOCK, LOOP_OURS, "tpot", vllm),
                ("generate", gen, "`generate()`, ms per output token", GENERATE_STOCK, GENERATE_OURS, "tpot", vllm),
                ("total", gen, f"`generate()`, seconds for all {made} new tokens, the first included", GENERATE_STOCK, GENERATE_OURS, "total", None),
                ("generate_first_token", gen, "`generate()`, ms to the first token", GENERATE_STOCK, GENERATE_OURS, "first", None),
                ("first_token", loop, "Static-cache loop, ms to the first token", LOOP_STOCK, LOOP_OURS, "first", vllm)):
            if table:
                text, data[name][key] = section(table, title, stock, ours, column, v)
                lines += text
    os.makedirs(args.out, exist_ok=True)
    open(os.path.join(args.out, "full_setup.md"), "w").write("\n".join(lines))
    json.dump(data, open(os.path.join(args.out, "full_setup.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
