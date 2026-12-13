"""Section 116 tables: counting route sort vs all-pairs route sort (job 26452627, step 53_routesort).

Usage: python tools/routesort_report.py DIR   (DIR = results/routesort_26452627, a copy of logs/routesort_<job>)
Writes DIR/routesort.md: gates, sort micro-benchmark, per-layer (pairs / counting / vLLM), end to end.
"""
import csv
import glob
import json
import os
import re
import statistics
import sys

D = sys.argv[1]
L = []
w = L.append


def grep(path, pat):
    if not os.path.exists(path):
        return "missing"
    for line in open(path):
        if re.search(pat, line):
            return line.strip()
    return "not found"


w("## Gates\n")
w(f"- Gate 1 (sort check, 2-512 routes): `{grep(f'{D}/sort_check.log', 'identical for all cases')}`; "
  f"`{grep(f'{D}/sort_check.log', 'cases on the GPU')}`")
w(f"- Gate 2 (bitwise kernel check, counting sort): `{grep(f'{D}/fused_check.log', 'for all cases')}`")
v = open(f"{D}/validate.log").read() if os.path.exists(f"{D}/validate.log") else ""
w(f"- Gate 3 (route-locked replay, counting sort): {len(re.findall('exact BF16-boundary outputs=256/256', v))}/8 batches 256/256")
w("")
if os.path.exists(f"{D}/sort_check.log"):
    w("## Route sort alone (CUDA graph, us per call)\n")
    for line in open(f"{D}/sort_check.log"):
        if line.startswith("|"):
            w(line.rstrip())
    w("")


def load(name):
    p = f"{D}/{name}"
    return {(r["batch"], r["layer"]): r for r in json.load(open(p))} if os.path.exists(p) else {}


pa, co, vl = load("diag_pairs.json"), load("diag_counting.json"), load("diag_vllm.json")
if pa and co:
    sortus = lambda r: sum(k["us_per_call"] for k in r["kernels"] if "route_sort" in k["kernel"])
    w("## Per MoE layer, real calls (CUDA graph us, median of 5 captures)\n")
    w("| batch | layer | pairs us | counting us | counting / pairs | sort us pairs -> counting | vLLM us | vLLM / counting | exact (pairs, counting) |")
    w("|---|---|---|---|---|---|---|---|---|")
    for k in sorted(pa):
        a, c = pa[k], co.get(k)
        if not c:
            continue
        vv = vl.get(k)
        w(f"| {k[0]} | {k[1]} | {a['graph_us']:.1f} | {c['graph_us']:.1f} | {c['graph_us'] / a['graph_us']:.3f} | "
          f"{sortus(a):.1f} -> {sortus(c):.1f} | {vv['graph_us']:.1f} | {vv['graph_us'] / c['graph_us']:.3f} | "
          f"{a['exact_vs_stock']}, {c['exact_vs_stock']} |" if vv else
          f"| {k[0]} | {k[1]} | {a['graph_us']:.1f} | {c['graph_us']:.1f} | {c['graph_us'] / a['graph_us']:.3f} | "
          f"{sortus(a):.1f} -> {sortus(c):.1f} | - | - | {a['exact_vs_stock']}, {c['exact_vs_stock']} |")
    w("")

e2e = {}
for f in glob.glob(f"{D}/e2e_*_p*_r*.csv"):
    m = re.search(r"e2e_(pairs|counting)_p(\d+)_r(\d+)\.csv", f)
    for r in csv.DictReader(open(f)):
        if r.get("status") != "ok":
            continue
        key = (int(r["prompt_length"]), int(r["batch"]))
        impl = "graph" if "stock" in r["implementation"] else m.group(1)
        e2e.setdefault(key, {}).setdefault(impl, []).append(float(r["tpot_ms"]))
if e2e:
    w("## End to end (TPOT ms, median over processes; stock+graph pooled from both runs)\n")
    w("| prompt | batch | n | stock+graph | final, pairs sort | final, counting sort | counting vs pairs | counting vs stock+graph | tokens counting = pairs | control: stock+graph tokens, run A = run B |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for k in sorted(e2e):
        d = e2e[k]
        if "pairs" not in d or "counting" not in d:
            w(f"| {k[0]} | {k[1]} | - | incomplete: {sorted(d)} |")
            continue
        g, p, c = (statistics.median(d[x]) for x in ("graph", "pairs", "counting"))
        same, ctrl = [], []
        import torch  # token files: {label: tensor}
        for rdir in sorted(glob.glob(f"{D}/tokens_pairs_r*")):
            r = rdir.rsplit("_r", 1)[1]
            fp, fc = f"{rdir}/tokens_p{k[0]}_b{k[1]}.pt", f"{D}/tokens_counting_r{r}/tokens_p{k[0]}_b{k[1]}.pt"
            if os.path.exists(fp) and os.path.exists(fc):
                tp, tc = torch.load(fp)["tokens"], torch.load(fc)["tokens"]
                lab = [x for x in tp if "hybrid" in x][0]
                ref = [x for x in tp if "stock" in x][0]
                same.append(bool(torch.equal(tp[lab], tc[lab])))
                ctrl.append(bool(torch.equal(tp[ref], tc[ref])))
        w(f"| {k[0]} | {k[1]} | {len(d['counting'])} | {g:.2f} | {p:.2f} | {c:.2f} | {p / c:.3f}x | {g / c:.2f}x | "
          f"{sum(same)}/{len(same)} | {sum(ctrl)}/{len(ctrl)} |")
open(f"{D}/routesort.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
