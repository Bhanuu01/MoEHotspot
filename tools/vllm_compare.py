"""vLLM engine end to end vs stock / stock+graph / ours (log section 117).

Reads results/refresh_26412093/refresh_vllm_p*_r*_*.csv (vLLM 0.35.0, same saved prompts,
64 new tokens, greedy) and the ours/stock numbers of sections 107/113 (errorbars.md, ext.md).
Writes results/refresh_26412093/vllm_e2e.md. vLLM is a reference row: not bit-exact.
"""
import csv
import glob
import os
import re
import statistics

R = "results/refresh_26412093"


def md_rows(path):
    for line in open(os.path.join(R, path)):
        if line.startswith("| ") and "---" not in line and not line.startswith("| prompt"):
            yield [c.strip() for c in line.strip().strip("|").split("|")]


ref = {}
for c in md_rows("errorbars.md"):
    ref.setdefault((int(c[0]), int(c[1])), {})[c[2]] = (float(c[4].split()[0]), float(c[5].split()[0]))
for c in md_rows("ext.md"):
    if c[2] != "0":
        k = (int(c[0]), int(c[1]))
        ref.setdefault(k, {}).update({"stock": (float(c[3]), None), "stock+graph": (float(c[4]), None),
                                      "ours": (float(c[5]), None)})
# Section 121: rows re-measured with the counting route sort default replace the old ones.
C121 = "results/counting_26498699/speed.md"
if os.path.exists(C121):
    for line in open(C121):
        if re.match(r"\| \d+ \| \d+ \| ", line):
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            ref.setdefault((int(c[0]), int(c[1])), {})[c[2]] = (float(c[4].split()[0]), float(c[5].split()[0]))

v = {}
files = sorted(glob.glob(os.path.join(R, "refresh_vllm_p*_r*_*.csv")))
for f in files:
    for r in csv.DictReader(open(f)):
        if r.get("status") != "ok":
            continue
        k = (int(r["prompt_length"]), int(r["batch"]))
        d = v.setdefault(k, {"tpot": [], "ttft": [], "ident": [], "diff": [], "backend": set(), "files": set()})
        d["tpot"].append(float(r["tpot_ms"]))
        d["ttft"].append(float(r["ttft_ms"]))
        d["ident"].append(r["sequences_identical"])
        d["diff"].append(r["mean_first_diff"])
        d["backend"].add(r.get("moe_backend", "auto"))
        d["files"].add(os.path.basename(f))

L = ["vLLM 0.35.0 engine, BF16, greedy, 64 new tokens, the prompts saved by the section 107/113 runs.",
     f"{len(files)} files; n = vLLM processes per point. Ours/stock/stock+graph TPOT from sections 107 (5 processes), 113 (3) and, for prompt 128 batch 96/128 and prompt 512 batch 128, 121 (counting route sort default).",
     "vLLM is not bit-exact: 'identical to stock' counts sequences equal to stock Transformers' 64 tokens.\n",
     "| prompt | batch | n | vLLM TPOT ms | ours | stock+graph | stock | ours / vLLM time | ours vs stock | vLLM vs stock | vLLM TTFT ms | ours TTFT ms | vLLM sequences identical to stock | mean first differing token |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for k in sorted(v):
    d = v[k]
    tp = statistics.median(d["tpot"])
    tt = statistics.median(d["ttft"])
    r = ref.get(k, {})
    o = r.get("ours", (None, None))
    s = r.get("stock", (None, None))
    g = r.get("stock+graph", (None, None))
    f = lambda v: f"{v:.2f}" if v else "-"
    x = lambda a, b: f"{a / b:.2f}x" if a and b else "-"
    L.append(f"| {k[0]} | {k[1]} | {len(d['tpot'])} | {tp:.2f} | {f(o[0])} | {f(g[0])} | {f(s[0])} | "
             f"{x(o[0], tp)} | {x(s[0], o[0])} | {x(s[0], tp)} | {tt:.1f} | {f(o[1])} | "
             f"{', '.join(d['ident']) if any(d['ident']) else 'no stock reference (stock out of memory)'} | "
             f"{', '.join(d['diff']) if any(d['diff']) else '-'} |")
backends = sorted({b for d in v.values() for b in d["backend"]})
L.append(f"\nMoE backend(s): {', '.join(backends)}. Not measured (vLLM): "
         + ", ".join(f"p{p} b{b}" for p, b in sorted(set(ref) - set(v))) + ".")
open(os.path.join(R, "vllm_e2e.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
