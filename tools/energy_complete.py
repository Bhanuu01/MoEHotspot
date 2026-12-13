"""Compact energy table (sections 108, 114, 118) from the output of `analyze_e2e.py energy`.

Usage: python tools/energy_complete.py ENERGY_ALL_MD OUT_MD [--note TEXT]
One row per (prompt, batch): processes, J/token medians for stock / stock+graph / ours, and the
medians of per-process ratios (ours/stock, ours/stock+graph, ours/stock with idle power removed).
"""
import re
import sys

src, out = sys.argv[1], sys.argv[2]
note = sys.argv[sys.argv.index("--note") + 1] if "--note" in sys.argv else ""
text = open(src).read()
idle = re.findall(r"Idle readings job (\d+) \(W\): .*?; median ([\d.]+) W \(([\d.]+-[\d.]+), n=(\d+)\)", text)
nfiles = re.search(r"(\d+) files", text)
cells = {}
for line in text.splitlines():
    if not re.match(r"\| \d+ \| \d+ \|", line):
        continue
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    cells.setdefault((int(c[0]), int(c[1])), {})[c[2]] = c


def med(cell):
    return cell.split(" ")[0].rstrip("x")


L = [f"Energy per generated token, H200, decode only, 256 new tokens, medians of the processes shown "
     f"(sections 108 + 114 + 118; {nfiles.group(1) if nfiles else '?'} CSV files). "
     "Idle power subtracted per allocation (median of its pre-load readings): "
     + "; ".join(f"job {j} {m} W ({r}, n={n})" for j, m, r, n in idle) + ".",
     "Ratios are medians of per-process ratios; lower is better.\n",
     "| prompt | batch | processes | stock J/token | stock+graph J/token | ours J/token | ours / stock | "
     "ours / stock+graph | ours / stock, idle removed |",
     "|---|---|---|---|---|---|---|---|---|"]
for (p, b) in sorted(cells):
    d = cells[(p, b)]
    if not all(k in d for k in ("stock", "stock+graph", "ours")):
        L.append(f"| {p} | {b} | incomplete: {sorted(d)} |")
        continue
    o = d["ours"]
    n = min(int(d[k][3]) for k in d)
    L.append(f"| {p} | {b} | {n} | {med(d['stock'][4])} | {med(d['stock+graph'][4])} | {med(o[4])} | "
             f"{med(o[7])} | {med(o[8])} | {med(o[11]) if len(o) > 11 else '-'} |")
if note:
    L.append("\n" + note)
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
print(f"{len(cells)} points")
