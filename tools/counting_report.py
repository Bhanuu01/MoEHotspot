"""Section 121 table: old (all-pairs route sort) vs new (counting sort default above 64 rows) per row.

Usage: python tools/counting_report.py DIR   (DIR = results/counting_<job>, holding speed.md and
energy_complete.md made by analyze_e2e.py / tools/energy_complete.py). Old values come from the
section 107/113 speed tables and the section 118 energy table. Writes DIR/counting.md.
"""
import os
import re
import sys

D = sys.argv[1]
OLD = "results/refresh_26412093"


def table(path):
    out = []
    for line in open(path):
        if re.match(r"\| \d+ \| \d+ \|", line):
            out.append([c.strip() for c in line.strip().strip("|").split("|")])
    return out


first = lambda s: float(s.split(" ")[0].rstrip("x"))
old = {}
for c in table(os.path.join(OLD, "errorbars.md")):
    old.setdefault((int(c[0]), int(c[1])), {})[c[2]] = first(c[4])
    if c[2] == "ours":
        old[(int(c[0]), int(c[1]))]["n"] = c[3]
for c in table(os.path.join(OLD, "ext.md")):
    if c[2] != "0":
        old[(int(c[0]), int(c[1]))] = {"stock": float(c[3]), "stock+graph": float(c[4]), "ours": float(c[5]), "n": c[2]}
new = {}
for c in table(os.path.join(D, "speed.md")):
    new.setdefault((int(c[0]), int(c[1])), {})[c[2]] = c
L = ["### Speed: time per output token, 64 new tokens, medians over processes\n",
     "| prompt | batch | n old / new | stock old -> new | stock+graph old -> new | ours old (pairs) -> new (counting) | "
     "ours change | vs stock old -> new | vs stock+graph old -> new | tokens = stock (new) |",
     "|---|---|---|---|---|---|---|---|---|---|"]
for k in sorted(new):
    o, n = old[k], new[k]
    s, g, u = first(n["stock"][4]), first(n["stock+graph"][4]), first(n["ours"][4])
    L.append(f"| {k[0]} | {k[1]} | {o['n']} / {n['ours'][3]} | {o['stock']:.2f} -> {s:.2f} | "
             f"{o['stock+graph']:.2f} -> {g:.2f} | {o['ours']:.2f} -> {u:.2f} | {100 * (u / o['ours'] - 1):+.1f}% | "
             f"{o['stock'] / o['ours']:.2f}x -> {s / u:.2f}x | {o['stock+graph'] / o['ours']:.2f}x -> {g / u:.2f}x | "
             f"{n['ours'][9]} |")
eo = {(int(c[0]), int(c[1])): c for c in table("results/refresh_26452627/energy_complete.md")}
en = os.path.join(D, "energy_complete.md")
if os.path.exists(en):
    L += ["", "### Energy per generated token, 256 new tokens, 3 processes\n",
          "| prompt | batch | ours J/token old -> new | ours / stock old -> new | ours / stock+graph old -> new | "
          "ours / stock idle removed old -> new |", "|---|---|---|---|---|---|"]
    for c in table(en):
        k = (int(c[0]), int(c[1]))
        if len(c) < 9:
            L.append(f"| {k[0]} | {k[1]} | {' | '.join(c[2:])} |")
            continue
        o = eo[k]
        L.append(f"| {k[0]} | {k[1]} | {o[5]} -> {c[5]} | {o[6]} -> {c[6]} | {o[7]} -> {c[7]} | {o[8]} -> {c[8]} |")
open(os.path.join(D, "counting.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
