"""Sections 119/120 tables from the JSON files of moe_exact_stress.py and moe_batch_invariance.py.

Usage: python tools/stress_report.py DIR   (DIR holds stress_main.json, stress_nofusion.json,
batch_invariance.json; any may be missing). Writes DIR/exactness.md.
"""
import json
import os
import sys

D = sys.argv[1]
L = []
for name, title in (("stress_main.json", "Exactness stress test, Triton FP fusion on (the configuration measured everywhere)"),
                    ("stress_nofusion.json", "Exactness stress test, TRITON_DEFAULT_FP_FUSION=0 (layer 15 in full, rows <= 32)")):
    p = os.path.join(D, name)
    if not os.path.exists(p):
        continue
    s = json.load(open(p))
    L += [f"### {title}\n", f"File `{name}`; {s.get('seconds', 0) / 60:.0f} min. Each case is run with both route sorts.\n",
          "| part | cases | output elements | cases not bit-identical |", "|---|---|---|---|"]
    for part, d in sorted(s["by_part"].items()):
        L.append(f"| {part} | {d['cases']:,} | {d['elements']:,} | {d['mismatches']} |")
    L.append(f"| **total** | **{s['cases']:,}** | **{s['elements']:,}** | **{len(s['mismatches'])}** |\n")
    for m in s["mismatches"][:20]:
        L.append(f"- mismatch: {m}")
    L.append("")
p = os.path.join(D, "batch_invariance.json")
if os.path.exists(p):
    s = json.load(open(p))
    L += ["### Batch invariance: one row alone vs the same row inside a batch of random real rows\n",
          "| implementation | batch | placements tested | row's output changed | largest change |", "|---|---|---|---|---|"]
    for impl, per in s.items():
        for b, d in sorted(per.items(), key=lambda kv: int(kv[0])):
            L.append(f"| {impl} | {b} | {d['tested']} | {d['changed']} | {d.get('max_abs', 0):.3e} |")
    L.append("")
    for impl, per in s.items():
        t = sum(d["tested"] for d in per.values())
        c = sum(d["changed"] for d in per.values())
        L.append(f"- {impl}: {c}/{t} placements changed the row's output bits.")
open(os.path.join(D, "exactness.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
