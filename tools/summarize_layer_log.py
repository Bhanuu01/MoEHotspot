"""Per-batch summary of the moe_layer_capture_bench + moe_layer_vllm_bench log tables (section 110).
Usage: python tools/summarize_layer_log.py LAYER_TABLES.txt  (the table lines of the 44_layer log)."""
import re,sys
from collections import defaultdict
L=open(sys.argv[1]).read().splitlines()
part=0; t=defaultdict(dict); e=defaultdict(dict)
for l in L:
    if l.startswith("| batch"): part+=1; continue
    m=re.match(r"\| (\d+) \| (\d+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|",l)
    if m:
        last=(int(m[1]),int(m[2]))
        if part==1: t[last].update(stock=float(m[3]),old=float(m[4]),fused=float(m[5]))
        else: t[last]["vllm"]=float(l.split("|")[6])
        continue
    m=re.search(r"energy mJ/call \(median of 3\): stock ([\d.]+) .*ours ([\d.]+) .*fused ([\d.]+)",l)
    if m: e[last].update(stock=float(m[1]),old=float(m[2]),fused=float(m[3])); continue
    m=re.search(r"energy mJ/call: stock [\d.]+, fused [\d.]+, vLLM ([\d.]+)",l)
    if m: e[last]["vllm"]=float(m[1])
f=lambda xs:f"{min(xs):.2f}-{max(xs):.2f}"
j=lambda ks,n:"/".join(f"{t[k][n]:.0f}" for k in ks)
print("| batch | stock us (layer 0/15/31) | final us | vLLM us | final vs stock | final vs §99 kernels | vLLM time / final time | final energy / stock | vLLM energy / final |")
print("|---|---|---|---|---|---|---|---|---|")
for b in sorted({b for b,_ in t}):
    ks=[(b,l) for l in (0,15,31)]
    sp=[t[k]["stock"]/t[k]["fused"] for k in ks]; so=[t[k]["old"]/t[k]["fused"] for k in ks]
    vr=[t[k]["vllm"]/t[k]["fused"] for k in ks]; ef=[e[k]["fused"]/e[k]["stock"] for k in ks]; ev=[e[k]["vllm"]/e[k]["fused"] for k in ks]
    print(f"| {b} | {j(ks,'stock')} | {j(ks,'fused')} | {j(ks,'vllm')} | {f(sp)}x | {f(so)}x | {f(vr)} | {f(ef)} | {f(ev)} |")
