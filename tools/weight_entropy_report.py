"""Section 124 table from tools/weight_entropy.py's JSON (results/weight_entropy_*/weight_entropy_*.json).

Also the bandwidth-bound implication at batch 1, labelled as an upper bound: if the expert kernels
stay at the same fraction of peak bandwidth and decoding costs nothing, expert time scales with bytes.
Ours at prompt 128 x batch 1, final config: TPOT 9.73 ms (section 107, NUMBERS.md) and 32 MoE calls of
173.8 us each (section 110 median over layers 0/15/31, final kernels) = 5.56 ms of expert time.
"""
import glob
import json
import os
import re

path = sorted(glob.glob("results/weight_entropy_*/weight_entropy_*.json"))[-1]
r = json.load(open(path))
T = r["types"]
L = [f"### Section 124: lossless compressibility of Mixtral-8x7B BF16 weights (file `{os.path.basename(path)}`)\n",
     "Bits per weight. BF16 = 16 = sign 1 + exponent 8 + mantissa 7. 'Entropy bound' = exponent entropy + sign/mantissa "
     "entropy. 'Exp. Huffman' = a real per-type Huffman code on the exponent + 8 raw sign/mantissa bits. "
     "'12-bit escapes' = weights whose exponent is more than 15 binades below the largest in their row, or zero/subnormal "
     "(a fixed 12-bit format needs a side path for them).\n",
     "| tensor type | weights (M) | distinct exponents | exponent entropy | sign+mantissa entropy | entropy bound | exp. Huffman + raw | 12-bit escapes | zeros |",
     "|---|---|---|---|---|---|---|---|---|"]
order = sorted(T, key=lambda k: (not k.startswith("expert"), k))
tot_n = tot_h = tot_e = 0
for k in order:
    d = T[k]
    bound = d["exp_entropy"] + d["sm_entropy"]
    huff = d["exp_huffman"] + 8
    L.append(f"| {k} | {d['weights'] / 1e6:.1f} | {d['distinct_exponents']} | {d['exp_entropy']:.3f} | {d['sm_entropy']:.3f} | "
             f"{bound:.3f} | {huff:.3f} | {100 * d['escape_frac_12bit']:.4f}% | {100 * d['zero_frac']:.4f}% |")
    tot_n += d["weights"]; tot_h += huff * d["weights"]; tot_e += bound * d["weights"]
L.append(f"| **all** | {tot_n / 1e6:.1f} | | | | {tot_e / tot_n:.3f} | {tot_h / tot_n:.3f} | | |")
ex = [k for k in T if k.startswith("expert")]
en = sum(T[k]["weights"] for k in ex)
ehuff = sum((T[k]["exp_huffman"] + 8) * T[k]["weights"] for k in ex) / en
eesc = sum(T[k]["escape_frac_12bit"] * T[k]["weights"] for k in ex) / en
L.append("\n#### Exponent entropy per layer, expert matrices (min-max over 32 layers)\n")
L.append("| matrix | min | max |\n|---|---|---|")
for k, v in sorted(r["per_layer_exp_entropy"].items()):
    L.append(f"| {k} | {min(v.values()):.3f} | {max(v.values()):.3f} |")
L.append(f"\n#### zstd -3 on raw bytes (sample: expert 0 w1/w2/w3 and q_proj of layers {r['zstd_layers']})\n")
L.append("| tensor type | raw MB | zstd MB | bits/weight |\n|---|---|---|---|")
for k, z in sorted(r["zstd_sample"].items()):
    L.append(f"| {k} | {z['raw'] / 1e6:.1f} | {z['zstd'] / 1e6:.1f} | {16 * z['zstd'] / z['raw']:.2f} |")
moe, step = 32 * 173.8, 9730.0
L.append("\n#### Upper bound on batch-1 decode gain (not measured)\n")
L.append(f"Assumes the expert kernels keep the same fraction of HBM bandwidth and decoding is free; ours at prompt 128 × batch 1 "
         f"spends about {moe:.0f} us of a {step:.0f} us step in the MoE experts (32 x 173.8 us per call from section 110; TPOT from section 107).\n")
L.append("| expert format | bits/weight | expert bytes vs BF16 | step time bound | TPOT gain bound |\n|---|---|---|---|---|")
for name, bits in (("BF16 (now)", 16.0), ("fixed 12-bit (escapes on a side path)", 12.0),
                   ("exponent Huffman + raw sign/mantissa", ehuff)):
    t = step - moe + moe * bits / 16
    L.append(f"| {name} | {bits:.2f} | {bits / 16:.3f} | {t:.0f} us | {step / t:.3f}x |")
L.append(f"\nExpert matrices: {en / 1e9:.2f} B weights; 12-bit escape fraction {100 * eesc:.4f}%; "
         f"BF16 size {en * 2 / 1e9:.1f} GB, fixed 12-bit {en * 1.5 / 1e9:.1f} GB (saves {en * 0.5 / 1e9:.1f} GB, before escapes).")
out = os.path.join(os.path.dirname(path), "weight_entropy.md")
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
