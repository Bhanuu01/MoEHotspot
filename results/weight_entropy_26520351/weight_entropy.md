### Section 124: lossless compressibility of Mixtral-8x7B BF16 weights (file `weight_entropy_26520351.json`)

Bits per weight. BF16 = 16 = sign 1 + exponent 8 + mantissa 7. 'Entropy bound' = exponent entropy + sign/mantissa entropy. 'Exp. Huffman' = a real per-type Huffman code on the exponent + 8 raw sign/mantissa bits. '12-bit escapes' = weights whose exponent is more than 15 binades below the largest in their row, or zero/subnormal (a fixed 12-bit format needs a side path for them).

| tensor type | weights (M) | distinct exponents | exponent entropy | sign+mantissa entropy | entropy bound | exp. Huffman + raw | 12-bit escapes | zeros |
|---|---|---|---|---|---|---|---|---|
| expert w1 | 15032.4 | 41 | 2.556 | 7.973 | 10.529 | 10.607 | 0.0072% | 0.0000% |
| expert w2 | 15032.4 | 40 | 2.557 | 7.973 | 10.530 | 10.604 | 0.0076% | 0.0000% |
| expert w3 | 15032.4 | 43 | 2.556 | 7.973 | 10.529 | 10.601 | 0.0070% | 0.0000% |
| attention k_proj | 134.2 | 34 | 2.821 | 7.973 | 10.794 | 10.855 | 0.0178% | 0.0000% |
| attention o_proj | 536.9 | 37 | 2.619 | 7.973 | 10.592 | 10.659 | 0.0083% | 0.0000% |
| attention q_proj | 536.9 | 37 | 2.776 | 7.973 | 10.748 | 10.802 | 0.0302% | 0.0000% |
| attention v_proj | 134.2 | 33 | 2.724 | 7.973 | 10.697 | 10.763 | 0.0090% | 0.0000% |
| embeddings + lm_head | 262.1 | 41 | 2.600 | 7.973 | 10.573 | 10.641 | 0.0157% | 0.0000% |
| norms | 0.3 | 27 | 1.959 | 7.001 | 8.959 | 9.971 | 0.0000% | 0.0000% |
| router | 1.0 | 27 | 2.852 | 7.972 | 10.825 | 10.898 | 0.0203% | 0.0000% |
| **all** | 46702.8 | | | | 10.534 | 10.609 | | |

#### Exponent entropy per layer, expert matrices (min-max over 32 layers)

| matrix | min | max |
|---|---|---|
| expert w1 | 2.547 | 2.568 |
| expert w2 | 2.550 | 2.569 |
| expert w3 | 2.549 | 2.563 |

#### zstd -3 on raw bytes (sample: expert 0 w1/w2/w3 and q_proj of layers [0, 15, 31])

| tensor type | raw MB | zstd MB | bits/weight |
|---|---|---|---|
| attention q_proj | 100.7 | 80.4 | 12.78 |
| expert w1 | 352.3 | 274.4 | 12.46 |
| expert w2 | 352.3 | 274.4 | 12.46 |
| expert w3 | 352.3 | 274.3 | 12.46 |

#### Upper bound on batch-1 decode gain (not measured)

Assumes the expert kernels keep the same fraction of HBM bandwidth and decoding is free; ours at prompt 128 × batch 1 spends about 5562 us of a 9730 us step in the MoE experts (32 x 173.8 us per call from section 110; TPOT from section 107).

| expert format | bits/weight | expert bytes vs BF16 | step time bound | TPOT gain bound |
|---|---|---|---|---|
| BF16 (now) | 16.00 | 1.000 | 9730 us | 1.000x |
| fixed 12-bit (escapes on a side path) | 12.00 | 0.750 | 8340 us | 1.167x |
| exponent Huffman + raw sign/mantissa | 10.60 | 0.663 | 7854 us | 1.239x |

Expert matrices: 45.10 B weights; 12-bit escape fraction 0.0073%; BF16 size 90.2 GB, fixed 12-bit 67.6 GB (saves 22.5 GB, before escapes).
