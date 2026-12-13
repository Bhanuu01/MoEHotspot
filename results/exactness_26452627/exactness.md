### Exactness stress test, Triton FP fusion on (the configuration measured everywhere)

File `stress_main.json`; 16 min. Each case is run with both route sorts.

| part | cases | output elements | cases not bit-identical |
|---|---|---|---|
| A batched_mm | 1,856 | 125,435,904 | 0 |
| A grouped_mm | 7,424 | 1,961,361,408 | 0 |
| A grouped_mm rows>128 | 7,424 | 5,853,675,520 | 0 |
| B batched_mm | 6,144 | 415,236,096 | 0 |
| B grouped_mm | 24,576 | 6,492,782,592 | 0 |
| B grouped_mm rows>128 | 24,576 | 19,377,684,480 | 0 |
| C real calls | 640 | 189,530,112 | 0 |
| **total** | **72,640** | **34,415,706,112** | **0** |


### Exactness stress test, TRITON_DEFAULT_FP_FUSION=0 (layer 15 in full, rows <= 32)

File `stress_nofusion.json`; 1 min. Each case is run with both route sorts.

| part | cases | output elements | cases not bit-identical |
|---|---|---|---|
| A batched_mm | 1,984 | 134,086,656 | 0 |
| A grouped_mm | 1,984 | 134,086,656 | 0 |
| B batched_mm | 2,048 | 138,412,032 | 0 |
| B grouped_mm | 2,048 | 138,412,032 | 0 |
| C real calls | 192 | 2,883,584 | 0 |
| **total** | **8,256** | **547,880,960** | **0** |


### Batch invariance: one row alone vs the same row inside a batch of random real rows

| implementation | batch | placements tested | row's output changed | largest change |
|---|---|---|---|---|
| ours | 2 | 240 | 0 | 0.000e+00 |
| ours | 3 | 240 | 0 | 0.000e+00 |
| ours | 4 | 240 | 0 | 0.000e+00 |
| ours | 8 | 240 | 0 | 0.000e+00 |
| ours | 16 | 240 | 0 | 0.000e+00 |
| ours | 32 | 240 | 0 | 0.000e+00 |
| ours | 33 | 240 | 0 | 0.000e+00 |
| ours | 48 | 240 | 0 | 0.000e+00 |
| ours | 64 | 240 | 0 | 0.000e+00 |
| ours | 65 | 240 | 0 | 0.000e+00 |
| ours | 96 | 240 | 0 | 0.000e+00 |
| ours | 128 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 2 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 3 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 4 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 8 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 16 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 32 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 33 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 48 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 64 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 65 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 96 | 240 | 0 | 0.000e+00 |
| stock grouped_mm | 128 | 240 | 0 | 0.000e+00 |
| stock batched_mm | 2 | 240 | 0 | 0.000e+00 |
| stock batched_mm | 3 | 240 | 0 | 0.000e+00 |
| stock batched_mm | 4 | 240 | 0 | 0.000e+00 |
| stock batched_mm | 8 | 240 | 0 | 0.000e+00 |
| stock batched_mm | 16 | 240 | 0 | 0.000e+00 |
| stock batched_mm | 32 | 240 | 0 | 0.000e+00 |

- ours: 0/2880 placements changed the row's output bits.
- stock grouped_mm: 0/2880 placements changed the row's output bits.
- stock batched_mm: 0/1440 placements changed the row's output bits.
