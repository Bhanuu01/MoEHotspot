10 files

old = hybrid@adaptive-mix-fused/32+graph 64; new = hybrid@adaptive-mix-fused/32+graph 128; median (min-max) over processes; new/old < 1 means new is faster

| prompt | batch | n | TPOT old ms | TPOT new ms | TPOT new/old | TTFT old ms | TTFT new ms | TTFT new/old | total new/old | vs stock TPOT old -> new | tokens match stock (new) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 5 | 10.34 (10.33-10.34) | 10.34 (10.33-10.34) | 1.000 (0.998-1.001) | 43.85 (43.59-44.01) | 47.58 (45.30-50.13) | 1.085 (1.033-1.139) | 1.005 (1.000-1.009) | 3.26x -> 3.21x | 5/5 |
| 128 | 4 | 5 | 17.86 (17.86-17.87) | 17.87 (17.86-17.87) | 1.000 (1.000-1.001) | 58.60 (58.45-58.80) | 58.42 (58.26-58.87) | 0.997 (0.994-1.001) | 1.000 (0.999-1.001) | 1.88x -> 1.85x | 5/5 |
| 128 | 16 | 5 | 25.99 (25.96-26.00) | 26.00 (25.98-26.01) | 1.000 (1.000-1.001) | 119.38 (119.22-119.57) | 118.90 (118.55-119.64) | 0.997 (0.993-1.001) | 1.000 (0.999-1.000) | 1.63x -> 1.63x | 0/5 |
10 files

old = hybrid@adaptive-mix-fused/32+graph 64; new = hybrid@adaptive-mix-fused/32+graph 128; median (min-max) over processes; new/old < 1 means new is faster

| prompt | batch | n | TPOT old ms | TPOT new ms | TPOT new/old | TTFT old ms | TTFT new ms | TTFT new/old | total new/old | vs stock TPOT old -> new | tokens match stock (new) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 64 | 5 | 39.00 (38.98-39.01) | 39.01 (39.00-39.02) | 1.000 (1.000-1.001) | 412.14 (411.56-412.56) | 412.21 (412.07-413.33) | 1.001 (1.000-1.003) | 1.000 (1.000-1.001) | 1.30x -> 1.30x | 0/5 |
| 128 | 128 | 5 | 57.55 (57.52-57.63) | 52.42 (52.40-52.45) | 0.911 (0.909-0.912) | 835.12 (833.79-835.23) | 844.18 (839.96-848.56) | 1.012 (1.006-1.016) | 0.930 (0.928-0.931) | 1.05x -> 1.16x | 0/5 |

## split check (job 26393975): L64 vs split, then L128 vs split
9 files

old = hybrid@adaptive-mix-fused/32+graph L64; new = hybrid@adaptive-mix-fused/32+graph split; median (min-max) over processes; new/old < 1 means new is faster

| prompt | batch | n | TPOT old ms | TPOT new ms | TPOT new/old | TTFT old ms | TTFT new ms | TTFT new/old | total new/old | vs stock TPOT old -> new | tokens match stock (new) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 3 | 10.33 (10.33-10.34) | 10.34 (10.33-10.34) | 1.001 (0.999-1.001) | 43.68 (43.59-44.08) | 43.60 (43.41-43.68) | 0.994 (0.991-1.000) | 1.000 (0.998-1.001) | 3.24x -> 3.30x | 3/3 |
| 128 | 128 | 3 | 57.61 (57.61-57.61) | 52.42 (52.41-52.47) | 0.910 (0.910-0.911) | 832.70 (830.69-833.62) | 841.79 (840.55-844.38) | 1.013 (1.009-1.013) | 0.929 (0.928-0.929) | 1.05x -> 1.15x | 0/3 |
9 files

old = hybrid@adaptive-mix-fused/32+graph L128; new = hybrid@adaptive-mix-fused/32+graph split; median (min-max) over processes; new/old < 1 means new is faster

| prompt | batch | n | TPOT old ms | TPOT new ms | TPOT new/old | TTFT old ms | TTFT new ms | TTFT new/old | total new/old | vs stock TPOT old -> new | tokens match stock (new) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 3 | 10.34 (10.33-10.34) | 10.34 (10.33-10.34) | 1.000 (1.000-1.000) | 49.08 (48.81-49.09) | 43.60 (43.41-43.68) | 0.889 (0.888-0.890) | 0.992 (0.992-0.993) | 3.26x -> 3.30x | 3/3 |
| 128 | 128 | 3 | 52.45 (52.44-52.46) | 52.42 (52.41-52.47) | 0.999 (0.999-1.001) | 843.94 (841.70-844.04) | 841.79 (840.55-844.38) | 0.997 (0.996-1.003) | 0.999 (0.999-1.000) | 1.15x -> 1.15x | 0/3 |
