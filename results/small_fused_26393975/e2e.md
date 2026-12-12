3 files

old = hybrid@adaptive-mix-fused/32+graph ; new = hybrid@adaptive-all-fused/32+graph ; median (min-max) over processes; new/old < 1 means new is faster

| prompt | batch | n | TPOT old ms | TPOT new ms | TPOT new/old | TTFT old ms | TTFT new ms | TTFT new/old | total new/old | vs stock TPOT old -> new | tokens match stock (new) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 3 | 10.34 (10.34-10.34) | 9.64 (9.63-9.64) | 0.933 (0.931-0.933) | 43.02 (43.01-43.52) | 43.17 (43.02-43.51) | 1.000 (1.000-1.004) | 0.937 (0.936-0.937) | 3.26x -> 3.49x | 3/3 |
| 128 | 2 | 3 | 14.09 (14.09-14.09) | 13.56 (13.56-13.56) | 0.963 (0.963-0.963) | 44.21 (43.91-44.39) | 44.03 (43.74-44.18) | 0.996 (0.995-0.996) | 0.964 (0.964-0.965) | 2.40x -> 2.49x | 3/3 |
3 files

old = hybrid@adaptive-mix-fused/32+graph ; new = hybrid@adaptive-all-fused/32+graph ; median (min-max) over processes; new/old < 1 means new is faster

| prompt | batch | n | TPOT old ms | TPOT new ms | TPOT new/old | TTFT old ms | TTFT new ms | TTFT new/old | total new/old | vs stock TPOT old -> new | tokens match stock (new) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 1 | 3 | 10.73 (10.72-10.73) | 10.00 (9.99-10.01) | 0.933 (0.932-0.933) | 58.66 (58.66-58.99) | 58.61 (58.46-58.63) | 0.997 (0.994-1.000) | 0.938 (0.937-0.938) | 3.09x -> 3.32x | 3/3 |
| 512 | 2 | 3 | 14.70 (14.70-14.71) | 14.20 (14.18-14.21) | 0.966 (0.964-0.966) | 72.47 (72.22-72.51) | 72.27 (72.25-72.65) | 1.001 (0.997-1.002) | 0.968 (0.967-0.968) | 2.28x -> 2.36x | 3/3 |
3 files

old = hybrid@adaptive-mix-fused/32+graph ; new = hybrid@adaptive-all-fused/32+graph ; median (min-max) over processes; new/old < 1 means new is faster

| prompt | batch | n | TPOT old ms | TPOT new ms | TPOT new/old | TTFT old ms | TTFT new ms | TTFT new/old | total new/old | vs stock TPOT old -> new | tokens match stock (new) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2048 | 1 | 3 | 11.88 (11.88-11.90) | 11.13 (11.11-11.14) | 0.937 (0.934-0.938) | 121.24 (121.13-121.44) | 121.24 (121.12-121.63) | 1.000 (0.998-1.003) | 0.946 (0.943-0.947) | 2.84x -> 3.03x | 3/3 |
| 2048 | 2 | 3 | 16.73 (16.73-16.74) | 16.21 (16.21-16.23) | 0.969 (0.969-0.970) | 219.83 (218.61-220.45) | 220.30 (220.00-221.43) | 1.002 (0.998-1.013) | 0.975 (0.975-0.976) | 2.02x -> 2.08x | 3/3 |
