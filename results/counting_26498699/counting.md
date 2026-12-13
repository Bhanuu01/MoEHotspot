### Speed: time per output token, 64 new tokens, medians over processes

| prompt | batch | n old / new | stock old -> new | stock+graph old -> new | ours old (pairs) -> new (counting) | ours change | vs stock old -> new | vs stock+graph old -> new | tokens = stock (new) |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 96 | 5 / 5 | 55.80 -> 55.50 | 52.92 -> 52.86 | 42.75 -> 40.47 | -5.3% | 1.31x -> 1.37x | 1.24x -> 1.31x | 0/5 |
| 128 | 128 | 5 / 5 | 60.01 -> 59.90 | 57.20 -> 57.08 | 48.56 -> 45.85 | -5.6% | 1.24x -> 1.31x | 1.18x -> 1.24x | 0/5 |
| 512 | 128 | 3 / 3 | 90.00 -> 90.38 | 87.39 -> 87.32 | 80.30 -> 77.61 | -3.3% | 1.12x -> 1.16x | 1.09x -> 1.13x | 3/3 |

### Energy per generated token, 256 new tokens, 3 processes

| prompt | batch | ours J/token old -> new | ours / stock old -> new | ours / stock+graph old -> new | ours / stock idle removed old -> new |
|---|---|---|---|---|---|
| 128 | 96 | 0.3596 -> 0.3620 | 0.86 -> 0.87 | 0.87 -> 0.87 | 0.88 -> 0.90 |
| 128 | 128 | 0.3149 -> 0.3145 | 0.89 -> 0.88 | 0.89 -> 0.89 | 0.90 -> 0.90 |
| 512 | 128 | 0.4729 -> 0.4622 | 0.94 -> 0.94 | 0.94 -> 0.94 | 0.95 -> 0.95 |
