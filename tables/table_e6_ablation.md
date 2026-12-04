### Ablation (one component disabled)

| variant | pool 1.1× | pool 1.3× |
|---|---|---|
| Ours (full) | 38.0 done · 1.919 ± 0.003 sess/s · 2.11 MB/1k | 38.0 done · 1.921 ± 0.000 sess/s · 1.99 MB/1k |
| Ours −victim_selection | 38.0 done · 1.921 ± 0.000 sess/s · 2.96 MB/1k | 38.0 done · 1.921 ± 0.000 sess/s · 2.78 MB/1k |
| Ours −break_even | 38.0 done · 1.921 ± 0.000 sess/s · 2.11 MB/1k | 38.0 done · 1.921 ± 0.000 sess/s · 1.99 MB/1k |
| Ours −pressure | 38.0 done · 1.915 ± 0.000 sess/s · 3.78 MB/1k | 38.0 done · 1.915 ± 0.000 sess/s · 3.79 MB/1k |
| Ours −byte_cap | 38.0 done · 1.921 ± 0.000 sess/s · 2.12 MB/1k | 38.0 done · 1.921 ± 0.000 sess/s · 2.00 MB/1k |
| Ours −hysteresis | 38.0 done · 1.921 ± 0.000 sess/s · 1.77 MB/1k | 38.0 done · 1.921 ± 0.000 sess/s · 1.67 MB/1k |
| Ours −skip_near_finish | 38.0 done · 1.921 ± 0.000 sess/s · 2.11 MB/1k | 38.0 done · 1.921 ± 0.000 sess/s · 1.99 MB/1k |
| Ours −all | 38.0 done · 1.916 ± 0.000 sess/s · 5.69 MB/1k | 38.0 done · 1.916 ± 0.000 sess/s · 5.69 MB/1k |

### Remaining-length estimator

| variant | pool 1.1× | pool 1.3× |
|---|---|---|
| estimator=prior | 38.0 done · 1.921 ± 0.000 sess/s · 2.11 MB/1k | 38.0 done · 1.921 ± 0.000 sess/s · 1.99 MB/1k |
| estimator=oracle | 38.0 done · 1.921 ± 0.000 sess/s · 2.07 MB/1k | 38.0 done · 1.921 ± 0.000 sess/s · 1.95 MB/1k |
| estimator=noise:0.25 | 38.0 done · 1.921 ± 0.000 sess/s · 2.07 MB/1k | 38.0 done · 1.921 ± 0.000 sess/s · 1.95 MB/1k |
| estimator=noise:0.5 | 38.0 done · 1.921 ± 0.000 sess/s · 2.06 MB/1k | 38.0 done · 1.921 ± 0.000 sess/s · 1.97 MB/1k |

### Page size (pool 1.3×)

| policy | page 16 | page 32 | page 64 |
|---|---|---|---|
| Never | 0.0 done ✗3 · 0.000 ± 0.000 sess/s · 0.00 MB/1k | 0.0 done ✗3 · 0.000 ± 0.000 sess/s · 0.00 MB/1k | 0.0 done ✗3 · 0.000 ± 0.000 sess/s · 0.00 MB/1k |
| Eager-per-turn | 38.0 done · 1.921 ± 0.000 sess/s · 2.30 MB/1k | 38.0 done · 1.921 ± 0.000 sess/s · 2.55 MB/1k | 38.0 done · 1.921 ± 0.000 sess/s · 2.73 MB/1k |
| Ours | 38.0 done · 1.921 ± 0.000 sess/s · 1.99 MB/1k | 38.0 done · 1.921 ± 0.000 sess/s · 2.22 MB/1k | 38.0 done · 1.921 ± 0.000 sess/s · 2.05 MB/1k |