# Ô Chợ Dừa — FT, RB, LLM V1 and LLM V3

Seeds used in this table are 57, 367, 1024.
Values are mean ± sample SD across seeds (ddof=1). Each run is summarized first.
All controllers use the same 5 s sample timestamps within each map, scenario, and seed.
Mean and maximum waiting time summarize snapshots of summed incoming-lane waiting time.

V3 uses `qwen3:4b-instruct-2507-q4_K_M` with `decision_context_multigroup_v1` and descriptive action labels.
V3 effective prompt SHA-256 is `065303404076eaa678ade97217ba223efcf1df23ec03057258e296baa697fd7f`.

A positive reduction means a lower V3 value. The reduction is calculated as 100 × (baseline mean − V3 mean) / baseline mean using unrounded means.
V3 versus V1 measures the combined changes to the prompt, observation, and action labels.
These comparison seeds were inspected during V1 evaluation.

## Low

| Metric | FT | RB | LLM V1 | LLM V3 | V3 reduction vs FT | V3 reduction vs RB | V3 reduction vs LLM V1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 18.63 ± 0.59 | 19.14 ± 0.76 | 19.04 ± 0.74 | 19.78 ± 0.64 | -6.13% | -3.32% | -3.88% |
| `max_queue` (vehicles) | 37.33 ± 2.08 | 40.67 ± 3.06 | 41.67 ± 2.08 | 39.67 ± 1.53 | -6.25% | 2.46% | 4.80% |
| `mean_total_waiting_time` (s) | 769.96 ± 52.65 | 844.17 ± 34.91 | 832.78 ± 25.42 | 891.61 ± 52.66 | -15.80% | -5.62% | -7.06% |
| `max_total_waiting_time` (s) | 2004.23 ± 68.03 | 2402.50 ± 394.19 | 2232.03 ± 189.42 | 2389.90 ± 298.44 | -19.24% | 0.52% | -7.07% |

## Medium

| Metric | FT | RB | LLM V1 | LLM V3 | V3 reduction vs FT | V3 reduction vs RB | V3 reduction vs LLM V1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 39.11 ± 0.71 | 41.57 ± 1.39 | 41.69 ± 1.71 | 41.38 ± 0.65 | -5.79% | 0.45% | 0.74% |
| `max_queue` (vehicles) | 77.33 ± 1.15 | 87.00 ± 5.00 | 87.67 ± 4.51 | 87.33 ± 2.89 | -12.93% | -0.38% | 0.38% |
| `mean_total_waiting_time` (s) | 1906.26 ± 67.94 | 2203.15 ± 192.10 | 2243.61 ± 185.55 | 2275.77 ± 42.46 | -19.38% | -3.30% | -1.43% |
| `max_total_waiting_time` (s) | 5121.37 ± 715.98 | 5664.57 ± 1257.87 | 5640.33 ± 828.38 | 5988.67 ± 298.63 | -16.93% | -5.72% | -6.18% |

## High

| Metric | FT | RB | LLM V1 | LLM V3 | V3 reduction vs FT | V3 reduction vs RB | V3 reduction vs LLM V1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 81.43 ± 3.88 | 91.22 ± 5.94 | 89.80 ± 3.53 | 94.29 ± 4.04 | -15.79% | -3.37% | -4.99% |
| `max_queue` (vehicles) | 167.00 ± 2.00 | 175.00 ± 10.82 | 170.33 ± 4.51 | 176.67 ± 5.69 | -5.79% | -0.95% | -3.72% |
| `mean_total_waiting_time` (s) | 4400.37 ± 210.85 | 5535.34 ± 617.31 | 5380.78 ± 147.97 | 5813.62 ± 518.62 | -32.12% | -5.03% | -8.04% |
| `max_total_waiting_time` (s) | 11921.10 ± 1297.47 | 17033.20 ± 5863.25 | 12366.90 ± 863.59 | 14109.20 ± 1067.15 | -18.35% | 17.17% | -14.09% |

## Imbalance

| Metric | FT | RB | LLM V1 | LLM V3 | V3 reduction vs FT | V3 reduction vs RB | V3 reduction vs LLM V1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 68.23 ± 2.70 | 73.45 ± 2.66 | 71.57 ± 2.94 | 76.61 ± 3.17 | -12.29% | -4.31% | -7.04% |
| `max_queue` (vehicles) | 169.33 ± 11.59 | 177.67 ± 12.42 | 176.33 ± 14.57 | 174.33 ± 10.69 | -2.95% | 1.88% | 1.13% |
| `mean_total_waiting_time` (s) | 3888.35 ± 264.13 | 4607.46 ± 210.39 | 4413.39 ± 186.39 | 5022.00 ± 284.71 | -29.16% | -9.00% | -13.79% |
| `max_total_waiting_time` (s) | 12912.63 ± 395.82 | 14599.93 ± 1539.71 | 13106.50 ± 714.25 | 17534.23 ± 2253.87 | -35.79% | -20.10% | -33.78% |
