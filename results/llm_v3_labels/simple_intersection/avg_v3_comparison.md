# Simple intersection — FT, RB, LLM V1 and LLM V3

Seeds used in this table are 57, 367, 1024.
Values are mean ± sample SD across seeds (ddof=1). Each run is summarized first.
All controllers use the same 5 s sample timestamps within each map, scenario, and seed.
Mean and maximum waiting time summarize snapshots of summed incoming-lane waiting time.

V3 uses `qwen3:4b-instruct-2507-q4_K_M` with `decision_context_v1` and descriptive action labels.
V3 effective prompt SHA-256 is `065303404076eaa678ade97217ba223efcf1df23ec03057258e296baa697fd7f`.

A positive reduction means a lower V3 value. The reduction is calculated as 100 × (baseline mean − V3 mean) / baseline mean using unrounded means.
V3 versus V1 measures the combined changes to the prompt, observation, and action labels.
These comparison seeds were inspected during V1 evaluation.

## Low

| Metric | FT | RB | LLM V1 | LLM V3 | V3 reduction vs FT | V3 reduction vs RB | V3 reduction vs LLM V1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 4.96 ± 0.04 | 3.62 ± 0.11 | 3.62 ± 0.11 | 3.62 ± 0.11 | 27.01% | 0.00% | 0.00% |
| `max_queue` (vehicles) | 18.00 ± 1.00 | 13.00 ± 1.00 | 13.00 ± 1.00 | 13.00 ± 1.00 | 27.78% | 0.00% | 0.00% |
| `mean_total_waiting_time` (s) | 97.88 ± 1.07 | 51.50 ± 1.62 | 51.50 ± 1.62 | 51.50 ± 1.62 | 47.39% | 0.00% | 0.00% |
| `max_total_waiting_time` (s) | 567.63 ± 24.16 | 281.50 ± 49.75 | 281.50 ± 49.75 | 281.50 ± 49.75 | 50.41% | 0.00% | 0.00% |

## Medium

| Metric | FT | RB | LLM V1 | LLM V3 | V3 reduction vs FT | V3 reduction vs RB | V3 reduction vs LLM V1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 12.93 ± 0.39 | 9.48 ± 0.18 | 9.48 ± 0.18 | 9.50 ± 0.10 | 26.50% | -0.24% | -0.24% |
| `max_queue` (vehicles) | 35.67 ± 2.89 | 28.00 ± 1.00 | 28.00 ± 1.00 | 28.00 ± 1.00 | 21.50% | 0.00% | 0.00% |
| `mean_total_waiting_time` (s) | 238.83 ± 8.04 | 131.17 ± 2.95 | 131.17 ± 2.95 | 132.34 ± 1.34 | 44.59% | -0.90% | -0.90% |
| `max_total_waiting_time` (s) | 1037.87 ± 74.52 | 586.27 ± 63.43 | 586.27 ± 63.43 | 559.87 ± 54.66 | 46.06% | 4.50% | 4.50% |

## High

| Metric | FT | RB | LLM V1 | LLM V3 | V3 reduction vs FT | V3 reduction vs RB | V3 reduction vs LLM V1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 45.58 ± 2.86 | 42.07 ± 3.47 | 41.16 ± 3.10 | 42.99 ± 3.85 | 5.68% | -2.19% | -4.47% |
| `max_queue` (vehicles) | 93.33 ± 3.21 | 92.67 ± 2.08 | 95.67 ± 9.71 | 91.00 ± 11.27 | 2.50% | 1.80% | 4.88% |
| `mean_total_waiting_time` (s) | 939.12 ± 75.53 | 693.94 ± 51.83 | 681.01 ± 58.16 | 729.87 ± 70.47 | 22.28% | -5.18% | -7.18% |
| `max_total_waiting_time` (s) | 3160.43 ± 357.15 | 2471.07 ± 219.77 | 2631.10 ± 268.37 | 2664.13 ± 446.46 | 15.70% | -7.81% | -1.26% |

## Imbalance

| Metric | FT | RB | LLM V1 | LLM V3 | V3 reduction vs FT | V3 reduction vs RB | V3 reduction vs LLM V1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 82.78 ± 6.97 | 38.56 ± 4.49 | 75.32 ± 3.84 | 35.88 ± 2.29 | 56.65% | 6.95% | 52.36% |
| `max_queue` (vehicles) | 259.67 ± 34.12 | 119.67 ± 3.79 | 243.67 ± 26.50 | 105.33 ± 9.45 | 59.44% | 11.98% | 56.77% |
| `mean_total_waiting_time` (s) | 1850.26 ± 111.75 | 692.27 ± 126.49 | 1264.21 ± 35.99 | 640.12 ± 56.89 | 65.40% | 7.53% | 49.37% |
| `max_total_waiting_time` (s) | 10014.07 ± 387.89 | 4879.00 ± 1033.06 | 7354.07 ± 308.55 | 4126.27 ± 247.63 | 58.80% | 15.43% | 43.89% |
