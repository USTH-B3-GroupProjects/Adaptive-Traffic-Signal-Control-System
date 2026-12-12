# BigC Thăng Long — FT, RB, LLM V1 and LLM V3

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
| `mean_queue` (vehicles) | 5.82 ± 0.08 | 7.16 ± 0.81 | 7.16 ± 0.81 | 7.16 ± 0.81 | -23.00% | 0.00% | 0.00% |
| `max_queue` (vehicles) | 17.00 ± 1.73 | 23.00 ± 3.00 | 23.00 ± 3.00 | 23.00 ± 3.00 | -35.29% | 0.00% | 0.00% |
| `mean_total_waiting_time` (s) | 63.90 ± 0.44 | 98.68 ± 13.67 | 98.68 ± 13.67 | 98.68 ± 13.67 | -54.42% | 0.00% | 0.00% |
| `max_total_waiting_time` (s) | 250.13 ± 21.49 | 457.80 ± 96.84 | 457.80 ± 96.84 | 457.80 ± 96.84 | -83.02% | 0.00% | 0.00% |

## Medium

| Metric | FT | RB | LLM V1 | LLM V3 | V3 reduction vs FT | V3 reduction vs RB | V3 reduction vs LLM V1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 13.72 ± 0.36 | 22.14 ± 0.61 | 22.14 ± 0.61 | 22.14 ± 0.61 | -61.35% | 0.00% | 0.00% |
| `max_queue` (vehicles) | 31.00 ± 1.00 | 56.33 ± 4.73 | 56.33 ± 4.73 | 56.33 ± 4.73 | -81.72% | 0.00% | 0.00% |
| `mean_total_waiting_time` (s) | 151.21 ± 3.47 | 331.72 ± 8.41 | 331.72 ± 8.41 | 331.72 ± 8.41 | -119.37% | 0.00% | 0.00% |
| `max_total_waiting_time` (s) | 413.83 ± 48.14 | 1144.80 ± 48.87 | 1144.80 ± 48.87 | 1144.80 ± 48.87 | -176.63% | 0.00% | 0.00% |

## High

| Metric | FT | RB | LLM V1 | LLM V3 | V3 reduction vs FT | V3 reduction vs RB | V3 reduction vs LLM V1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 23.18 ± 0.31 | 38.46 ± 0.59 | 38.46 ± 0.59 | 38.46 ± 0.59 | -65.89% | 0.00% | 0.00% |
| `max_queue` (vehicles) | 48.00 ± 3.61 | 92.67 ± 5.69 | 92.67 ± 5.69 | 92.67 ± 5.69 | -93.06% | 0.00% | 0.00% |
| `mean_total_waiting_time` (s) | 255.94 ± 1.96 | 550.61 ± 10.62 | 550.61 ± 10.62 | 550.61 ± 10.62 | -115.13% | 0.00% | 0.00% |
| `max_total_waiting_time` (s) | 622.40 ± 43.18 | 1951.87 ± 31.93 | 1951.87 ± 31.93 | 1951.87 ± 31.93 | -213.60% | 0.00% | 0.00% |

## Imbalance

| Metric | FT | RB | LLM V1 | LLM V3 | V3 reduction vs FT | V3 reduction vs RB | V3 reduction vs LLM V1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 26.29 ± 0.22 | 44.27 ± 0.22 | 44.27 ± 0.22 | 44.27 ± 0.22 | -68.37% | 0.00% | 0.00% |
| `max_queue` (vehicles) | 70.67 ± 4.16 | 123.33 ± 2.31 | 123.33 ± 2.31 | 123.33 ± 2.31 | -74.53% | 0.00% | 0.00% |
| `mean_total_waiting_time` (s) | 295.64 ± 4.15 | 627.57 ± 1.27 | 627.57 ± 1.27 | 627.57 ± 1.27 | -112.27% | 0.00% | 0.00% |
| `max_total_waiting_time` (s) | 1101.30 ± 89.33 | 2679.60 ± 54.52 | 2679.60 ± 54.52 | 2679.60 ± 54.52 | -143.31% | 0.00% | 0.00% |
