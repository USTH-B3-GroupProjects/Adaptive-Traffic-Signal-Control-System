# Simple intersection — V3 validation against RB

Seeds used in this table are 2027, 2028.
Values are mean ± sample SD across seeds (ddof=1). Each run is summarized first.
All controllers use the same 5 s sample timestamps within each map, scenario, and seed.
Mean and maximum waiting time summarize snapshots of summed incoming-lane waiting time.

V3 uses `qwen3:4b-instruct-2507-q4_K_M` with `decision_context_v1` and descriptive action labels.
V3 effective prompt SHA-256 is `065303404076eaa678ade97217ba223efcf1df23ec03057258e296baa697fd7f`.

A positive reduction means a lower V3 value. The reduction is calculated as 100 × (baseline mean − V3 mean) / baseline mean using unrounded means.
These seeds were used to check the frozen V3 candidate against RB.

## Low

| Metric | RB | LLM V3 | V3 reduction vs RB |
|---|---:|---:|---:|
| `mean_queue` (vehicles) | 3.50 ± 0.16 | 3.50 ± 0.16 | 0.00% |
| `max_queue` (vehicles) | 14.50 ± 2.12 | 14.50 ± 2.12 | 0.00% |
| `mean_total_waiting_time` (s) | 50.55 ± 2.76 | 50.55 ± 2.76 | 0.00% |
| `max_total_waiting_time` (s) | 344.55 ± 74.32 | 344.55 ± 74.32 | 0.00% |

## Medium

| Metric | RB | LLM V3 | V3 reduction vs RB |
|---|---:|---:|---:|
| `mean_queue` (vehicles) | 9.57 ± 0.49 | 9.66 ± 0.26 | -0.98% |
| `max_queue` (vehicles) | 27.50 ± 0.71 | 29.00 ± 2.83 | -5.45% |
| `mean_total_waiting_time` (s) | 133.30 ± 6.76 | 135.15 ± 3.94 | -1.39% |
| `max_total_waiting_time` (s) | 597.25 ± 43.77 | 650.75 ± 75.02 | -8.96% |

## High

| Metric | RB | LLM V3 | V3 reduction vs RB |
|---|---:|---:|---:|
| `mean_queue` (vehicles) | 39.41 ± 3.15 | 38.54 ± 0.34 | 2.20% |
| `max_queue` (vehicles) | 86.00 ± 1.41 | 83.00 ± 4.24 | 3.49% |
| `mean_total_waiting_time` (s) | 666.36 ± 64.05 | 660.21 ± 14.56 | 0.92% |
| `max_total_waiting_time` (s) | 2312.55 ± 58.90 | 2427.05 ± 174.02 | -4.95% |

## Imbalance

| Metric | RB | LLM V3 | V3 reduction vs RB |
|---|---:|---:|---:|
| `mean_queue` (vehicles) | 38.78 ± 4.00 | 34.13 ± 3.03 | 11.99% |
| `max_queue` (vehicles) | 107.00 ± 14.14 | 103.50 ± 4.95 | 3.27% |
| `mean_total_waiting_time` (s) | 702.02 ± 67.44 | 600.98 ± 65.64 | 14.39% |
| `max_total_waiting_time` (s) | 3992.95 ± 213.90 | 3406.70 ± 83.86 | 14.68% |
