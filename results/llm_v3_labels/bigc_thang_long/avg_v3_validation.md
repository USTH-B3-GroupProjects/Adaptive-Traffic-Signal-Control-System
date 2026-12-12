# BigC Thăng Long — V3 validation against RB

Seeds used in this table are 2027, 2028.
Values are mean ± sample SD across seeds (ddof=1). Each run is summarized first.
All controllers use the same 5 s sample timestamps within each map, scenario, and seed.
Mean and maximum waiting time summarize snapshots of summed incoming-lane waiting time.

V3 uses `qwen3:4b-instruct-2507-q4_K_M` with `decision_context_multigroup_v1` and descriptive action labels.
V3 effective prompt SHA-256 is `065303404076eaa678ade97217ba223efcf1df23ec03057258e296baa697fd7f`.

A positive reduction means a lower V3 value. The reduction is calculated as 100 × (baseline mean − V3 mean) / baseline mean using unrounded means.
These seeds were used to check the frozen V3 candidate against RB.

## Low

| Metric | RB | LLM V3 | V3 reduction vs RB |
|---|---:|---:|---:|
| `mean_queue` (vehicles) | 7.24 ± 1.47 | 7.24 ± 1.47 | 0.00% |
| `max_queue` (vehicles) | 24.00 ± 5.66 | 24.00 ± 5.66 | 0.00% |
| `mean_total_waiting_time` (s) | 102.91 ± 28.11 | 102.91 ± 28.11 | 0.00% |
| `max_total_waiting_time` (s) | 478.60 ± 204.35 | 478.60 ± 204.35 | 0.00% |

## Medium

| Metric | RB | LLM V3 | V3 reduction vs RB |
|---|---:|---:|---:|
| `mean_queue` (vehicles) | 21.68 ± 0.09 | 21.68 ± 0.09 | 0.00% |
| `max_queue` (vehicles) | 61.50 ± 3.54 | 61.50 ± 3.54 | 0.00% |
| `mean_total_waiting_time` (s) | 309.50 ± 0.01 | 309.50 ± 0.01 | 0.00% |
| `max_total_waiting_time` (s) | 1272.90 ± 153.30 | 1272.90 ± 153.30 | 0.00% |

## High

| Metric | RB | LLM V3 | V3 reduction vs RB |
|---|---:|---:|---:|
| `mean_queue` (vehicles) | 37.36 ± 0.36 | 37.36 ± 0.36 | 0.00% |
| `max_queue` (vehicles) | 92.50 ± 2.12 | 92.50 ± 2.12 | 0.00% |
| `mean_total_waiting_time` (s) | 527.10 ± 8.24 | 527.10 ± 8.24 | 0.00% |
| `max_total_waiting_time` (s) | 1961.55 ± 8.84 | 1961.55 ± 8.84 | 0.00% |

## Imbalance

| Metric | RB | LLM V3 | V3 reduction vs RB |
|---|---:|---:|---:|
| `mean_queue` (vehicles) | 44.20 ± 0.19 | 44.20 ± 0.19 | 0.00% |
| `max_queue` (vehicles) | 132.00 ± 5.66 | 132.00 ± 5.66 | 0.00% |
| `mean_total_waiting_time` (s) | 624.57 ± 4.97 | 624.57 ± 4.97 | 0.00% |
| `max_total_waiting_time` (s) | 2786.95 ± 27.79 | 2786.95 ± 27.79 | 0.00% |
