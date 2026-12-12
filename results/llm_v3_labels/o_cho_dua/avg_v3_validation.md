# Ô Chợ Dừa — V3 validation against RB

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
| `mean_queue` (vehicles) | 18.36 ± 0.01 | 18.25 ± 0.11 | 0.59% |
| `max_queue` (vehicles) | 37.50 ± 2.12 | 36.00 ± 2.83 | 4.00% |
| `mean_total_waiting_time` (s) | 787.13 ± 41.84 | 777.02 ± 42.95 | 1.28% |
| `max_total_waiting_time` (s) | 2124.00 ± 36.63 | 1936.20 ± 15.27 | 8.84% |

## Medium

| Metric | RB | LLM V3 | V3 reduction vs RB |
|---|---:|---:|---:|
| `mean_queue` (vehicles) | 41.18 ± 0.15 | 45.27 ± 1.47 | -9.94% |
| `max_queue` (vehicles) | 87.00 ± 2.83 | 93.00 ± 2.83 | -6.90% |
| `mean_total_waiting_time` (s) | 2174.89 ± 91.21 | 2537.93 ± 280.16 | -16.69% |
| `max_total_waiting_time` (s) | 5709.20 ± 49.36 | 6735.45 ± 335.81 | -17.98% |

## High

| Metric | RB | LLM V3 | V3 reduction vs RB |
|---|---:|---:|---:|
| `mean_queue` (vehicles) | 86.56 ± 8.54 | 83.54 ± 7.04 | 3.49% |
| `max_queue` (vehicles) | 171.50 ± 31.82 | 164.00 ± 21.21 | 4.37% |
| `mean_total_waiting_time` (s) | 5133.47 ± 714.66 | 4989.12 ± 447.46 | 2.81% |
| `max_total_waiting_time` (s) | 13257.80 ± 2984.41 | 12002.10 ± 1082.30 | 9.47% |

## Imbalance

| Metric | RB | LLM V3 | V3 reduction vs RB |
|---|---:|---:|---:|
| `mean_queue` (vehicles) | 76.55 ± 2.87 | 75.84 ± 1.78 | 0.93% |
| `max_queue` (vehicles) | 185.00 ± 12.73 | 178.50 ± 9.19 | 3.51% |
| `mean_total_waiting_time` (s) | 4770.54 ± 138.06 | 4797.15 ± 124.84 | -0.56% |
| `max_total_waiting_time` (s) | 14160.75 ± 386.86 | 18381.10 ± 141.85 | -29.80% |
