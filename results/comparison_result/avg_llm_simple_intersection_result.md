# Simple intersection: FT–RB–LLM comparison

Seeds: 57, 367, 1024.

Values are mean ± sample SD across three seeds (ddof=1).
Each run's metrics are calculated before aggregation across seeds.

Reduction (%) = (baseline mean − LLM mean) / baseline mean × 100.
Positive = LLM better; negative = LLM worse; N/A = zero baseline.

Note: FT/RB values come from existing comparison files.
Their sampling windows still require confirmation from the original summaries or logs.

## Low

| Metric | FT (mean ± SD) | RB (mean ± SD) | LLM (mean ± SD) | LLM reduction vs FT | LLM reduction vs RB |
|---|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 4.96 ± 0.04 | 3.62 ± 0.11 | 3.62 ± 0.11 | 27.01% | 0.00% |
| `max_queue` (vehicles) | 18.00 ± 1.00 | 13.00 ± 1.00 | 13.00 ± 1.00 | 27.78% | 0.00% |
| `mean_total_waiting_time` (s) | 97.88 ± 1.07 | 51.50 ± 1.62 | 51.50 ± 1.62 | 47.39% | 0.00% |
| `max_total_waiting_time` (s) | 567.63 ± 24.16 | 281.50 ± 49.75 | 281.50 ± 49.75 | 50.41% | 0.00% |

## Medium

| Metric | FT (mean ± SD) | RB (mean ± SD) | LLM (mean ± SD) | LLM reduction vs FT | LLM reduction vs RB |
|---|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 12.93 ± 0.39 | 9.48 ± 0.18 | 9.48 ± 0.18 | 26.67% | 0.00% |
| `max_queue` (vehicles) | 35.67 ± 2.89 | 28.00 ± 1.00 | 28.00 ± 1.00 | 21.50% | 0.00% |
| `mean_total_waiting_time` (s) | 238.83 ± 8.04 | 131.17 ± 2.95 | 131.17 ± 2.95 | 45.08% | 0.00% |
| `max_total_waiting_time` (s) | 1037.87 ± 74.52 | 586.27 ± 63.43 | 586.27 ± 63.43 | 43.51% | 0.00% |

## High

| Metric | FT (mean ± SD) | RB (mean ± SD) | LLM (mean ± SD) | LLM reduction vs FT | LLM reduction vs RB |
|---|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 45.58 ± 2.86 | 42.07 ± 3.47 | 41.16 ± 3.10 | 9.71% | 2.18% |
| `max_queue` (vehicles) | 93.33 ± 3.21 | 92.67 ± 2.08 | 95.67 ± 9.71 | -2.50% | -3.24% |
| `mean_total_waiting_time` (s) | 939.12 ± 75.53 | 693.94 ± 51.83 | 681.01 ± 58.16 | 27.48% | 1.86% |
| `max_total_waiting_time` (s) | 3160.43 ± 357.15 | 2471.07 ± 219.77 | 2631.10 ± 268.37 | 16.75% | -6.48% |

## Imbalance

| Metric | FT (mean ± SD) | RB (mean ± SD) | LLM (mean ± SD) | LLM reduction vs FT | LLM reduction vs RB |
|---|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 82.78 ± 6.97 | 38.56 ± 4.49 | 75.32 ± 3.84 | 9.01% | -95.34% |
| `max_queue` (vehicles) | 259.67 ± 34.12 | 119.67 ± 3.79 | 243.67 ± 26.50 | 6.16% | -103.62% |
| `mean_total_waiting_time` (s) | 1850.26 ± 111.75 | 692.27 ± 126.49 | 1264.21 ± 35.99 | 31.67% | -82.62% |
| `max_total_waiting_time` (s) | 10014.07 ± 387.89 | 4879.00 ± 1033.06 | 7354.07 ± 308.55 | 26.56% | -50.73% |

