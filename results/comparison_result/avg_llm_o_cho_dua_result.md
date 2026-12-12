# Ô Chợ Dừa: FT–RB–LLM comparison

Seeds: 57, 367, 1024.

Values are mean ± sample SD across three seeds (ddof=1).
Each run's metrics are calculated before aggregation across seeds.

Reduction (%) = (baseline mean − LLM mean) / baseline mean × 100.
Positive = LLM better; negative = LLM worse; N/A = zero baseline.

## Low

| Metric | FT (mean ± SD) | RB (mean ± SD) | LLM (mean ± SD) | LLM reduction vs FT | LLM reduction vs RB |
|---|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 18.63 ± 0.59 | 19.14 ± 0.76 | 19.04 ± 0.74 | -2.17% | 0.54% |
| `max_queue` (vehicles) | 37.33 ± 2.08 | 40.67 ± 3.06 | 41.67 ± 2.08 | -11.61% | -2.46% |
| `mean_total_waiting_time` (s) | 769.96 ± 52.65 | 844.17 ± 34.91 | 832.78 ± 25.42 | -8.16% | 1.35% |
| `max_total_waiting_time` (s) | 2004.23 ± 68.03 | 2402.50 ± 394.19 | 2232.03 ± 189.42 | -11.37% | 7.10% |

## Medium

| Metric | FT (mean ± SD) | RB (mean ± SD) | LLM (mean ± SD) | LLM reduction vs FT | LLM reduction vs RB |
|---|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 39.11 ± 0.71 | 41.57 ± 1.39 | 41.69 ± 1.71 | -6.59% | -0.30% |
| `max_queue` (vehicles) | 77.33 ± 1.15 | 87.00 ± 5.00 | 87.67 ± 4.51 | -13.36% | -0.77% |
| `mean_total_waiting_time` (s) | 1906.26 ± 67.94 | 2203.15 ± 192.10 | 2243.61 ± 185.55 | -17.70% | -1.84% |
| `max_total_waiting_time` (s) | 5121.37 ± 715.98 | 5664.57 ± 1257.87 | 5640.33 ± 828.38 | -10.13% | 0.43% |

## High

| Metric | FT (mean ± SD) | RB (mean ± SD) | LLM (mean ± SD) | LLM reduction vs FT | LLM reduction vs RB |
|---|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 81.43 ± 3.88 | 91.22 ± 5.94 | 89.80 ± 3.53 | -10.28% | 1.55% |
| `max_queue` (vehicles) | 167.00 ± 2.00 | 175.00 ± 10.82 | 170.33 ± 4.51 | -2.00% | 2.67% |
| `mean_total_waiting_time` (s) | 4400.37 ± 210.85 | 5535.34 ± 617.31 | 5380.78 ± 147.97 | -22.28% | 2.79% |
| `max_total_waiting_time` (s) | 11921.10 ± 1297.47 | 17033.20 ± 5863.25 | 12366.90 ± 863.59 | -3.74% | 27.40% |

## Imbalance

| Metric | FT (mean ± SD) | RB (mean ± SD) | LLM (mean ± SD) | LLM reduction vs FT | LLM reduction vs RB |
|---|---:|---:|---:|---:|---:|
| `mean_queue` (vehicles) | 68.23 ± 2.70 | 73.45 ± 2.66 | 71.57 ± 2.94 | -4.91% | 2.55% |
| `max_queue` (vehicles) | 169.33 ± 11.59 | 177.67 ± 12.42 | 176.33 ± 14.57 | -4.13% | 0.75% |
| `mean_total_waiting_time` (s) | 3888.35 ± 264.13 | 4607.46 ± 210.39 | 4413.39 ± 186.39 | -13.50% | 4.21% |
| `max_total_waiting_time` (s) | 12912.63 ± 395.82 | 14599.93 ± 1539.71 | 13106.50 ± 714.25 | -1.50% | 10.23% |

