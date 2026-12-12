# LLM V3 decision diagnostics

Comparison uses seeds 57, 367, and 1024. Validation uses seeds 2027 and 2028.
Each row pools all four scenarios for one map and seed set.

A call attempt is a logged model decision or a fallback when both actions were allowed. Calls that returned a valid action and fallbacks are reported as shares of attempts. Timing constraints bypass inference and are counted separately.

Latency uses the median and nearest-rank p95 of the logged wall-clock times. Per-step latency sums the sequential call times across TLSs for steps with at least one attempt and excludes time spent advancing SUMO. RB agreement compares executed actions, including NOOP, at the same TLS and sample time.

| Seed set | Map | Call attempts | Valid actions | Fallbacks | Timing-only decisions | Call latency p50 / p95 (s) | Step latency p50 / p95 (s) | Executed actions matching RB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Comparison | Simple intersection | 1,623 | 1,623 (100.00%) | 0 (0.00%) | 7,017 | 3.351 / 3.649 | 3.351 / 3.649 | 6,763 / 8,640 |
| Comparison | Ô Chợ Dừa | 1,962 | 1,962 (100.00%) | 0 (0.00%) | 10,998 | 10.108 / 12.274 | 10.108 / 12.274 | 7,893 / 12,960 |
| Comparison | BigC Thăng Long | 6,768 | 6,768 (100.00%) | 0 (0.00%) | 45,072 | 5.664 / 5.966 | 5.736 / 16.971 | 51,840 / 51,840 |
| Validation | Simple intersection | 1,071 | 1,071 (100.00%) | 0 (0.00%) | 4,689 | 1.244 / 1.355 | 1.244 / 1.355 | 4,426 / 5,760 |
| Validation | Ô Chợ Dừa | 1,267 | 1,267 (100.00%) | 0 (0.00%) | 7,373 | 5.501 / 6.096 | 5.501 / 6.096 | 5,068 / 8,640 |
| Validation | BigC Thăng Long | 4,566 | 4,566 (100.00%) | 0 (0.00%) | 29,994 | 2.088 / 6.201 | 5.339 / 13.926 | 34,560 / 34,560 |
