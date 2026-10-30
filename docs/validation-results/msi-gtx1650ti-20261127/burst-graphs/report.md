# Scheduler comparison on NVIDIA GeForce GTX 1650 Ti

64 requests, 16 slots, 3 runs per policy, seed 37, all submitted at the start. 5571 requested output tokens, EOS ignored.

| Median over runs | Fixed | Continuous | Continuous / fixed |
| --- | ---: | ---: | ---: |
| Output tokens per second | 64.0 | 107.0 | 1.67 |
| p50 request latency (s) | 47.35 | 28.17 | 0.60 |
| p95 request latency (s) | 83.17 | 49.91 | 0.60 |
| p95 time to first token (s) | 70.91 | 34.89 | 0.49 |
| Decode steps | 872 | 419 | 0.48 |
| Slot occupancy | 0.39 | 0.82 | 2.08 |
| Executor busy fraction | 1.00 | 1.00 | 1.00 |

- Throughput target (at least 1.25x): met (1.67x).
- p95 latency limit (at most 1.25x): met (0.60x).
- Requests whose tokens differ between policies: 0 of 64.

![Request timeline of the last run of each policy](timeline.svg)
