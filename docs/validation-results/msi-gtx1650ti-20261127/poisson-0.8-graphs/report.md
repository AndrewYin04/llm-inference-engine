# Scheduler comparison on NVIDIA GeForce GTX 1650 Ti

64 requests, 16 slots, 3 runs per policy, seed 37, Poisson arrivals at 0.8/s. 4982 requested output tokens, EOS ignored.

| Median over runs | Fixed | Continuous | Continuous / fixed |
| --- | ---: | ---: | ---: |
| Output tokens per second | 48.4 | 53.5 | 1.10 |
| p50 request latency (s) | 15.16 | 6.71 | 0.44 |
| p95 request latency (s) | 26.27 | 16.91 | 0.64 |
| p95 time to first token (s) | 15.58 | 0.58 | 0.04 |
| Decode steps | 1439 | 1004 | 0.70 |
| Slot occupancy | 0.21 | 0.31 | 1.43 |
| Executor busy fraction | 0.99 | 0.99 | 1.00 |

- Throughput target (at least 1.25x): not met (1.10x).
- p95 latency limit (at most 1.25x): met (0.64x).
- Requests whose tokens differ between policies: 2 of 64.

![Request timeline of the last run of each policy](timeline.svg)
