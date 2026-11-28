# Benchmark suite (full profile)

## Optimization ladder

64 requests submitted at once, 5571 output tokens, median of 3 runs. Each step adds one change to the previous row; the last three rows are controls.

| Configuration | Change | Tokens/s | vs serial | p95 latency (s) | p95 TTFT (s) | Decode GPU ms/step | Steps | Occupancy | Host overhead (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| serial-naive | one request at a time, original engine | 50.2 | 1.00 | 103.70 | 102.68 | 17.68 | 5507 | 1.00 | 1637 |
| fixed-naive | fixed batching, 16 slots | 62.7 | 1.25 | 84.98 | 72.28 | 85.86 | 872 | 0.39 | 1950 |
| continuous-naive | continuous batching | 102.7 | 2.05 | 52.04 | 36.45 | 95.35 | 419 | 0.82 | 2210 |
| +gpu-select | greedy token chosen on the GPU | 106.6 | 2.12 | 50.11 | 35.06 | 96.19 | 419 | 0.82 | 5 |
| +fast-attention | grouped-query attention kernel | 121.4 | 2.42 | 43.78 | 30.34 | 84.99 | 420 | 0.82 | 5 |
| +fused-norm | fused residual+norm, RoPE, activation | 121.7 | 2.42 | 43.68 | 30.26 | 84.80 | 420 | 0.82 | 5 |
| +fused-gemm | QKV and gate/up projections merged | 126.0 | 2.51 | 42.22 | 29.28 | 81.66 | 419 | 0.82 | 5 |
| +cublaslt | cuBLASLt with tuned algorithms | 125.8 | 2.51 | 42.28 | 29.34 | 81.71 | 420 | 0.82 | 5 |
| +custom-gemm | weight-streaming decode GEMM instead of cuBLASLt | 250.3 | 4.99 | 21.90 | 17.71 | 28.99 | 420 | 0.82 | 5 |
| +fused-output | logits and argmax in one kernel | 245.9 | 4.90 | 22.30 | 18.01 | 30.08 | 420 | 0.82 | 4 |
| +batched-prefill | admitted prompts prefilled together | 250.0 | 4.98 | 21.92 | 17.63 | 30.08 | 420 | 0.82 | 4 |
| +cuda-graphs | decode steps replayed from CUDA graphs | 249.2 | 4.96 | 22.00 | 17.69 | 30.26 | 420 | 0.82 | 4 |
| fixed-optimized | fixed batching with every engine optimization | 222.2 | 4.42 | 24.22 | 20.64 | 19.03 | 872 | 0.39 | 7 |
| serial-optimized | one request at a time with every engine optimization | 65.1 | 1.30 | 79.93 | 79.21 | 13.71 | 5507 | 1.00 | 33 |
| optimized-cublaslt | every optimization, cuBLASLt instead of the custom GEMM | 139.6 | 2.78 | 38.23 | 26.92 | 72.33 | 419 | 0.82 | 5 |

- Scheduler effect, naive engine: continuous/fixed throughput 1.64x, p95 latency 0.61x (proposal: at least 1.25x and at most 1.25x).
- Scheduler effect, optimized engine: continuous/fixed throughput 1.12x, p95 latency 0.91x (proposal: at least 1.25x and at most 1.25x).

![Request timelines](ladder-timeline.svg)

## GPU time per operation

Continuous batching on the ladder workload with CUDA events around every operation (--op-timing, which disables graph replay).

| Engine | Phase | Operation | GPU ms | Share | ms per call |
| --- | ---: | ---: | ---: | ---: | ---: |
| naive | prefill | projection | 9604.0 | 0.809 | 150.063 |
| naive | prefill | attention | 1940.6 | 0.163 | 30.321 |
| naive | prefill | output | 180.4 | 0.015 | 2.819 |
| naive | prefill | activation | 61.2 | 0.005 | 0.957 |
| naive | prefill | norm | 31.7 | 0.003 | 0.495 |
| naive | prefill | rope | 29.2 | 0.002 | 0.456 |
| naive | prefill | residual | 23.5 | 0.002 | 0.367 |
| naive | prefill | kv_store | 6.5 | 0.001 | 0.101 |
| naive | prefill | embedding | 1.2 | 0.000 | 0.020 |
| naive | prefill | upload | 0.6 | 0.000 | 0.009 |
| naive | decode | projection | 27850.2 | 0.694 | 66.310 |
| naive | decode | output | 6732.0 | 0.168 | 16.029 |
| naive | decode | attention | 5244.2 | 0.131 | 12.486 |
| naive | decode | norm | 93.9 | 0.002 | 0.224 |
| naive | decode | activation | 54.6 | 0.001 | 0.130 |
| naive | decode | rope | 50.9 | 0.001 | 0.121 |
| naive | decode | residual | 48.4 | 0.001 | 0.115 |
| naive | decode | kv_store | 21.7 | 0.001 | 0.052 |
| naive | decode | embedding | 5.7 | 0.000 | 0.014 |
| naive | decode | upload | 3.4 | 0.000 | 0.008 |
| optimized | prefill | projection | 9161.8 | 0.950 | 186.976 |
| optimized | prefill | attention | 246.2 | 0.026 | 5.025 |
| optimized | prefill | output | 140.5 | 0.015 | 2.867 |
| optimized | prefill | activation | 34.0 | 0.004 | 0.695 |
| optimized | prefill | rope | 26.5 | 0.003 | 0.542 |
| optimized | prefill | residual | 25.9 | 0.003 | 0.529 |
| optimized | prefill | kv_store | 4.1 | 0.000 | 0.084 |
| optimized | prefill | embedding | 0.8 | 0.000 | 0.016 |
| optimized | prefill | norm | 0.5 | 0.000 | 0.010 |
| optimized | prefill | upload | 0.3 | 0.000 | 0.005 |
| optimized | decode | projection | 8973.6 | 0.709 | 21.366 |
| optimized | decode | output | 3141.0 | 0.248 | 7.479 |
| optimized | decode | attention | 369.2 | 0.029 | 0.879 |
| optimized | decode | residual | 63.2 | 0.005 | 0.150 |
| optimized | decode | rope | 43.6 | 0.003 | 0.104 |
| optimized | decode | activation | 42.7 | 0.003 | 0.102 |
| optimized | decode | kv_store | 21.1 | 0.002 | 0.050 |
| optimized | decode | embedding | 3.2 | 0.000 | 0.008 |
| optimized | decode | upload | 1.9 | 0.000 | 0.005 |
| optimized | decode | norm | 1.6 | 0.000 | 0.004 |

## Slot count

Optimized engine, ladder workload.

| Policy | Slots | Tokens/s | p95 latency (s) | Decode GPU ms/step | Occupancy |
| --- | ---: | ---: | ---: | ---: | ---: |
| fixed | 1 | 65.1 | 79.93 | 13.71 | 1.00 |
| fixed | 2 | 88.1 | 60.31 | 13.77 | 0.70 |
| fixed | 4 | 119.5 | 45.06 | 13.90 | 0.50 |
| fixed | 8 | 177.3 | 30.37 | 14.73 | 0.44 |
| fixed | 16 | 222.0 | 24.24 | 19.05 | 0.39 |
| continuous | 1 | 65.2 | 79.92 | 13.71 | 1.00 |
| continuous | 2 | 115.6 | 45.86 | 13.85 | 1.00 |
| continuous | 4 | 183.0 | 28.93 | 14.27 | 0.96 |
| continuous | 8 | 236.5 | 22.69 | 17.62 | 0.90 |
| continuous | 16 | 249.3 | 21.99 | 30.30 | 0.82 |

## Context length

16 requests of equal length, otherwise the optimized engine.

| Prompt | Final context | Attention | Tokens/s | Decode GPU ms/step | Prefill GPU ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 576 | naive | 309.1 | 49.56 | 1167.0 |
| 64 | 576 | fast | 416.9 | 36.20 | 1112.1 |
| 256 | 768 | naive | 231.1 | 58.43 | 5523.7 |
| 256 | 768 | fast | 349.6 | 36.99 | 4484.4 |
| 512 | 1024 | naive | 165.5 | 70.47 | 13419.8 |
| 512 | 1024 | fast | 285.5 | 38.09 | 9179.8 |

## Offered load

Poisson arrivals at fractions of the optimized engine's measured capacity (249 tokens/s, 2.86 requests/s); fixed batching uses a zero group timeout.

| Offered load | Arrivals/s | Policy | Tokens/s | p50 latency (s) | p95 latency (s) | p95 TTFT (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 0.72 | fixed | 53.3 | 1.96 | 4.44 | 2.57 |
| 0.25 | 0.72 | continuous | 53.3 | 1.19 | 3.27 | 0.42 |
| 0.50 | 1.43 | fixed | 105.7 | 2.49 | 4.98 | 2.77 |
| 0.50 | 1.43 | continuous | 106.3 | 1.33 | 3.90 | 0.59 |
| 0.75 | 2.15 | fixed | 149.0 | 3.72 | 6.07 | 4.40 |
| 0.75 | 2.15 | continuous | 157.0 | 1.59 | 4.56 | 0.68 |
| 1.00 | 2.86 | fixed | 182.9 | 4.66 | 7.30 | 5.49 |
| 1.00 | 2.86 | continuous | 205.2 | 1.93 | 5.33 | 0.74 |
| 1.50 | 4.29 | fixed | 193.3 | 8.15 | 11.88 | 9.04 |
| 1.50 | 4.29 | continuous | 238.7 | 5.28 | 12.03 | 3.54 |

