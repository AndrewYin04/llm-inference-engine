# Benchmark suite (quick profile)

## Optimization ladder

24 requests submitted at once, 519 output tokens, median of 1 runs. Each step adds one change to the previous row; the last three rows are controls.

| Configuration | Change | Tokens/s | vs serial | p95 latency (s) | p95 TTFT (s) | Decode GPU ms/step | Steps | Occupancy | Host overhead (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| serial-naive | one request at a time, original engine | 46.0 | 1.00 | 10.94 | 10.80 | 16.31 | 495 | 1.00 | 150 |
| fixed-naive | fixed batching, 16 slots | 52.8 | 1.15 | 9.66 | 7.55 | 78.37 | 84 | 0.37 | 176 |
| continuous-naive | continuous batching | 66.9 | 1.45 | 7.70 | 4.54 | 84.67 | 53 | 0.58 | 198 |
| +gpu-select | greedy token chosen on the GPU | 68.4 | 1.49 | 7.54 | 4.45 | 85.27 | 53 | 0.58 | 1 |
| +fast-attention | grouped-query attention kernel | 73.2 | 1.59 | 7.05 | 4.13 | 80.19 | 53 | 0.58 | 1 |
| +fused-norm | fused residual+norm, RoPE, activation | 73.3 | 1.59 | 7.04 | 4.12 | 80.04 | 53 | 0.58 | 1 |
| +fused-gemm | QKV and gate/up projections merged | 75.8 | 1.65 | 6.81 | 4.00 | 76.97 | 53 | 0.58 | 1 |
| +cublaslt | cuBLASLt with tuned algorithms | 75.2 | 1.64 | 6.81 | 4.01 | 77.85 | 53 | 0.58 | 1 |
| +custom-gemm | weight-streaming decode GEMM instead of cuBLASLt | 129.7 | 2.82 | 3.96 | 3.23 | 23.04 | 53 | 0.58 | 1 |
| +fused-output | logits and argmax in one kernel | 128.7 | 2.80 | 3.99 | 3.24 | 23.69 | 53 | 0.58 | 1 |
| +batched-prefill | admitted prompts prefilled together | 149.9 | 3.26 | 3.42 | 2.74 | 23.72 | 53 | 0.58 | 1 |
| +cuda-graphs | decode steps replayed from CUDA graphs | 147.0 | 3.19 | 3.49 | 2.81 | 23.82 | 53 | 0.58 | 1 |
| fixed-optimized | fixed batching with every engine optimization | 142.7 | 3.10 | 3.51 | 3.15 | 17.99 | 84 | 0.37 | 1 |
| serial-optimized | one request at a time with every engine optimization | 54.5 | 1.18 | 9.22 | 9.09 | 13.68 | 495 | 1.00 | 3 |
| optimized-cublaslt | every optimization, cuBLASLt instead of the custom GEMM | 89.7 | 1.95 | 5.70 | 3.36 | 67.70 | 53 | 0.58 | 1 |

- Scheduler effect, naive engine: continuous/fixed throughput 1.27x, p95 latency 0.80x (proposal: at least 1.25x and at most 1.25x).
- Scheduler effect, optimized engine: continuous/fixed throughput 1.03x, p95 latency 0.99x (proposal: at least 1.25x and at most 1.25x).

![Request timelines](ladder-timeline.svg)

## GPU time per operation

Continuous batching on the ladder workload with CUDA events around every operation (--op-timing, which disables graph replay).

| Engine | Phase | Operation | GPU ms | Share | ms per call |
| --- | ---: | ---: | ---: | ---: | ---: |
| naive | prefill | projection | 2702.4 | 0.879 | 112.602 |
| naive | prefill | attention | 263.0 | 0.086 | 10.959 |
| naive | prefill | output | 67.6 | 0.022 | 2.818 |
| naive | prefill | activation | 15.1 | 0.005 | 0.630 |
| naive | prefill | norm | 8.9 | 0.003 | 0.370 |
| naive | prefill | rope | 7.9 | 0.003 | 0.327 |
| naive | prefill | residual | 6.3 | 0.002 | 0.263 |
| naive | prefill | kv_store | 1.9 | 0.001 | 0.079 |
| naive | prefill | embedding | 0.3 | 0.000 | 0.012 |
| naive | prefill | upload | 0.2 | 0.000 | 0.006 |
| naive | decode | projection | 3339.3 | 0.745 | 64.217 |
| naive | decode | output | 807.0 | 0.180 | 15.520 |
| naive | decode | attention | 305.8 | 0.068 | 5.881 |
| naive | decode | norm | 11.6 | 0.003 | 0.224 |
| naive | decode | rope | 5.8 | 0.001 | 0.112 |
| naive | decode | residual | 5.6 | 0.001 | 0.107 |
| naive | decode | activation | 5.5 | 0.001 | 0.106 |
| naive | decode | kv_store | 2.7 | 0.001 | 0.051 |
| naive | decode | embedding | 0.6 | 0.000 | 0.011 |
| naive | decode | upload | 0.4 | 0.000 | 0.007 |
| optimized | prefill | projection | 2120.5 | 0.962 | 302.934 |
| optimized | prefill | attention | 40.5 | 0.018 | 5.791 |
| optimized | prefill | output | 20.7 | 0.009 | 2.963 |
| optimized | prefill | activation | 8.2 | 0.004 | 1.171 |
| optimized | prefill | rope | 6.2 | 0.003 | 0.892 |
| optimized | prefill | residual | 5.8 | 0.003 | 0.829 |
| optimized | prefill | kv_store | 0.8 | 0.000 | 0.116 |
| optimized | prefill | embedding | 0.2 | 0.000 | 0.022 |
| optimized | prefill | norm | 0.1 | 0.000 | 0.015 |
| optimized | prefill | upload | 0.0 | 0.000 | 0.005 |
| optimized | decode | projection | 916.7 | 0.725 | 17.296 |
| optimized | decode | output | 303.2 | 0.240 | 5.722 |
| optimized | decode | attention | 24.3 | 0.019 | 0.459 |
| optimized | decode | residual | 7.6 | 0.006 | 0.144 |
| optimized | decode | rope | 4.7 | 0.004 | 0.089 |
| optimized | decode | activation | 4.6 | 0.004 | 0.087 |
| optimized | decode | kv_store | 2.6 | 0.002 | 0.049 |
| optimized | decode | embedding | 0.4 | 0.000 | 0.007 |
| optimized | decode | upload | 0.2 | 0.000 | 0.004 |
| optimized | decode | norm | 0.2 | 0.000 | 0.004 |

## Slot count

Optimized engine, ladder workload.

| Policy | Slots | Tokens/s | p95 latency (s) | Decode GPU ms/step | Occupancy |
| --- | ---: | ---: | ---: | ---: | ---: |
| fixed | 1 | 54.5 | 9.22 | 13.68 | 1.00 |
| fixed | 2 | 75.0 | 6.79 | 13.73 | 0.75 |
| fixed | 4 | 101.5 | 5.04 | 13.88 | 0.59 |
| fixed | 8 | 128.1 | 3.93 | 14.81 | 0.46 |
| fixed | 16 | 142.7 | 3.51 | 17.98 | 0.37 |
| continuous | 1 | 54.5 | 9.22 | 13.68 | 1.00 |
| continuous | 2 | 83.0 | 6.07 | 13.78 | 0.97 |
| continuous | 4 | 118.0 | 4.37 | 14.13 | 0.96 |
| continuous | 8 | 135.1 | 3.66 | 16.36 | 0.78 |
| continuous | 16 | 147.2 | 3.50 | 24.14 | 0.59 |

## Context length

16 requests of equal length, otherwise the optimized engine.

| Prompt | Final context | Attention | Tokens/s | Decode GPU ms/step | Prefill GPU ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 192 | naive | 324.6 | 40.17 | 1165.9 |
| 64 | 192 | fast | 366.4 | 35.03 | 1104.6 |
| 256 | 384 | naive | 173.5 | 49.12 | 5511.6 |
| 256 | 384 | fast | 225.2 | 36.02 | 4480.8 |
| 512 | 640 | naive | 96.5 | 61.08 | 13410.0 |
| 512 | 640 | fast | 147.1 | 37.12 | 9172.2 |

## Offered load

Poisson arrivals at fractions of the optimized engine's measured capacity (147 tokens/s, 6.80 requests/s); fixed batching uses a zero group timeout.

| Offered load | Arrivals/s | Policy | Tokens/s | p50 latency (s) | p95 latency (s) | p95 TTFT (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 1.70 | fixed | 35.4 | 0.44 | 1.03 | 0.61 |
| 0.25 | 1.70 | continuous | 35.4 | 0.45 | 0.96 | 0.28 |
| 0.50 | 3.40 | fixed | 64.8 | 0.87 | 1.17 | 0.94 |
| 0.50 | 3.40 | continuous | 68.1 | 0.54 | 1.15 | 0.31 |
| 0.75 | 5.10 | fixed | 84.0 | 1.19 | 1.68 | 1.31 |
| 0.75 | 5.10 | continuous | 96.8 | 0.61 | 1.59 | 0.29 |
| 1.00 | 6.80 | fixed | 94.1 | 1.51 | 2.61 | 1.90 |
| 1.00 | 6.80 | continuous | 115.2 | 0.79 | 1.89 | 0.36 |
| 1.50 | 10.19 | fixed | 113.1 | 1.70 | 3.07 | 1.80 |
| 1.50 | 10.19 | continuous | 133.5 | 1.68 | 3.50 | 0.66 |

