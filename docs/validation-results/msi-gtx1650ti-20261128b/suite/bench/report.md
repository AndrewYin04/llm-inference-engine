# Benchmark suite (full profile)

## Optimization ladder

64 requests submitted at once, 5571 output tokens, median of 3 runs. Each step adds one change to the previous row; the last 5 rows are controls.

| Configuration | Change | Tokens/s | vs serial | p95 latency (s) | p95 TTFT (s) | Decode GPU ms/step | Steps | Occupancy | Host overhead (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| serial-naive | one request at a time, original engine | 50.2 | 1.00 | 103.75 | 102.72 | 17.68 | 5507 | 1.00 | 1672 |
| fixed-naive | fixed batching, 16 slots | 62.7 | 1.25 | 85.00 | 72.29 | 85.85 | 872 | 0.39 | 1945 |
| continuous-naive | continuous batching | 102.6 | 2.04 | 52.13 | 36.54 | 95.38 | 420 | 0.82 | 2206 |
| +gpu-select | greedy token chosen on the GPU | 106.6 | 2.12 | 50.11 | 35.05 | 96.29 | 419 | 0.82 | 5 |
| +fast-attention | grouped-query attention kernel | 121.5 | 2.42 | 43.75 | 30.37 | 85.02 | 420 | 0.82 | 5 |
| +fused-norm | fused residual+norm, RoPE, activation | 121.7 | 2.42 | 43.71 | 30.28 | 84.83 | 420 | 0.82 | 5 |
| +fused-gemm | QKV and gate/up projections merged | 125.7 | 2.50 | 42.32 | 29.37 | 81.77 | 420 | 0.82 | 5 |
| +cublaslt | cuBLASLt with tuned algorithms | 125.6 | 2.50 | 42.32 | 29.37 | 81.82 | 420 | 0.82 | 5 |
| +batched-prefill | admitted prompts prefilled together | 126.3 | 2.52 | 42.07 | 29.12 | 81.83 | 420 | 0.82 | 5 |
| +cuda-graphs | decode steps replayed from CUDA graphs | 126.3 | 2.52 | 42.08 | 29.10 | 82.06 | 419 | 0.82 | 5 |
| custom-gemm | top row with the weight-streaming decode GEMM | 253.4 | 5.05 | 21.62 | 17.41 | 29.20 | 420 | 0.82 | 4 |
| custom-fused-output | custom GEMM plus logits and argmax in one kernel | 248.9 | 4.96 | 22.03 | 17.71 | 30.29 | 419 | 0.82 | 4 |
| preset-optimized | --preset optimized, kernels chosen for this GPU | 253.5 | 5.05 | 21.61 | 17.41 | 29.18 | 420 | 0.82 | 4 |
| fixed-optimized | fixed batching with --preset optimized | 224.4 | 4.47 | 23.96 | 20.48 | 18.70 | 872 | 0.39 | 6 |
| serial-optimized | one request at a time with --preset optimized | 65.1 | 1.30 | 79.96 | 79.24 | 13.72 | 5507 | 1.00 | 33 |

- Scheduler effect, naive engine: continuous/fixed throughput 1.64x, p95 latency 0.61x (proposal: at least 1.25x and at most 1.25x).
- Scheduler effect, optimized engine: continuous/fixed throughput 1.13x, p95 latency 0.90x (proposal: at least 1.25x and at most 1.25x).

![Request timelines](ladder-timeline.svg)

## GPU time per operation

Continuous batching on the ladder workload with CUDA events around every operation (--op-timing, which disables graph replay).

| Engine | Phase | Operation | GPU ms | Share | ms per call |
| --- | ---: | ---: | ---: | ---: | ---: |
| naive | prefill | projection | 9620.2 | 0.808 | 150.315 |
| naive | prefill | attention | 1947.6 | 0.164 | 30.431 |
| naive | prefill | output | 180.4 | 0.015 | 2.819 |
| naive | prefill | activation | 61.3 | 0.005 | 0.958 |
| naive | prefill | norm | 31.7 | 0.003 | 0.495 |
| naive | prefill | rope | 29.2 | 0.002 | 0.456 |
| naive | prefill | residual | 23.6 | 0.002 | 0.369 |
| naive | prefill | kv_store | 6.5 | 0.001 | 0.101 |
| naive | prefill | embedding | 1.3 | 0.000 | 0.020 |
| naive | prefill | upload | 0.5 | 0.000 | 0.008 |
| naive | decode | projection | 27786.4 | 0.694 | 66.316 |
| naive | decode | output | 6718.4 | 0.168 | 16.034 |
| naive | decode | attention | 5245.3 | 0.131 | 12.519 |
| naive | decode | norm | 93.9 | 0.002 | 0.224 |
| naive | decode | activation | 54.4 | 0.001 | 0.130 |
| naive | decode | rope | 50.7 | 0.001 | 0.121 |
| naive | decode | residual | 48.3 | 0.001 | 0.115 |
| naive | decode | kv_store | 21.6 | 0.001 | 0.052 |
| naive | decode | embedding | 5.9 | 0.000 | 0.014 |
| naive | decode | upload | 3.2 | 0.000 | 0.008 |
| optimized | prefill | projection | 9245.5 | 0.950 | 184.911 |
| optimized | prefill | attention | 248.1 | 0.026 | 4.963 |
| optimized | prefill | output | 143.4 | 0.015 | 2.868 |
| optimized | prefill | activation | 34.3 | 0.004 | 0.685 |
| optimized | prefill | rope | 26.8 | 0.003 | 0.537 |
| optimized | prefill | residual | 26.2 | 0.003 | 0.523 |
| optimized | prefill | kv_store | 4.2 | 0.000 | 0.085 |
| optimized | prefill | embedding | 0.8 | 0.000 | 0.016 |
| optimized | prefill | norm | 0.5 | 0.000 | 0.010 |
| optimized | prefill | upload | 0.3 | 0.000 | 0.005 |
| optimized | decode | projection | 9160.8 | 0.750 | 21.863 |
| optimized | decode | output | 2498.4 | 0.205 | 5.963 |
| optimized | decode | attention | 376.5 | 0.031 | 0.899 |
| optimized | decode | residual | 64.1 | 0.005 | 0.153 |
| optimized | decode | rope | 44.4 | 0.004 | 0.106 |
| optimized | decode | activation | 43.5 | 0.004 | 0.104 |
| optimized | decode | kv_store | 21.4 | 0.002 | 0.051 |
| optimized | decode | embedding | 3.1 | 0.000 | 0.007 |
| optimized | decode | upload | 1.8 | 0.000 | 0.004 |
| optimized | decode | norm | 1.7 | 0.000 | 0.004 |

## Slot count

Optimized engine, ladder workload.

| Policy | Slots | Tokens/s | p95 latency (s) | Decode GPU ms/step | Occupancy |
| --- | ---: | ---: | ---: | ---: | ---: |
| fixed | 1 | 65.1 | 79.96 | 13.72 | 1.00 |
| fixed | 2 | 88.0 | 60.36 | 13.78 | 0.70 |
| fixed | 4 | 119.4 | 45.12 | 13.92 | 0.50 |
| fixed | 8 | 177.3 | 30.37 | 14.73 | 0.44 |
| fixed | 16 | 224.4 | 23.96 | 18.70 | 0.39 |
| continuous | 1 | 65.1 | 79.96 | 13.72 | 1.00 |
| continuous | 2 | 115.4 | 45.94 | 13.87 | 1.00 |
| continuous | 4 | 182.4 | 29.04 | 14.32 | 0.96 |
| continuous | 8 | 236.6 | 22.69 | 17.61 | 0.90 |
| continuous | 16 | 253.1 | 21.65 | 29.23 | 0.82 |

## Context length

16 requests of equal length, otherwise the optimized engine.

| Prompt | Final context | Attention | Tokens/s | Decode GPU ms/step | Prefill GPU ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 576 | naive | 316.7 | 48.22 | 1172.1 |
| 64 | 576 | fast | 431.9 | 34.94 | 1105.4 |
| 256 | 768 | naive | 234.7 | 57.34 | 5535.9 |
| 256 | 768 | fast | 359.8 | 35.75 | 4493.2 |
| 512 | 1024 | naive | 166.8 | 69.61 | 13471.7 |
| 512 | 1024 | fast | 292.1 | 36.79 | 9202.5 |

## Offered load

Poisson arrivals at fractions of the optimized engine's measured capacity (254 tokens/s, 2.91 requests/s); fixed batching uses a zero group timeout.

| Offered load | Arrivals/s | Policy | Tokens/s | p50 latency (s) | p95 latency (s) | p95 TTFT (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 0.73 | fixed | 54.2 | 2.02 | 4.43 | 2.69 |
| 0.25 | 0.73 | continuous | 54.2 | 1.19 | 3.28 | 0.42 |
| 0.50 | 1.46 | fixed | 106.2 | 2.59 | 5.13 | 2.80 |
| 0.50 | 1.46 | continuous | 108.1 | 1.35 | 3.91 | 0.60 |
| 0.75 | 2.18 | fixed | 148.4 | 3.92 | 6.73 | 4.78 |
| 0.75 | 2.18 | continuous | 159.5 | 1.60 | 4.57 | 0.69 |
| 1.00 | 2.91 | fixed | 180.7 | 4.49 | 6.85 | 4.54 |
| 1.00 | 2.91 | continuous | 208.3 | 1.93 | 5.34 | 0.74 |
| 1.50 | 4.37 | fixed | 194.8 | 8.18 | 11.88 | 9.10 |
| 1.50 | 4.37 | continuous | 242.0 | 5.39 | 11.75 | 3.55 |

