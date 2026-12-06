# Supporting report results

These notes preserve the detailed experiments behind the final report. They describe recorded runs from November 28–30, 2026. The [report](../report/paper.tex) contains the main comparisons and a short appendix, while the records linked below retain the individual measurements and failed comparisons.

## Cache capacity

Each cached token uses 32 KiB across the model. That includes keys and values for 16 layers, eight KV heads per layer, 64 values per head and two bytes per BF16 value. A 2,048-token slot therefore reserves 64 MiB, and the 16 slots reserve 1 GiB.

In the synthetic `ragged-16` fixture, live history occupies 110.47 MiB of that 1,024 MiB reservation. Hypothetical 16-token pages would assign 113 MiB to the same prefixes, including 2.53 MiB of unused page tails. The calculation excludes page tables, allocator metadata and a spare pool. Paging is not implemented, so the engine still allocates the full 1 GiB. A preallocated page pool of the same size would make unused space reusable rather than reduce the allocation by itself.

The [cache layout and capacity note](cache-capacity.md#useful-history-versus-reserved-space) gives the full fixture table. The [recorded calculation](validation-results/vista-gh200-20261128/attention-fixture-1177696/cache-budget.json) comes from [cache_budget.py](../python/cache_budget.py). These are logical byte counts, not measured GPU traffic or average benchmark utilization.

## Cache fusion

Tu's experimental kernel combines rotary position encoding, or RoPE, with the KV-cache write. It stores each rounded rotated key directly in the cache while retaining the query and key outputs and copying the values. The main engine performs the rotation and append separately.

Four processes on the Vista GH200 compared six shapes. Each process used 31 paired CUDA-event samples per variant after three warmups, alternating the order of the separate and fused kernels. Input reset was outside the timed interval. The component outputs matched byte for byte. At 16 decode rows and RoPE factor 8, the first run fell from 6.016 to 4.544 microseconds per layer. The median speedup across four processes was 1.358×.

| Case | Median speedup | Range across four processes |
| --- | ---: | ---: |
| Decode, 1 row, factor 8 | 1.317× | 1.283–1.358× |
| Decode, 4 rows, factor 8 | 1.289× | 1.285–1.317× |
| Decode, 16 rows, factor 8 | 1.358× | 1.324–1.371× |
| Decode, 16 rows, factor 32 | 1.337× | 1.324–1.378× |
| Packed prefill, 128 tokens, factor 8 | 1.304× | 1.289–1.315× |
| Packed prefill, 512 tokens, factor 8 | 1.137× | 1.136–1.148× |

The [component record](validation-results/vista-cache-fusion-20261130/README.md#repeated-component-timing) supplies the protocol and raw files. The [figure](../report/figures/cache-fusion.pdf) plots the median and range from the [generated data](../report/generated/cache-fusion.csv). These ratios summarize the four per-process ratios rather than pooled samples.

### Correctness checks

The fixture compares query, key and value outputs including padding. It then checks every cache element and the attention result across all six cases. A separate stale-tail test compares a clean cache with finite old data under all four attention/fusion combinations. It packs prompts and appends tokens in three orders while a control confirms that the old data remains. The [stale-tail record](validation-results/vista-cache-fusion-20261130/README.md#stale-tail-isolation) gives the checked lengths, counts and sanitizer results.

Those component tests do not exercise engine slot ownership. The later model tests reuse a slot containing 513 consumed tokens for a four-token prompt beside a live request, then check graph replay and switching fusion on and off. They pass on the GH200 with eight accepted near-tie token differences, four with fusion disabled. The full-model memcheck run reports zero errors. This is a qualified numerical pass, not a claim that every model output matches byte for byte. The [model test record](validation-results/vista-cache-model-20261130/README.md#correctness-and-memory-safety) links both logs.

### Whole-engine measurements

The fixed 16-slot control ran five pairs on the GH200 with cuBLAS fused projections and CUDA graphs in job 1182854 on `c642-001`. Each run processed the same 64 requests and 5,571 generated tokens. Exact tokens and prefill groups matched across all ten runs.

| Metric | Separate median [range] | Fused median [range] |
| --- | ---: | ---: |
| Throughput, tokens/s | 3,897.59 [3,896.85–3,900.56] | 3,918.50 [3,915.98–3,920.21] |
| p95 latency, ms | 1,342.34 [1,341.24–1,342.64] | 1,335.18 [1,334.45–1,335.94] |
| Elapsed time, ms | 1,429.34 [1,428.26–1,429.62] | 1,421.72 [1,421.10–1,422.63] |

This is a 0.54% throughput gain in one allocation. The component improvement affects a small fraction of inference because projections and the other layer operations remain. We have no new Nsight profile showing a bottleneck shift for this extension.

Continuous controls with the same projection backend completed five pairs at one and four slots. Their throughput ratios were 1.0048× and 0.9884×. The four-slot ranges overlap. At 16 slots, one request failed exact token equality and the prefill count changed from 50 to 49. The original cuBLASLt-preset experiment also failed token equality at one slot, where prefill grouping cannot explain the difference. Neither experiment establishes a consistent continuous-batching gain.

The [model-backed record](validation-results/vista-cache-model-20261130/README.md#end-to-end-experiments) preserves all completed and aborted controls. The optional kernel remains on `feature/tu-cache-followup` and is disabled in its optimized preset. The [runbook](vista-runbook.md#cache-fusion-experiment) pins the source and commands. The older component record's pending model checks were followed by these later model-backed runs.

## Instrumentation

The engine places a CUDA event pair around each forward pass. The interval includes GPU work and gaps between it. Subtracting it from executor wall time measures time outside those event intervals, not all CPU activity or every gap between kernels. With `--op-timing`, additional events surround each operation class and graph replay is disabled.

NVTX ranges identify each prefill and decode call in Nsight Systems. Per-request records include arrival, admission, first-token and finish times. From those records we calculate latency percentiles and time to first token. Slot occupancy is the mean number of active decode rows divided by the available slots. The summaries also report decode steps.

The timing and request records are implemented in [engine.cu](../engine/engine.cu), [runtime.cpp](../engine/runtime.cpp) and [main.cpp](../engine/main.cpp). The earlier [event-span figure](../report/figures/phase-accounting.pdf) and [control trace figure](../report/figures/nsight-phases.pdf) are retained for reference. Their broader intervals and different configurations must not be treated as the detailed headline trace below.

## GPU comparison

The November 28 suites use 64 mixed-length requests and 5,571 generated tokens. Each table entry is a median of three fresh processes. The GH200 and laptop suites use the source revisions in their respective [Vista record](validation-results/vista-gh200-20261128/README.md) and [GTX 1650 Ti record](validation-results/msi-gtx1650ti-20261128b/README.md).

| Result | GH200 | GTX 1650 Ti |
| --- | ---: | ---: |
| Original engine, one active request, tokens/s | 188.6 | 50.2 |
| Optimized preset, tokens/s | 7,404.1 | 253.5 |
| Gain over original serial engine | 39.3× | 5.1× |
| Projection backend | cuBLASLt | custom GEMM |
| Continuous/fixed throughput | 1.80× | 1.13× |
| Continuous/fixed p95 latency | 0.56× | 0.90× |

Scheduling benefits depend on the cost of filling a decode step. The optimized GH200 step stays near 1.5 ms as more rows are active. On the GTX 1650 Ti, the custom GEMM's step grows from 13.7 ms with one request to 18.7 ms in fixed groups and 29.2 ms under continuous batching. Filling slots therefore saves less time on that GPU. The [GH200 ladder](../report/generated/ladder.tex) and [laptop ladder](../report/generated/msiladder.tex) preserve all configurations.

## Output history

The November 28 GH200 suite found two distinct outputs across three repeats in five of its 15 configurations. These were `+batched-prefill`, `+cuda-graphs`, `custom-gemm`, `custom-fused-output` and `serial-optimized`. The three headline preset runs matched then, but the later ten-run test also found variation in that preset.

One November 28 serial-optimized run differed on 17 of 64 requests and reached 759 rather than 718 tokens/s. All three runs made the same 64 one-request prefill calls. cuBLASLt selects an algorithm by timing candidates in each process, which is one possible explanation, but these runs did not record those choices. They predate cache fusion, so fusion is not necessary to trigger output variation. The raw runs are in the [job 1177672 archive](validation-results/vista-gh200-20261128/archive/), under `vista-1177672/bench/runs/`.

The later fusion experiment produced two different symptoms. With cuBLASLt and one slot, one of three fused runs differed on 15 of 64 requests. With cuBLAS and 16 slots, one of two fused runs differed on request 47 and made 49 prefill calls instead of 50. The latter case did not use cuBLASLt. The [failed comparisons](validation-results/vista-cache-model-20261130/README.md#what-remains-unexplained) motivated controls with a fixed projection backend and fusion disabled rather than establishing one cause for every difference.

The November 30 [repeatability report](validation-results/vista-evidence-20261130-172955-1183525/repeat/report.json) then ran four configurations ten times each with fusion off. Relative to each configuration's first run, outputs differed in 2/10 cuBLASLt one-slot runs, 2/10 cuBLASLt 16-slot runs, 0/10 cuBLAS one-slot runs and 5/10 cuBLAS 16-slot runs. The current correctness section reports these later results. Prompt grouping and cuBLASLt tuning each remain possible contributors, but neither explains every observed case.

## CPU measurements

The CPU results come from job 1183811 on Vista Grace node `c642-082`, using PyTorch 2.9.1 with NVPL BLAS. They are distinct from the older partial CPU run in job 1183525. The [environment record](validation-results/vista-evidence-20261130-190709-1183811/env-1183811.txt), [settings](validation-results/vista-evidence-20261130-190709-1183811/cpu/settings.json) and [summary](validation-results/vista-evidence-20261130-190709-1183811/cpu/summary.json) identify the setup and runs.

### Precision choice and bandwidth

The baseline uses greedy decoding with EOS ignored. A short comparison used a 64-token prompt and 32 generated tokens, with two fresh processes per precision and thread count in the same PyTorch build. FP32 took 8.90–9.04 s with one thread against 21.36–21.37 s for BF16. With 32 threads, the times were 0.858–0.869 s and 2.224–2.251 s. The [precision trial](validation-results/vista-evidence-20261130-190709-1183811/dtype.json) therefore supports using FP32 for the CPU baseline. The GPU engine uses BF16, so their time comparison includes differences in precision and implementation.

The separate bandwidth experiment reads a 1 GiB FP32 array with `torch.sum`. Each process takes the best of five trials, then the reported value is the median of three processes. It rises from 23.83 GB/s at one thread to 419.64 GB/s at 32 threads, then 430.39 and 424.14 GB/s at 64 and 72 threads. This array is larger than the caches, but the experiment does different work from inference. Its plateau supports a possible bandwidth limit rather than measuring inference DRAM traffic.

The [CPU scaling figure](../report/figures/cpu-scaling-report.pdf) uses the first eight mixed requests and 745 output tokens. Speedup reaches 11.64× at 72 threads, which gives an effective Amdahl serial fraction of 7.3%. That value also includes overhead and shared-resource limits. The [input-size figure](../report/figures/cpu-size-report.pdf) compares one-thread CPU, 32-thread CPU and single-request GPU execution with 32 output tokens fixed. Both figures use three-run medians and are derived from the [performance data](../report/generated/performance-evidence.json).

### Whole-process counters

Each `perf stat` setting ran once on Grace with a 64-token prompt and 32-token output. The counters include model loading, warm-up, inference and the separate read experiment. They cannot assign the inference scaling limit to one operation.

| Counter | One thread | 32 threads |
| --- | ---: | ---: |
| Process elapsed time, s | 15.89 | 5.63 |
| Instructions, billions | 88.93 | 307.49 |
| Cycles, billions | 44.34 | 103.47 |
| Instructions per cycle | 2.01 | 2.97 |
| Cache miss fraction | 8.10% | 3.69% |
| Backend stall fraction | 55.12% | 43.41% |
| Context switches | 6,809 | 49,763 |

More threads reduce process elapsed time while raising total instructions and context switches. Together with the read experiment, this suggests memory traffic and threading overhead limit further scaling. It does not isolate false sharing, NUMA effects or imbalance. The [one-thread counters](validation-results/vista-evidence-20261130-190709-1183811/perf-1.txt) and [32-thread counters](validation-results/vista-evidence-20261130-190709-1183811/perf-32.txt) retain the raw event counts and percentages.

## Phase accounting

The latest Nsight Systems run uses the optimized preset, continuous batching, 16 slots and CUDA graphs on the GH200. Its 64 requests generate 5,571 tokens. The capture uses `--cuda-graph-trace=node`, so graph replay appears as individual kernel and copy records. We exclude warm-up by selecting the final 50 prefill and 420 decode ranges, which match the run summary.

The window from the first measured prefill to the last decode is 839.8956 ms. It leaves 1.9418 ms of the reported 841.8374 ms outside that window. Intervals are merged before their durations are added, and kernels, copies and device clearing serialize on the recorded GPU stream.

| GPU activity in the window | Time, ms |
| --- | ---: |
| Kernels | 733.756 |
| Host-to-device copies | 0.817 |
| Device-to-host copies | 0.685 |
| Device clearing | 0.814 |
| No recorded GPU activity | 103.824 |

The GPU activity union is 736.072 ms. Of that, 695.693 ms overlaps a scheduler CUDA synchronization call and 40.378 ms overlaps the scheduler's remaining wall time. Thus 94.5% of recorded GPU activity occurs while the scheduler is inside a wait. This does not mean the GPU is stalled.

The scheduler itself spends 715.927 ms inside CUDA waits and 123.969 ms outside them. Those categories partition wall time rather than exclusive CPU execution. They include possible descheduling and do not isolate the input reader's work. The GPU and CPU rows in the [phase figure](../report/figures/headline-phases.pdf) overlap and must not be added together. Kernel activity occupies 87.4% of the window, which is different from achieving 87.4% of peak arithmetic throughput. We retain the unprofiled runs for headline throughput.

The [trace archive](validation-results/vista-evidence-20261130-190709-1183811/archive/) contains `evidence-20261130-190709-1183811/nsys-headline.sqlite` and its JSON run summary. [report_performance.py](../python/report_performance.py) verifies the archive checksum and writes the exact [phase totals](../report/generated/performance-evidence.json).

## GPU scaling and operation costs

The following measurements use the November 28 Vista GH200 suite from job 1177672. The [slot-scaling figure](../report/figures/batch-scaling.pdf) uses 64 mixed requests and 5,571 output tokens with one run per slot count. Continuous admission fills slots more effectively by replacing completed requests. Its ideal line describes slot scaling and is separate from CPU thread scaling.

The operation profile uses one 64-request run per configuration with continuous batching and CUDA graphs disabled. Times are rounded to 0.01 ms, so 0.00 does not mean no work. The [generated table](../report/generated/ops.tex) is regenerated from `vista-1177672/bench/summary.json` in the [suite archive](validation-results/vista-gh200-20261128/archive/).

| Decode operation | Original, ms/step | Optimized, ms/step |
| --- | ---: | ---: |
| Attention | 7.20 | 0.32 |
| Projection | 1.45 | 1.09 |
| Norm | 0.27 | 0.00 |
| Output | 0.16 | 0.21 |
| Residual | 0.13 | 0.14 |
| RoPE | 0.12 | 0.08 |
| KV store | 0.08 | 0.06 |
| Activation | 0.07 | 0.07 |
| Embedding | 0.01 | 0.01 |
| Upload | 0.01 | 0.00 |

Attention is the original bottleneck, while projections become the largest operation after optimization. Separate BF16 projection microbenchmarks reach an effective weight-byte rate of 1.9–2.1 TB/s with cuBLASLt for 1–16 rows on the GH200. This is a byte-count/time estimate rather than measured DRAM bandwidth. The small change in latency across row counts helps explain why filling slots improves throughput. The custom GEMM grows in cost with row count, so the laptop does not show the same scheduling gain.

The newer [Nsight Compute record](validation-results/vista-evidence-20261130-172955-1183525/ncu-details.txt) gives achieved throughput and occupancy for the attention kernels. The main report keeps those results separate from the event-timed operation profile and the graphed headline run.

## Load and context length

The load sweep runs one Vista GH200 process per policy and offered load with the optimized engine. Both policies receive the same 64 requests and Poisson arrivals generated with seed 38. Load 1.0 is based on the optimized continuous engine's capacity when all requests arrive together. The [sweep code](../python/bench_suite.py) and [fixed](../report/generated/load-fixed.csv) and [continuous](../report/generated/load-continuous.csv) data preserve this normalization.

Continuous batching admits a queued request at a step boundary when a slot is available. It cannot guarantee admission within one step when every slot remains occupied. In the measured sweep, p95 time to first token stays near 11 ms or less through load 1.0, compared with 0.27–0.70 s for fixed groups. Fixed throughput levels off near 3,360 tokens/s while continuous batching reaches 5,198 tokens/s at load 1.0 and 6,213 at load 1.5. These are one-run observations rather than confidence intervals across allocations.

The context sweep uses 16 requests with 512 output tokens each. Each point is one GH200 run, and only the attention kernel changes. Increasing prompt length from 64 to 512 raises original-engine time from 3.62 to 9.04 s, while the fast-attention version rises from 0.77 to 0.95 s. The [runtime data](../report/generated/context-runtime.csv) retain all three points. The separate [context figure](../report/figures/context-scaling.pdf) shows GPU decode time per step for this sweep rather than total run time.

Longer contexts still cost more, but parallel traversal limits the increase across the tested sizes. Prefill and decode remain serialized, so admitting a prompt pauses active requests. Mixed prefill/decode work is a possible extension. Fixed cache reservations and the attention kernel's lack of a split across blocks also leave memory capacity and small-batch parallelism unused.

## Regeneration

The [reproduction guide](report-reproduction.md#archived-figures-and-tables) gives the archive preparation and complete commands. `python/report_cache_results.py` reads the older archives and cache records. `python/report_performance.py` reads the latest CPU summary and trace archive. Both regenerate plots from saved measurements without running inference. `python/report_tables.py` needs the extracted suite directory for its tables and CSV files.
