# MSI GTX 1650 Ti: every engine variant, validated, benchmarked, profiled

November 28, 2026. `scripts/run_suite.sh` on the team's MSI laptop (GeForce
GTX 1650 Ti, compute capability 7.5, 4 GB, CUDA 13.2), with the public
checkpoint copy whose weights match the Vista SHA-256 (see
[the November 27 record](../msi-gtx1650ti-20261127/README.md)). The source is
`feature/continuous-batching` at the commits that added these results.

This GPU checks correctness and the measurement path before Vista. Turing has
no BF16 tensor cores, so projections are far slower relative to everything
else than on a GH200; the ranking of optimizations will differ there.

## Runs

| Folder | Command | What it covers |
| --- | --- | --- |
| [validation-run](validation-run/) | all stages, `--profile quick` | Build, CPU and ThreadSanitizer tests, contracts, 16-mode matrix, kernels vs PyTorch, sanitizers, quick benchmarks, Nsight Systems, Nsight Compute |
| [reference-run](reference-run/) | `--stages model-ref,precision` | Whole model vs Hugging Face BF16, original and optimized kernels (rerun after fixing a file-pattern bug in the first run's check) |
| [full-run](full-run/) | `--stages kernel-bench,suite` (full profile) | The benchmark numbers in the report: 64 requests, 3 repeats |
| [precision-study.json](precision-study.json) | `python/precision_study.py` on Andrew's laptop CPU | Engine and Hugging Face BF16 against FP32 |

Each run folder holds `stages.tsv` and one log per stage. Raw engine logit
files, Hugging Face logit dumps, and per-request benchmark results were left
on the MSI because of their size (about 700 MB).

## Stage results

| Stage | Status | Notes |
| --- | --- | --- |
| build, cpu, tsan | PASS | ThreadSanitizer clean in 5 runs |
| contracts | PASS | Original and optimized kernels |
| modes | PASS | All 16 attention/norm/projection combinations, 116 s |
| kernel-ref | PASS | Every kernel bit-identical to PyTorch up to 300-token attention; 2,048-token attention within 2.4e-4 |
| model-ref | PASS | All 72 greedy tokens match Hugging Face for both engines; 63/72 (original) and 66/72 (optimized) steps within the fixed tolerance |
| precision | SKIP on the MSI (5.6 GB free); run on the laptop | Both engines at least as close to FP32 as Hugging Face BF16 |
| sanitizers | PASS | memcheck over the contracts; memcheck, racecheck, synccheck over every kernel; 0 errors; 2,028 s |
| kernel-bench, suite | PASS | Full run: 9 s and 3,771 s |
| nsys | PASS | `validation-run/nsys-*.nsys-rep` and CSV summaries |
| ncu | SKIP | The driver restricts GPU counters to administrators (`RmProfilingAdminOnly=1`) |

## Main results (full run)

| | Tokens/s | p95 latency (s) |
| --- | ---: | ---: |
| One request at a time, original engine | 50.2 | 103.7 |
| Fixed batching, original engine | 62.7 | 85.0 |
| Continuous batching, original engine | 102.7 | 52.0 |
| Continuous batching, every optimization | 249.2 | 22.0 |
| Fixed batching, every optimization | 222.2 | 24.2 |

- With the original engine, continuous batching meets both proposal targets:
  1.64x throughput and 0.61x p95 latency against fixed batching.
- With every optimization the gain is 1.12x (p95 0.91x). Continuous batching
  still halves the decode steps (872 to 420), but the custom decode GEMM's step
  cost grows with rows: 13.7 ms at 1 row, 19.0 ms in fixed batching's steps,
  30.3 ms in continuous batching's fuller ones.
- The custom decode GEMM doubled throughput; GPU token selection cut host
  overhead from 2.2 s to 5 ms per run; fast attention added 14%. cuBLASLt,
  batched prefill, the fused output kernel, and CUDA graphs each changed this
  workload by 2% or less.

`full-run/bench/report.md` has every table, including per-operation GPU time
and the slot-count, context-length, and offered-load sweeps.
