# GH200 runs on TACC Vista (November 28, 2026)

Three unattended `scripts/vista_job.sbatch` jobs on one `gh-dev` node
(NVIDIA GH200 120GB, compute capability 9.0, CUDA 12.5, GCC 13.2). The run
directories are in `archive/` as 45 MB parts; `SHA256SUMS` lists each part's
hash and, for the first archive, the hash of the joined stream.

```sh
cd docs/validation-results/vista-gh200-20261128/archive
sha256sum -c --ignore-missing SHA256SUMS
cat vista-runs.tar.gz.part-* | tar xzf - -C ../../../../results        # 1176854 and 1176902
cat vista-1177672.tar.gz.part-* | tar xzf - -C ../../../../results     # 1177672
```

Commit IDs are the ones in the `final-report` history. The job logs record earlier IDs for the same code (`814ba41`, `8e68efc`, `a86e411`, `dea3e73`).

| Job | Commit | Stages | Result |
| --- | --- | --- | --- |
| 1176854 | 291c8cf | all 14 | Suite, kernel references, model references, precision, kernel benchmarks, Nsight Systems and Compute PASS. contracts, modes, and sanitizers FAIL: two variants chose different tokens where the BF16 logits tied, and memcheck inherited the contracts' exit code (all sanitizers reported 0 errors) |
| 1176902 | a9a1eae | env, build, contracts, modes, sanitizers | All PASS after the contracts accepted near ties under teacher forcing: 1 near tie in the contracts, 8 in the modes; memcheck, racecheck, synccheck 0 errors |
| 1177672 | a996d04 | env, build, contracts, modes, model-ref, precision, suite, nsys | All PASS, with the per-GPU preset and cuBLASLt tuning limited to decode shapes |
| 1177696 | 18ca81c | env, build, contracts | All PASS, including Tu's attention fixture for both kernels: 6/6 cases, 0 cache mismatches; fast kernel 40.5 us against 1,679 us at 2,047 tokens. Files in `attention-fixture-1177696/` |

The report's end-to-end numbers come from 1177672; its kernel
microbenchmarks and Nsight Compute data from 1176854, whose kernels are the
same.

## Headline numbers (1177672, `bench/report.md`)

64 requests submitted at once, 16 slots, 5,571 output tokens, median of 3 runs.

| Configuration | Tokens/s | vs serial-naive | p95 latency (s) |
| --- | ---: | ---: | ---: |
| serial-naive | 188.6 | 1.00 | 27.63 |
| fixed-naive | 639.4 | 3.39 | 8.37 |
| continuous-naive | 1,123.7 | 5.96 | 4.80 |
| fixed-optimized | 4,103.2 | 21.76 | 1.27 |
| preset-optimized (continuous) | 7,404.1 | 39.26 | 0.72 |

Continuous over fixed batching: 1.76x throughput at 0.57x p95 latency with
the original kernels, 1.80x at 0.56x with every optimization. Proposal
targets: at least 1.25x and at most 1.25x.

Against FP32 Hugging Face on 72 teacher-forced steps, mean absolute logit
error was 0.0415 for Hugging Face BF16, 0.0394 for the original engine, and
0.0370 for the optimized engine; all 72 greedy tokens matched FP32 for all
three.
