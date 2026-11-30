# Tu's model-backed cache follow-up — November 30, 2026

Raw artifacts were committed by Tu in `98e8a2e` and reviewed locally. The GPU was NVIDIA GH200 120GB on `c642-001`, job 1182854. The source record is `fe7f4dd`, with an empty recorded diff. Later changes to the experiment runner add diagnostic controls; the C++/CUDA executable is unchanged. All 45 recorded inference runs identify the same engine SHA-256, `b53b40484792279bd34198d7423ecbc8b1e6339e9c0ed64016329a84ece21b86`. Binaries and model weights were not copied for independent hash verification.

The pinned Llama 3.2 1B Instruct download is revision `898999bd25b40516fce5a5b8f0948f4c81c650bc`; `model.sha256` records weight SHA-256 `1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f`. All four experiments use the same verified workload-file hash (`171437f2728889d99312a7d9ea1f41ca80d42605cf5ae785b1c95aa00854a031`), 64 synthetic requests and 5,571 output tokens per run. EOS is ignored; graph replay and batched prefill are enabled; loading and warmup are outside request elapsed time. Each run is a fresh engine process. The variant names `separate` and `fused` denote RoPE/cache operations, not the projection backend.

## Correctness and memory safety

- `contracts.log` passes all eight long-to-short cache-reuse combinations: original/fast attention, separate/fused cache update, serial/batched prefill. It also passes existing baseline/optimized contracts and graph capture/replay with fusion option switching.
- `contracts-memcheck.log` repeats the cache contracts and graph checks under Compute Sanitizer memcheck, passing with zero memory errors.
- Both logs explicitly accept eight near-tie token differences during batched comparisons under teacher forcing and the existing logit tolerance (`rtol=0.02, atol=0.25`). These are qualified numerical passes, not universally byte-identical whole-model outputs. The same near ties appear with fusion disabled and enabled.
- Separate [model-free evidence](../vista-cache-fusion-20261130/README.md) establishes byte-identical component outputs, stale-tail isolation, and clean memory/race/synchronization checks in the exercised cases.

## End-to-end experiments

Each timing entry below is a median over the completed paired runs. The five-repeat measurements were independently recomputed from raw per-run summaries. Every one of the 45 raw outputs has 64 unique expected IDs, correct output lengths and 5,571 output tokens; recorded flags agree with the selected policy/backend and fusion toggle.

| Directory / configuration | Slots | Completed pairs | Separate tokens/s | Fused tokens/s | Throughput ratio | p95 ratio | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `end-to-end`: continuous, preset cuBLASLt | 1 | sweep aborted | — | — | — | — | third fused run differs on 15 requests; retain as failed experiment |
| `end-to-end-gemm-control`: continuous, cuBLAS fused projections | 1 | 3 | 744.48 | 749.16 | 1.0063x | 0.9939x | exact tokens in all six runs |
| `end-to-end-gemm-fused-full`: continuous, cuBLAS fused projections | 1 | 5 | 745.31 | 748.87 | 1.0048x | 0.9953x | exact tokens in all ten runs; partial sweep result |
| same | 4 | 5 | 2360.64 | 2333.24 | 0.9884x | 1.0129x | exact tokens in all ten runs; partial sweep result |
| same | 16 | sweep aborted | — | — | — | — | request 47 differs at token index 4 in fused repeat 1 |
| `end-to-end-fixed-control`: fixed, cuBLAS fused projections | 16 | 5 | 3897.59 | 3918.50 | 1.0054x | 0.9947x | exact tokens in all ten runs |

The 1/4-slot numbers in the failed full sweep are labeled partial results rather than treating that entire report as passing. Comparisons use ratios of configuration medians, not the median of per-pair ratios.

### Fixed 16-slot control ranges

| Metric | Separate: median [min, max] | Fused: median [min, max] |
| --- | ---: | ---: |
| Output tokens/s | 3897.59 [3896.85, 3900.56] | 3918.50 [3915.98, 3920.21] |
| p95 latency (ms) | 1342.34 [1341.24, 1342.64] | 1335.18 [1334.45, 1335.94] |
| Elapsed time (ms) | 1429.34 [1428.26, 1429.62] | 1421.72 [1421.10, 1422.63] |

The ranges do not overlap in these five repeats, supporting a small measured improvement in this allocation/configuration. This does not establish statistical significance across allocations, a large whole-engine speedup, or a continuous-batching gain. At four continuous slots the throughput ranges overlap (separate 2338.81–2367.33; fused 2281.00–2376.17) and the fused median is lower. There is no consistent end-to-end improvement across the tested continuous configurations.

## What remains unexplained

The 16-slot continuous failed comparison has different prefill groups: 50 calls in the reference versus 49 in the divergent run. Request 47 prefills with request 46 in the reference but alone in the divergent run. Group signatures already differ at the third prefill call. All ten fixed-control runs have identical grouping signatures and tokens.

This establishes differing batch shapes as a confound. It does not prove they caused the numerical difference, nor rule out other causes. Explicit cuBLASLt autotuning cannot be the sole explanation because a mismatch also occurred with the cuBLAS fused-projection backend. Keep strict token equality and retain the failed outputs. Deterministic admission plus teacher-forced logits at the divergence would be useful future diagnostics; neither has been implemented as part of this evidence.

## Scope decision

The bounded cache optimization is implemented, understood through focused checks, and measured. The clear performance result is the repeated component speedup. The fixed-batch whole-engine benefit is about 0.54%; continuous inference shows no consistent benefit and includes unresolved repeatability failures. Keep `--fused-rope-cache` optional and leave the optimized preset unchanged. No additional GPU run is required to document this honest outcome. A claim of broad continuous-batching end-to-end equivalence or benefit would require more work.
