# Tu's GH200 RoPE/KV-store fusion checks — November 30, 2026

Tu ran these checks on `c642-001` (NVIDIA GH200 120GB), retaining results under `/work/11856/tud/379k-transformers/results/tud/cache-fusion-20261130-135907`. Raw reports and logs were committed in `99b3411` and reviewed locally. The original fusion run records revision `3e9f7cd`; stale-tail checks record `24cc585`. Every recorded source hash matches its recorded revision. The production kernel/header hashes are identical across those versions; the later test source adds the stale-tail mode. Binary hashes are recorded, but binaries were not copied for independent hash verification.

## Repeated component timing

Each process uses 31 paired CUDA-event samples per variant/case, alternating AB/BA order after three warmups, with input D2D reset outside event intervals. All four unsanitized runs pass. The 24 saved timing cases' sample counts, medians and reported speedups were recomputed and verified. The following median is the median of the four per-run speedup ratios, not a pooled-sample estimate.

| Phase | Rows | RoPE factor | Median speedup across runs | Range |
| --- | ---: | ---: | ---: | ---: |
| decode | 1 | 8 | 1.317x | 1.283–1.358x |
| decode | 4 | 8 | 1.289x | 1.285–1.317x |
| decode | 16 | 8 | 1.358x | 1.324–1.371x |
| decode | 16 | 32 | 1.337x | 1.324–1.378x |
| packed prefill | 128 | 8 | 1.304x | 1.289–1.315x |
| packed prefill | 512 | 8 | 1.137x | 1.136–1.148x |

These are measurements of combined RoPE/cache operations, not whole-model throughput. Each fusion correctness run checks byte-identical QKV including row padding, every cache element including untouched regions, and resulting attention. Memcheck, racecheck and synccheck reports each pass all six cases; their logs report zero errors, with zero race warnings.

## Stale-tail isolation

`stale-tail.json` and the three `stale-tail-<tool>.json` reports each pass all four attention/fusion combinations. They compare clean versus finite stale cache contents, initialize prefixes of lengths 4/17/33 in slots 8/3/13, check append addresses independently on the host, and compare packed causal attention and three reordered decode appends. Every case checks 64,512 appended values and 129,024 attention values, with zero attention mismatches. A negative control confirms the stale tail remains distinct. All three sanitizer logs report zero errors; racecheck also reports zero warnings.

This simulates kernel-level reuse. It does not call `Engine::release`, validate request-to-slot assignment, compare model logits, or exercise engine graph capture/replay.

## Full build and independent reference checks

Tu subsequently supplied terminal output showing a successful full Release CUDA build, including `inference`, `engine_contract`, `kernel_bench` and `attention_demo`; all three CTest suites passed; and both naive/fast `attention_demo` runs passed against the independent scalar CPU reference. These newer build/test reports have not yet been copied into this evidence directory. They are terminal-reported results, separate from the raw-artifact checks above.

## Remaining acceptance checks

Model-backed release/reuse, CUDA graph switching and paired end-to-end measurements await authorized checkpoint access. The optimized preset remains unchanged. See [follow-up instructions](../../vista-runbook.md#cache-fusion-experiment). Do not describe the component speedup as a whole-engine speedup.
