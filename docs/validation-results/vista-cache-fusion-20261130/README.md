# Tu's GH200 RoPE/KV-store fusion check — November 30, 2026

Tu supplied terminal output from `c642-001` (NVIDIA GH200 120GB), with results under `/work/11856/tud/379k-transformers/results/tud/cache-fusion-20261130-135907`. The instructions used `feature/tu-cache-followup` at `3e9f7cd`; the run's actual `git-head.txt`, source/binary hashes and full files still need to be copied into this record. The table below is transcribed from supplied terminal output, not independently downloaded raw evidence. Do not treat the later stale-tail extension as tested by this run.

| Phase | Rows | RoPE factor | Separate median us | Fused median us | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| decode | 1 | 8 | 5.344 | 3.936 | 1.358x |
| decode | 4 | 8 | 5.696 | 4.416 | 1.290x |
| decode | 16 | 8 | 6.016 | 4.544 | 1.324x |
| decode | 16 | 32 | 6.016 | 4.544 | 1.324x |
| packed prefill | 128 | 8 | 9.024 | 6.976 | 1.294x |
| packed prefill | 512 | 8 | 18.528 | 16.288 | 1.138x |

The supplied report states overall `passed`, 31 samples per variant, alternating AB/BA order, three warmups, and input D2D reset outside event intervals. The program requires byte-identical QKV (including row padding), full-cache and resulting-attention comparisons before producing a passing report.

Tu also supplied sanitizer exit codes and summaries: memcheck exit 0 / 0 errors; racecheck exit 0 / 0 errors and 0 warnings; synccheck exit 0 / 0 errors. These apply to the model-free six-case experiment. They do not establish whole-model correctness, Engine release/reuse, graph switching or an end-to-end speedup. The optimized preset remains unchanged. Model access is pending; [follow-up instructions](../../tu-cache-followup.md) describe remaining checks.
