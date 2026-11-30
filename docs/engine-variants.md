# Engine variants

Every GPU optimization is a run-time switch on `inference` (and on
`EngineOptions` in code). The defaults reproduce the original engine, so the
same binary measures the naive baseline, each change on its own, and the
fastest combination, with the same weights and inputs. The original kernels
stay in `engine/kernels.cu` beside their replacements.

```sh
# Original engine (the defaults)
./build/inference --model DIR --input requests.json --output naive.jsonl --policy continuous
# Every optimization
./build/inference --model DIR --input requests.json --output fast.jsonl --policy continuous \
  --preset optimized
# The same, spelled out
  --attention fast --fused-norm --gemm lt --output-mode gpu --prefill batched --cuda-graphs   # compute capability 8.0+
  --attention fast --fused-norm --gemm custom --output-mode gpu --prefill batched --cuda-graphs  # below 8.0
```

`--preset optimized` picks the projection kernel by compute capability:
cuBLASLt (`--gemm lt`) from 8.0 on, where BF16 tensor cores exist, and the
custom decode GEMM below it. Both use GPU argmax (`--output-mode gpu`), which
beat the fused logits/argmax kernel on both GPUs measured. Explicit flags
override the preset. The table gives the GH200 measurements from
[the GH200 record](validation-results/vista-gh200-20261128/README.md) and the
GTX 1650 Ti (Turing, no BF16 tensor cores) ones from
[the MSI record](validation-results/msi-gtx1650ti-20261128b/README.md).

| Switch | Owner (proposal) | Original | Optimized | Measured on the GH200 | Measured on the GTX 1650 Ti |
| --- | --- | --- | --- | --- | --- |
| `--attention naive\|fast` | Tu | One block per (row, query head); serial walk over the context with two block barriers per token; scores computed twice | One block per (row, key/value head) serving its 4 query heads; one token per thread for scores; block reductions for the softmax; coalesced probability-times-value pass; 16-byte KV stores | Decode 15-42x faster, prefill 7-11x; end to end 3.7x | Decode 10-54x faster, prefill 6-9x |
| `--fused-norm` | Aaron | Separate residual add and RMSNorm; two RoPE launches; scalar norm and SiLU kernels | Residual add fused into the next RMSNorm (the last one applies the final norm); one RoPE launch for queries and keys; 16-byte (norm) and 4-byte (SiLU) access | Norm kernels 1.9-3.2x; end to end +12% | Norm kernels 1.8-2.5x; 16 launches per layer become 10 with fused projections |
| `--gemm separate\|fused\|lt\|custom` | Rayaan | Seven `cublasGemmEx` calls per layer | `fused`: four calls on concatenated `[q\|k\|v]` and `[gate\|up]` weights. `lt`: cuBLASLt, fastest of up to 8 heuristic candidates per shape. `custom`: one warp per output column streams that weight row once for up to 16 rows, cuBLASLt above | `fused` +15%, `lt` +4% end to end; `custom` 4x slower than cuBLASLt at 16 rows and halves throughput. cuBLASLt times candidates only for decode shapes (at most 16 rows) | `custom` 5.6x faster than cuBLAS at 2-8 rows, 2.7x at 16; `fused` 2-7% faster; `lt` no gain |
| `--output-mode cpu\|gpu\|fused` | Rayaan | Copy 128,256 logits per row to the CPU and scan them | `gpu`: argmax kernel, one token copied per row. `fused`: logits and argmax in one kernel; logits never written | Host overhead per run from 0.75 s to 6 ms; `fused` 2.5-4.4x slower than GEMM + argmax (its final reduction runs in one block) | Host overhead per run from 2.2 s to 5 ms; `fused` 5x faster than cuBLAS GEMM + argmax at 4 rows, but 1.8% slower end to end once `custom` already streams the logits weights |
| `--prefill serial\|batched` | Andrew | One prefill pass per admitted request | Packs admitted prompts into one pass of up to 512 tokens; a gather kernel packs each prompt's last row for the output | +3% on the main workload | 16% higher throughput on a short-output workload; under 2% on the main workload |
| `--cuda-graphs` | Andrew | Each decode step launches about 165-260 kernels | First step at each batch size runs directly and is then captured; later steps replay the graph | +12%: 1.40 us per launch against a 1.5 ms step | No measurable change: 1.3 us per launch against a 30 ms step |
| `--op-timing` | Andrew | | CUDA events around every operation class; per-operation GPU time in the summary. Disables graph replay | | |

## Numerical behavior

Each optimized kernel keeps the original's BF16 rounding points, which follow
Hugging Face's eager Llama implementation: attention scores and probabilities
are rounded to BF16, the residual sum is rounded before the norm reads it, and
the SiLU output is rounded before the multiply. Results differ only through
floating-point summation order. `python/kernel_reference.py` found every
norm, RoPE, activation, and attention case up to 300 tokens bit-identical to
PyTorch, and 2,048-token attention within 2.4e-4.

## Checks

- `engine_contract --modes`: all 16 attention/norm/projection combinations
  against the original engine under teacher forcing (logits within `rtol=0.02,
  atol=0.25`; near-tie token differences explicitly logged), each with batched prefill, GPU and fused selection, and graph
  capture and replay.
- `kernel_bench --output FILE`: times each original kernel against its
  replacement over decode and prefill shapes and checks that they agree.
- `kernel_bench --profile-once`: one launch of every variant, for
  compute-sanitizer and Nsight Compute.
- `python/bench_suite.py`: the end-to-end ladder and sweeps; see the
  [Vista runbook](vista-runbook.md).

## Optional November 30 cache fusion

Implementation: `feature/tu-cache-followup`, candidate tag `final-review-20261130`.
The report and evidence are published on `main`; the experimental engine changes
remain on that feature branch for separate integration review.

`--fused-rope-cache` combines Q/K RoPE and cache append in one launch, retaining
in-place Q/K and the same BF16 rounding. It is independent of `--fused-norm`
and remains **off in the optimized preset**. The engine invalidates cached
graphs when the flag changes. With operation timing, combined work appears
under `rope`, with no separate `kv_store` launch.

Reviewed GH200 evidence shows 1.14–1.38x component speedup across the tested
shapes/runs, passing model-backed reuse/graph checks with logged near ties,
and clean sanitizers. A five-pair fixed 16-slot control with cuBLAS fused
projections gives only 0.54% higher throughput; continuous comparisons show
no consistent benefit and retain unresolved token differences with differing
prefill groups. These are separate experiments from the original ladder.
See the [model-backed record](validation-results/vista-cache-model-20261130/README.md)
and [component record](validation-results/vista-cache-fusion-20261130/README.md).
