# GPU optimizations

The engine keeps the original kernels beside their optimized versions. Run-time switches let the same executable compare them with the same model and input. Defaults select the original engine.

```sh
./build/inference --model DIR --input requests.json --output naive.jsonl --policy continuous
./build/inference --model DIR --input requests.json --output optimized.jsonl --policy continuous \
  --preset optimized
```

The optimized preset uses fast attention, fused norms, GPU argmax, batched prefill, and CUDA graphs. It selects cuBLASLt projections on compute capability 8.0 and above, or custom decode GEMM on older GPUs. Explicit flags override the preset.

| Switch | Choices |
| --- | --- |
| `--attention` | `naive` or `fast` |
| `--fused-norm` | Fuse residual addition into RMSNorm and use vectorized elementwise kernels |
| `--gemm` | `separate`, `fused`, `lt`, or `custom` |
| `--output-mode` | `cpu`, `gpu`, or `fused` token selection |
| `--prefill` | `serial` or `batched` |
| `--cuda-graphs` | Capture and replay decode launches |
| `--op-timing` | Measure operation classes with CUDA events; disables graph replay |

The results below come from the [GH200 suite](validation-results/vista-gh200-20261128/README.md) and [GTX 1650 Ti suite](validation-results/msi-gtx1650ti-20261128b/README.md). Changes in total throughput refer to their measured ladder configurations, not independent gains that can be added together.

## Attention and elementwise kernels

The original attention kernel uses one block per query head and walks the context serially. Fast attention uses one block per KV head, shares K/V across four query heads, parallelizes scores over the context, and reduces the softmax within the block. KV stores use 16-byte accesses.

Fast attention was 15–42x faster during GH200 decode and 7–11x during prefill. The whole-engine ladder gained about 3.7x at that step. On the GTX 1650 Ti, decode attention improved 10–54x and prefill 6–9x.

`--fused-norm` folds residual addition into the following RMSNorm, combines Q/K RoPE into one launch, and vectorizes norm and SiLU accesses. Norm kernels improved 1.9–3.2x on GH200 and 1.8–2.5x on the laptop. The GH200 ladder gained 12%. Together with fused projections, these changes reduce launches from 16 to 10 per layer.

## Projections and token selection

`--gemm fused` concatenates Q/K/V and gate/up weights, reducing seven projection calls per layer to four. It gave 15% more GH200 throughput and 2–7% on the laptop. `--gemm lt` selects the fastest of up to eight cuBLASLt heuristic candidates for each decode shape and added another 4% on GH200.

The custom decode GEMM streams a weight row once for several requests. It was 5.6x faster than cuBLAS on the GTX 1650 Ti at 2–8 rows and 2.7x at 16 rows. On GH200 it was 4x slower than cuBLASLt at 16 rows and roughly halved whole-engine throughput. The preset therefore chooses by GPU capability.

CPU token selection copies 128,256 logits per request to the host. GPU argmax reduces this to one token per request. Measured host overhead fell from 0.75 s to 6 ms on GH200 and from 2.2 s to 5 ms on the laptop.

The fused logits/argmax kernel avoids writing logits, but its final reduction is a bottleneck. It was 2.5–4.4x slower than GEMM plus argmax on GH200. On the laptop it beat cuBLAS GEMM plus argmax by 5x at four rows, yet was 1.8% slower end to end once custom GEMM was enabled. Both presets use GPU argmax.

## Prefill and graph replay

Batched prefill packs newly admitted prompts into passes of at most 512 tokens. It added 3% throughput on the main GH200 workload. On the laptop it gave 16% on a short-output workload and under 2% on the main workload.

CUDA graphs capture decode launches for each batch size and replay them on later steps. They added 12% on GH200, where launch overhead matters relative to a roughly 1.5 ms step. They had no measurable effect on the laptop's roughly 30 ms step.

## Numerical checks

The kernels preserve BF16 rounding at attention scores, probabilities, residual sums, and the SiLU output. Different summation orders can still change logits and greedy choices. Recorded kernel comparisons found the norm, RoPE, activation, and attention cases through 300 tokens bit-identical to PyTorch; 2,048-token attention differed by at most 2.4e-4.

Whole-model BF16 tolerance fails on some steps. The separate FP32 study and near-tie handling are described in [testing](validation.md). `engine_contract --modes` exercises all 16 attention/norm/projection combinations. `kernel_bench` provides component timing, and `--profile-once` runs one launch per variant for sanitizers or Nsight Compute.

The loader reads `rope_scaling.factor` from the checkpoint's `config.json`. Builds for older CUDA GPUs use the matching CMake architecture, such as `75` for the GTX 1650 Ti. Its tensor cores do not support BF16, which helps explain the different projection results.

## Optional cache fusion

The `--fused-rope-cache` implementation is on `feature/tu-cache-followup`, with review tag `final-review-20261130`. It is separate from the main engine and remains off in that branch's optimized preset. The [runbook](vista-runbook.md#cache-fusion-experiment) gives its pinned checkout and commands.

One launch applies Q/K RoPE and appends K/V while retaining in-place Q/K and BF16 rounding. The engine discards captured graphs when the option changes. Operation timing reports the combined work under `rope`, with no separate `kv_store` launch.

The [component record](validation-results/vista-cache-fusion-20261130/README.md) reports 1.14–1.38x speedups across tested shapes and runs. The [model-backed record](validation-results/vista-cache-model-20261130/README.md) contains passing reuse/graph checks and sanitizers with logged near ties. The fixed 16-slot control gained only 0.54% throughput. Continuous comparisons showed no consistent benefit and retained token differences with different prefill groups.
