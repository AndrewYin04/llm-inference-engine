# KV-cache layout and capacity

The engine reserves **1 GiB** for the KV cache. Each of its 16 request slots has 64 MiB for up to 2,048 tokens. Continuous batching reuses a slot after its request finishes.

## Layout and lifetime

The BF16 cache has shape `[16 slots, 16 layers, 2 K/V regions, 2048 positions, 512 values]`. Each cached token occupies 32 KiB across the model: K and V × 8 KV heads × 64 dimensions × 2 bytes × 16 layers. Four query heads share each KV head.

For a decode batch of size B, Q and the attention output have shape `[B, 32, 64]`. New K and V each have shape `[B, 8, 64]`. Rows follow the selected request IDs, which can be in a different order from their cache slots. Kernel strides use elements, not bytes.

```text
kv_elements = 2048 * 512
base = (slot * 16 + layer) * 2 * kv_elements
K address = cache + base + position * 512 + column
V address = K address + kv_elements
```

Prefill reserves a free slot and caches the prompt. Each decode step consumes the previous output token, appends its K/V, and attends to positions 0 through the current position. The new token returned by that step is cached when the next step consumes it.

Release synchronizes the stream and resets the slot's ownership and length. It leaves the old bytes in place. Reuse is safe only if the new prompt overwrites its prefix and attention stays within the new request's length. The [attention and cache tests](validation.md#attention-and-cache-tests) check those boundaries.

## Useful history versus reserved space

`python/cache_budget.py` computes how much of the reservation contains useful history. It needs no CUDA or model weights. These are byte counts from fixture lengths, not measured GPU traffic or average benchmark utilization.

```sh
python3 python/cache_budget.py \
  --fixture docs/validation-results/vista-gh200-20261128/attention-fixture-1177696/attention-fixture-fast.json
python3 python/cache_budget.py --lengths 1 17 129 2047 --page-tokens 16
```

The [recorded JSON](validation-results/vista-gh200-20261128/attention-fixture-1177696/cache-budget.json) includes the input hash, assumptions, and byte counts. Each length includes the token just appended.

| Fixture | Useful history (MiB) | Fraction of 1 GiB | Hypothetical 16-token pages (MiB) |
| --- | ---: | ---: | ---: |
| single-16 | 0.50 | 0.049% | 0.50 |
| single-128 | 4.00 | 0.391% | 4.00 |
| single-512 | 16.00 | 1.563% | 16.00 |
| single-2047 | 63.97 | 6.247% | 64.00 |
| ragged-4 | 68.56 | 6.696% | 70.00 |
| ragged-16 | 110.47 | 10.788% | 113.00 |

All slots are active in `ragged-16`, but much of each slot is reserved for future tokens. A 16-token page scheme would assign 113 MiB to these prefixes, including 2.53 MiB of unused page tails. That estimate excludes page tables and allocator metadata. A preallocated 1 GiB page pool would still reserve 1 GiB; it would make more of that space reusable across requests.

Paging is future work. It would need new attention addressing and allocation rules, and the separate 16-request limit would still apply. We have not measured a memory or speed improvement from paging.

## Cache experiments

Fast attention reduces repeated work across grouped query heads. Its results are in the [GH200 record](validation-results/vista-gh200-20261128/README.md). Useful KV bytes divided by kernel time is an effective workload rate; profiler counters are needed to measure DRAM traffic.

The separate November 30 experiment fused RoPE and cache writes. It passed reuse and graph-switching checks and improved component time by 1.14–1.38x across the tested shapes and runs. The fixed-batch whole-engine gain was only 0.54%. Continuous comparisons showed no consistent gain and retained unexplained token differences with different prefill groups. The [model-backed record](validation-results/vista-cache-model-20261130/README.md) contains the results. This optional implementation is on `feature/tu-cache-followup`; the [runbook](vista-runbook.md#cache-fusion-experiment) identifies the pinned revision and commands.
