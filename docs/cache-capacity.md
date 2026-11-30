# KV-cache capacity: useful history versus reserved storage

The current engine allocates 1 GiB for KV storage regardless of active request count or context length. Each of its 16 slots reserves 64 MiB. One cached token occupies 32 KiB across the 16 layers: K and V × 8 KV heads × 64 dimensions × 2 BF16 bytes × 16 layers. Grouped-query attention shares these eight KV heads across 32 query heads; counting 32 independent KV heads would overstate storage by 4x.

`python/cache_budget.py` calculates useful-prefix capacity from context lengths without CUDA or weights. This is logical storage accounting, not a measurement of device traffic, allocator usage, or speed. It separates unused space in active slots from inactive slots.

## Reproduce the committed analysis

From the repository root:

```sh
python3 python/cache_budget.py \
  --fixture docs/validation-results/vista-gh200-20261128/attention-fixture-1177696/attention-fixture-fast.json
python3 python/cache_budget.py --lengths 1 17 129 2047 --page-tokens 16
python3 -m unittest discover -s tests -p test_python.py
```

The [generated JSON](validation-results/vista-gh200-20261128/attention-fixture-1177696/cache-budget.json) records the fixture SHA-256, assumptions, and exact byte counts. These are snapshots of synthetic correctness-fixture contexts, not time-averaged memory utilization of the 64-request benchmark. Fixture context length includes the just-appended token.

| Fixture | Useful history (MiB) | Useful fraction of 1 GiB | Hypothetical assigned 16-token pages (MiB) |
| --- | ---: | ---: | ---: |
| single-16 | 0.50 | 0.049% | 0.50 |
| single-128 | 4.00 | 0.391% | 4.00 |
| single-512 | 16.00 | 1.563% | 16.00 |
| single-2047 | 63.97 | 6.247% | 64.00 |
| ragged-4 | 68.56 | 6.696% | 70.00 |
| ragged-16 | 110.47 | 10.788% | 113.00 |

All 16 slots are active in `ragged-16`, yet most of each slot's reservation is unused future capacity. A 16-token page scheme would assign 113 MiB of payload to those prefixes, including about 2.53 MiB of page tails. Page tables and allocator metadata are excluded. A preallocated 1 GiB page pool would still reserve 1 GiB physically; the difference is reusable space within the pool. No allocation reduction or speedup has been measured or implemented here.

## What this means for Tu's work

Continuous batching reuses free request slots. It does not pack the unused tail of an active fixed slot. Paging could address that capacity limitation, but requires new attention addressing and lifecycle logic; it does not automatically make this already-small model faster on a 120 GB GH200. The 16-request limit also remains an independent constraint.

The existing fast attention already reduces redundant work across grouped query heads. Its measured speedup is established separately in the [GH200 record](validation-results/vista-gh200-20261128/README.md). Useful KV bytes divided by kernel time is an effective workload rate, not measured DRAM bandwidth: actual reads, reuse, shared-memory traffic and cache hits require profiler counters.

For today's scope, use this analysis to explain the design tradeoff, retain the validated fixed layout, and prioritize long-to-short slot-reuse validation. A subsequent bounded performance experiment is fusing RoPE and KV store with Aaron; see [Tu's work plan](tu-attention-plan.md). Neither proposed change has a new GPU result yet.
