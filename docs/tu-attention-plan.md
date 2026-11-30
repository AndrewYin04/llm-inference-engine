# Tu's decode-attention and KV-cache work

Updated November 30, 2026. The team has confirmed the proposal's division of responsibility. This replaces the November 10 baseline review and its now-completed task list; that review remains in Git history.

## Ownership and current status

Tu owns attention correctness, KV-cache updates/isolation, and measurements of context-length scaling and memory behavior. Andrew owns request admission and scheduling; coordinate cache lifecycle changes with him. Rayaan owns projections/output and Aaron owns normalization, RoPE and activation kernels. Shared implementation work does not change this division.

The baseline, optimized grouped-query attention, vectorized KV stores, model-free fixture and evaluation are merged into `main`. No rewrite of the loader or scheduler is needed to finish this area.

The [November 28 GH200 evidence](validation-results/vista-gh200-20261128/README.md) includes:

- Both attention variants passing all six model-free cases, including ragged lengths, permuted slots, multiple layers and full-cache isolation checks.
- Zero cache mismatches and zero outputs outside `rtol=0.02, atol=0.02` in those fixtures.
- At context 2,047, attention decreases from about 1,679 to 40.5 microseconds (about 41.4x); this is a component measurement, not an end-to-end speedup.
- Whole-engine contracts, mode checks and sanitizer evidence in separate recorded jobs. Whole-model BF16 comparisons have the precision qualifications in [validation](validation.md); component passes do not imply every model logit meets the fixed tolerance.

## Read the path

1. `engine/executor.h`: prefill/decode/release contract and limits.
2. `engine/kernels.cuh`: fixed cache layout and kernel interfaces.
3. `Engine::State::prefill`, `Engine::decode_step`, and `Engine::release` in `engine/engine.cu`: slot assignment, lengths and lifetime.
4. `enqueue_layers`: project Q/K/V, apply RoPE, store K/V, attend to initialized history.
5. `engine/kernels.cu`: original attention, `attention_fast`, and the two KV stores.
6. `tests/attention_demo.cu`, `tests/attention_fixture.h`, and `tests/engine_contract.cpp`: independent reference, untouched-cache checks, reordered requests and slot reuse.

## Data contract

For B decode rows, Q/output are `[B, 32, 64]` and new K/V are each `[B, 8, 64]`. Input row order follows the selected request IDs, not physical slot order. A query head uses KV head `h / 4`.

The BF16 cache is `[16 slots, 16 layers, 2 K/V regions, 2048 positions, 512 values]`: 1 GiB total, 64 MiB per slot, 32 KiB per token across all layers. Kernel input strides are measured in elements, not bytes.

```text
kv_elements = 2048 * 512
base = (slot * 16 + layer) * 2 * kv_elements
K address = cache + base + position * 512 + column
V address = K address + kv_elements
```

Attention reads positions 0 through the current consumed position, after its K/V store. The token returned by prefill/decode is not cached until it is consumed by a later decode call. Release synchronizes the stream and resets slot ownership/length, without clearing cache bytes. Safe reuse depends on overwriting the new prefix and bounding every attention read to the new request's history.

The fast attention kernel parallelizes context work and reuses a KV head across four query heads; it retains the baseline's explicit BF16 score/probability rounding. The fast KV store uses vector accesses. Keep the original path for comparisons.

## Useful remaining work

The [cache-capacity analysis](cache-capacity.md) is reproducible locally and explains fixed-slot waste without claiming a GPU improvement. It is complete as an accounting tool; the hypothetical page figures do not implement paging.

The next bounded GPU task is a stronger **long-to-short slot-reuse test**: occupy a slot with a distinctive long history, release it, reuse it for a short prompt, decode several steps, and compare against an isolated fresh-engine run. Exercise both attention modes and serial/batched prefill, preserving existing tolerances and logging near ties. Existing contracts already test reuse; this explicitly stresses stale tails. Run contracts and memcheck on Vista and retain logs before claiming it passes.

After correctness, profile a possible **RoPE-plus-KV-store fusion** with Aaron. A fused operation could remove a launch and intermediate K read, but must retain the rotated K output expected by existing references and preserve graph capture. Compare cache bytes, attention outputs and model contracts; benchmark kernel and full decode latency at B={1,4,16}. Proceed only if repeated GPU measurements show a benefit. An opt-in implementation is now prepared on the follow-up branch below; GPU verification and measurements remain pending.

Paged allocation is a larger extension: it requires a page pool, per-request tables, attention addressing, release/reuse rules, graph compatibility and fragmentation tests. The current 16-request admission limit would still need a separate change to exploit more capacity. Keep paging optional unless the team explicitly expands scope.

## November 30 implementation follow-up

The reuse tests and optional RoPE/KV-store fusion are now implemented on `feature/tu-cache-followup`, with model-free byte checks, sanitizer commands and paired end-to-end measurements. [Run instructions and current validation limits](tu-cache-followup.md) describe the pending GPU acceptance checks. Paging remains a scoped future extension.

## Reviewed model-backed outcome

The [November 30 model-backed record](validation-results/vista-cache-model-20261130/README.md) now includes passing long-to-short reuse, graph switching and memcheck checks, with logged near-tie qualifications. The fixed 16-slot control measures about 0.54% higher throughput. Continuous comparisons do not establish a consistent end-to-end benefit and retain repeatability failures with differing prefill groups. This is a completed bounded cache experiment with a clear component gain and limited overall impact; fusion remains optional. Historical proposed tasks above should be read with this result in mind.
