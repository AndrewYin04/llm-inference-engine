# Tu's decode-attention and KV-cache work

Tu's original review covered `feature/basic-gpu-inference` at `5fc56fe` on November 10, 2026. The paths and cache layout below were updated when carrying that review onto `feature/inference-baseline`, whose five baseline commits end at `1cf016d`. This is a proposed work sequence for the ownership in the team proposal. GPU validation and performance results remain pending.

## What you own

Your responsibility is the CUDA path that writes a processed token's keys and values into its request's cache and computes attention over that request's history. Establish correctness first, measure the current implementation, then make one bounded optimization with a retained baseline.

Andrew owns which requests the scheduler chooses. You own making attention/cache operations work for those chosen requests even when batch order, request slots, and lengths differ. Coordinate cache layout and lifecycle edits with the engine/runtime owners. You do not need to rewrite the model loader, tokenizer, GEMMs, or scheduler to deliver your part.

## Read the actual path in this order

1. `engine/executor.h`: the public prefill/decode/release contract.
2. `engine/kernels.cuh`: dimensions, fixed cache layout, operation interfaces.
3. `Engine::prefill` and `Engine::decode_step` in `engine/engine.cu`: IDs become slots and positions, and capacity is checked.
4. `Engine::State::forward`: each layer projects Q/K/V, applies RoPE, calls `store_kv`, then calls `attention`.
5. `store_kernel`, `attention_score`, and `attention_kernel` in `engine/kernels.cu`: your primary numerical implementation.
6. `Engine::release` and `Engine::State::slot_for`: cache ownership and reuse.
7. `tests/engine_contract.cpp` and `python/reference.py`: whole-engine smoke and model reference checks.

## Data contract

For decode with B active rows:

| Input | Shape/meaning |
| --- | --- |
| Q | `[B, 32, 64]`, flattened as `[B, 2048]` |
| New K and V | Each `[B, 8, 64]`, flattened as `[B, 512]` |
| slots | B engine slot IDs; these are not external request IDs |
| positions | B zero-based positions of the tokens currently being consumed |
| Output | `[B, 32, 64]`, flattened as `[B, 2048]` |

The cache has shape `[16 slots, 16 layers, 2 K/V regions, 2048 positions, 512 values]`. Each slot/layer contains a K region `[2048, 512]` followed by a V region of the same size. BF16 elements take two bytes, so the full cache reserves 1 GiB.

For row r, layer l, and token position p:

```text
kv_elements = 2048 * 512
base = (slots[r] * 16 + l) * 2 * kv_elements
K element address = cache + base + p * 512 + column
V element address = K element address + kv_elements
```

These addresses are measured in BF16 elements, not bytes. Query head h uses KV head `h / 4`. Attention can read positions 0 through `positions[r]`, including the current token after its K/V have been stored. During prefill, rows are positions of one prompt; during decode, rows are tokens from different requests.

Releasing a slot does not clear its storage. A new prompt overwrites the prefix, and attention reads only that request's initialized history.

## What Aaron already provided

- A validated-format BF16 checkpoint loader and owned CUDA buffers.
- Stable request IDs mapped to reusable slots, capacity checks, and release.
- One batched K/V store kernel per layer, used in both prefill and decode.
- Shared position-aware causal grouped-query attention.
- Whole-engine smoke and model reference programs.

The batched writes and fixed slot storage are already part of the baseline. Measure them before choosing an optimization.

## Important review observations

1. **GPU correctness is still unestablished in the reviewed evidence.** The commit and AI disclosure record CPU validation only. Run CUDA compilation and numerical checks before treating this as a working baseline.
2. **Attention favors reference compatibility over speed.** A 64-thread block handles one query head/row. It loops over history twice and recomputes each QK score. There are two block barriers in each score computation, so a context of length L entails roughly 4L such barriers per block. This is a profiling hypothesis, not a measured bottleneck.
3. **Rounding is part of the current baseline.** Scores are rounded to BF16, then scaled/rounded; probabilities are rounded before value accumulation. Replacing this with an ordinary FP32 online softmax changes numerical behavior. Retain the original implementation and compare both outputs and end-to-end logits before deciding whether the change is acceptable.
4. **There is no standalone attention/cache check in the current branch.** The engine smoke check covers unequal prompt lengths, reordered IDs, slot reuse, and all 16 slots. It does not isolate attention or cover the full context range.
5. **No performance harness isolates your kernels yet.** The engine reference probe includes transfers and serialization, so its process duration is not a kernel benchmark. Add CUDA-event timing around repeated, preallocated device operations, with warmup and synchronization at measurement boundaries.

## Recommended first contribution

Run the existing engine smoke and model reference checks on Vista first. If they expose an attention problem or cannot isolate a case needed for your optimization, add a small focused check of public attention/cache inputs and outputs. Such a check could run without model weights. It is proposed work, not an existing test program.

Useful cases for that focused check include:

- Multiple slots with distinct K/V histories and unequal lengths, such as 1, 15, 16, 17, 31, 32, and 33.
- Permuted batch row/slot mappings.
- More than one layer; sentinel values around untouched regions to detect stray writes.
- A decode append followed by comparison with a PyTorch reference over the extended history.
- Longer representative histories: 128, 512, 1024, and 2047 consumed tokens. Keep diagnostic JSON sizes manageable.
- Keep the existing public engine checks for reordered IDs and release/reuse passing.

Have the focused check call the public kernels and compare outputs. For KV writes, compare written values and check unrelated regions remain unchanged. Keep the existing model comparison tolerance; do not loosen it to make a failing optimization pass.

The first contribution is ready when CUDA builds, engine/model checks pass on the GPU, relevant Compute Sanitizer runs pass, and a baseline timing table exists. Run any focused checks added for the chosen optimization too. Record failures if any check is unmet.

## Then choose one optimization

Profile first. A relatively contained attention candidate is to compute scores once, keep them in shared scratch, and reuse them for the weighted-value pass. Preserve the BF16 rounding points initially. Account for shared-memory use and compare with the original kernel. This reduces repeated score work but does not automatically fix serialization over context positions.

A more ambitious candidate processes context tiles with multiple warps, followed by a correct softmax reduction. Keep it as a second step. A naive one-pass online implementation may improve speed but will not reproduce the current explicit BF16 probability rounding automatically.

Suggested timing matrix: B in {1, 4, 8, 16}, cached attention lengths in {16, 128, 512, 1024, 2047}, unequal-length cases, and permuted row/slot mappings. Report attention time, cache-store time, and full decode-step latency separately. Estimated bytes are not measured bandwidth; use profiler counters for memory-traffic claims. Also check prefill, because the default math path is shared.

## GPU commands already supported

From the repository root inside a suitable CUDA allocation, follow the build instructions in README.md. Then use fresh output paths:

```sh
mkdir -p results
./build/engine_contract --model /path/to/llama-1b --contracts
python python/reference.py --model /path/to/llama-1b --engine-contract ./build/engine_contract --requests requests.json --report results/tu-baseline-model.json
compute-sanitizer --tool memcheck --leak-check full ./build/engine_contract --model /path/to/llama-1b --contracts
```

`requests.json` must contain valid tokenized requests; create it with `python/tokenizer.py encode` as shown in README.md. These engine/model checks need the authorized checkpoint. GPU checks are explicit commands, not automatically registered CUDA tests in CTest. An exit code of 77 from the Python reference check means skipped, not passed. See [validation instructions](validation.md) for details.
