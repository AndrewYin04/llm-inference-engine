# Testing

The small test suite checks public request behavior and numerical outputs.

Rayaan's [November 10 Vista validation](validation-results/vista-validation-20261110/README.md) passed model comparisons, executor contracts, GPU sanitizers, and CPU ThreadSanitizer checks for the earlier paged-cache engine with the RoPE correction. Those original records are retained. The combined engine passed the same checks on the [MSI GTX 1650 Ti](validation-results/msi-gtx1650ti-20261127/README.md); the [November 28 GH200 runs](validation-results/vista-gh200-20261128/README.md) now provide the combined-engine Vista evidence. The first run exposed BF16 near-tie contract failures; follow-up runs passed after the contracts used teacher forcing and logged near ties. Fixed whole-model BF16 tolerance did not pass on every step: the separate FP32 precision study and matching greedy tokens qualify the numerical result.

## CPU tests

```sh
cmake -S . -B build-cpu -DBUILD_GPU=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

The runtime test covers queued input, fixed batches, EOS, token limits, invalid requests, and cleanup after an executor error. It also checks that continuous batching refills a freed slot without exceeding its limit, the exact decode batch sequence of each policy, the decode-step counts of both policies on one workload, `--ignore-eos`, late arrivals, the fixed-group timeout, and the queue's `try_pop`, `pop_until`, and `drained`. Python tests also cover the scheduler workload generator. Python tests cover tokenization, request limits, numerical comparison, and preserving an existing output file. CPU tests do not validate CUDA execution.

On Linux, add `-DENABLE_TSAN=ON` in a separate CPU build to check concurrency with ThreadSanitizer.

## GPU checks

`scripts/run_suite.sh` runs all of the checks below and records each one's
status; see the [Vista runbook](vista-runbook.md). Run them one by one as
follows, with a new report path each time.

For model-free attention/cache validation without Python packages, see [Tu's checkpoint demo](checkpoint-attention-demo.md). It checks unequal-length, reordered-slot, multi-layer, and untouched-cache cases against a scalar CPU reference, for both the original and the optimized kernels.

```sh
mkdir -p results
./build/engine_contract --model /path/to/llama-1b --contracts
./build/engine_contract --model /path/to/llama-1b --modes
python python/kernel_reference.py --kernel-bench ./build/kernel_bench --report results/kernels.json
python python/reference.py --model /path/to/llama-1b --engine-contract ./build/engine_contract \
  --requests requests.json --report results/reference.json --keep-reference
python python/reference.py --model /path/to/llama-1b --engine-contract ./build/engine_contract \
  --requests requests.json --report results/reference-optimized.json \
  --engine-arg=--attention --engine-arg=fast --engine-arg=--fused-norm --engine-arg=--gemm --engine-arg=custom
python python/precision_study.py --model /path/to/llama-1b \
  --teacher-requests results/reference.requests.json --hf-bf16 results/reference.hf.json \
  --engine baseline=results/reference.engine.jsonl --engine optimized=results/reference-optimized.engine.jsonl \
  --report results/precision.json
compute-sanitizer --tool memcheck --leak-check full ./build/engine_contract --model /path/to/llama-1b --contracts
compute-sanitizer --tool racecheck ./build/kernel_bench --profile-once
compute-sanitizer --tool synccheck ./build/kernel_bench --profile-once
```

- **`--contracts`** compares isolated and batched requests, reordered IDs,
  reused cache slots, the 16-request capacity, and admission of a request while
  another decodes, with the original kernels and again with the optimized ones.
- **`--modes`** runs a mixed-length scenario under all 16 combinations of
  attention kernel, fused norms, and projection backend. Each compares logits within `rtol=0.02, atol=0.25` and greedy choices against the
  original engine under teacher forcing; near-tied token differences are accepted
  within the contract tolerance and logged. It covers serial
  and batched prefill, GPU and fused token selection, and CUDA graph capture and
  replay.
- **`kernel_reference.py`** builds inputs and expected outputs with PyTorch and
  Hugging Face's Llama modules and checks both versions of every kernel within
  `rtol=0.02, atol=0.02`; selected tokens must match exactly. It needs no model
  weights.
- **`reference.py`** compares the whole model with Hugging Face BF16, teacher
  forced, for up to three steps per request (`--steps N` for more). It runs
  Hugging Face in a child process that exits before the engine starts, because
  on a 4 GB GPU the two do not fit together. `--engine-arg` passes engine
  switches; the logits path is always used. Missing dependencies or no CUDA
  device give a skipped report and exit code 77.
- **`precision_study.py`** measures the engine and Hugging Face BF16 against
  Hugging Face FP32 on the CPU. A fixed tolerance between two BF16
  implementations fails on some steps by chance, so the criterion is that the
  engine is at least as close to FP32 as Hugging Face BF16: mean logit error no
  larger, at least as many steps within the fixed tolerance, and at least as
  many tokens equal to FP32's. It needs about 12 GB of free memory.
- **Sanitizers:** memcheck over the model contracts; racecheck and synccheck
  over one launch of every kernel variant (`--profile-once`), which covers every
  shared-memory and barrier pattern far faster than the model contracts.

Reports in `results/` record the Git revision and dirty state, model path and
hash, input hash, GPU, and comparisons. A dirty revision does not identify the
exact source changes. A passing CPU test or skipped GPU check is not evidence
of GPU correctness.

## November 30 cache extension

The [reviewed cache model record](validation-results/vista-cache-model-20261130/README.md)
contains passing reuse/graph contracts and model-backed memcheck, with eight
logged batched near ties. The separate model-free record contains fusion and
stale-tail checks with memcheck/racecheck/synccheck. Fixed-control exact tokens
pass in all ten runs, with a small 0.54% throughput gain. Continuous inference
repeatability remains unresolved where prefill groups differ; failed sweeps
are not passing validation. Fusion remains opt-in.
