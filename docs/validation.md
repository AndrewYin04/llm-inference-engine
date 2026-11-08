# Testing

The small test suite checks public request behavior and numerical outputs.

Rayaan's [November 10 Vista validation](validation-results/vista-validation-20261110/README.md) passed model comparisons, executor contracts, GPU sanitizers, and CPU ThreadSanitizer checks for the earlier paged-cache engine with the RoPE correction. Those original records are retained. A full GPU rerun of the combined fixed-slot engine and input-thread runtime remains pending.

## CPU tests

```sh
cmake -S . -B build-cpu -DBUILD_GPU=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

The runtime test covers queued input, fixed batches, EOS, token limits, invalid requests, and cleanup after an executor error. Python tests cover tokenization, request limits, numerical comparison, and preserving an existing output file. CPU tests do not validate CUDA execution.

On Linux, add `-DENABLE_TSAN=ON` in a separate CPU build to check concurrency with ThreadSanitizer.

## GPU checks

For model-free attention/cache validation and CUDA-event timings without Python packages, see [Tu's checkpoint demo](checkpoint-attention-demo.md). It adds unequal-length, reordered-slot, multi-layer, and untouched-cache checks against a scalar CPU reference. It complements the full-model checks below.

Build on Vista using the README commands and install `python/requirements.txt`. Use a new report path for each run.

```sh
mkdir -p results
./build/engine_contract --model /path/to/llama-1b --contracts
python python/reference.py --model /path/to/llama-1b --engine-contract ./build/engine_contract --requests requests.json --report results/reference.json
compute-sanitizer --tool memcheck --leak-check full ./build/engine_contract --model /path/to/llama-1b --contracts
```

The engine smoke check compares isolated and batched requests, reordered IDs, reused cache slots, and the 16-request capacity. The model check compares logits and greedy tokens with Hugging Face using `rtol=0.02, atol=0.25`. Each engine consumes the same reference-generated tokens. This check ignores EOS; the runtime test covers stopping.

The reference checks up to three steps per request by default. Use `--steps N` for a longer comparison. Missing reference dependencies or an unavailable CUDA device produce a skipped report and exit code 77.

Reports in `results/` record the Git revision and dirty state, model path and hash, input hash, GPU, and comparisons. A dirty revision does not identify the exact source changes. Keep the GPU, model, workload, and warm-up policy fixed when comparing schedulers. A passing CPU test or skipped GPU check is not evidence of GPU correctness.
