# Testing

The small test suite checks public request behavior and numerical outputs.

Rayaan's [November 10 Vista validation](validation-results/vista-validation-20261110/README.md) passed model comparisons, executor contracts, GPU sanitizers, and CPU ThreadSanitizer checks for the earlier paged-cache engine with the RoPE correction. Those original records are retained. The combined engine passed the same checks on the [MSI GTX 1650 Ti](validation-results/msi-gtx1650ti-20261127/README.md); a Vista rerun remains pending.

## CPU tests

```sh
cmake -S . -B build-cpu -DBUILD_GPU=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

The runtime test covers queued input, fixed batches, EOS, token limits, invalid requests, and cleanup after an executor error. It also checks that continuous batching refills a freed slot without exceeding its limit, the exact decode batch sequence of each policy, the decode-step counts of both policies on one workload, `--ignore-eos`, late arrivals, the fixed-group timeout, and the queue's `try_pop`, `pop_until`, and `drained`. Python tests also cover the scheduler workload generator. Python tests cover tokenization, request limits, numerical comparison, and preserving an existing output file. CPU tests do not validate CUDA execution.

On Linux, add `-DENABLE_TSAN=ON` in a separate CPU build to check concurrency with ThreadSanitizer.

## GPU checks

Build on Vista using the README commands and install `python/requirements.txt`. Use a new report path for each run.

```sh
mkdir -p results
./build/engine_contract --model /path/to/llama-1b --contracts
python python/reference.py --model /path/to/llama-1b --engine-contract ./build/engine_contract --requests requests.json --report results/reference.json
compute-sanitizer --tool memcheck --leak-check full ./build/engine_contract --model /path/to/llama-1b --contracts
```

The engine smoke check compares isolated and batched requests, reordered IDs, reused cache slots, and the 16-request capacity. It also admits a request while another is mid-decode and checks that neither request's tokens change, checks that GPU greedy selection picks the CPU argmax token, and checks that CUDA graph replay generates the same tokens as direct launches. The model check compares logits and greedy tokens with Hugging Face using `rtol=0.02, atol=0.25`. Each engine consumes the same reference-generated tokens. This check ignores EOS; the runtime test covers stopping.

The reference checks up to three steps per request by default. It runs Hugging Face in a child process that exits before the engine starts, so PyTorch's GPU memory is free for the engine; on a 4 GB GPU the two do not fit together. Use `--steps N` for a longer comparison. Missing reference dependencies or an unavailable CUDA device produce a skipped report and exit code 77.

Reports in `results/` record the Git revision and dirty state, model path and hash, input hash, GPU, and comparisons. A dirty revision does not identify the exact source changes. Keep the GPU, model, workload, and warm-up policy fixed when comparing schedulers. A passing CPU test or skipped GPU check is not evidence of GPU correctness.
