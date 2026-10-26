# ECE379K LLM scheduling project

This project studies how CPU request scheduling affects GPU transformer inference. The main question is whether continuous batching can increase throughput while keeping request latency close to a fixed-batch baseline.

Fixed batching admits a group of requests and waits for the whole group to finish before admitting another. Continuous batching fills available slots as individual requests finish. Comparing the two policies with the same model and GPU separates scheduler effects from model computation.

The proposal targets at least 16 simultaneously active requests and at least 25% higher throughput with p95 request latency no more than 25% above the fixed-batch baseline on the same mixed-length workload. These are evaluation targets, not measured results. Use generated output tokens per second for the implementation's throughput measurement.

## Current implementation status

The implementation is on `feature/inference-baseline`. To use it after cloning:

```sh
git switch feature/inference-baseline
```

For a fresh clone that has only the remote branch, use `git switch --track origin/feature/inference-baseline` instead. This branch contains an adapted inference engine that loads the supported BF16 Safetensors checkpoint directly. It does not use llama.cpp or GGUF. The old Tiny-vLLM submodule has been removed from this branch.

| Component | Present in source | Validation or remaining work |
| --- | --- | --- |
| Model loader | BF16 checkpoint loading, configuration and tensor checks, corrected RoPE factor 8 | Checkpoint loaded successfully in the earlier Vista run |
| Transformer executor | Shared prefill/decode, greedy selection, up to 16 active request slots | Earlier engine passed model comparisons and contracts; rerun the combined source |
| KV cache and attention | Fixed storage of 1 GiB across 16 request slots, batched K/V writes, causal grouped-query attention | Validate the fixed-slot cache with the carried-over correction, then profile |
| Fixed-batch scheduler | Queued input, EOS/length stopping, early completion reporting, cleanup | CPU contract tests exist; measure the current runtime on Vista |
| Continuous scheduler | Not implemented | Refill slots as requests finish, retaining the same executor |
| Text tools and references | Tokenizer encode/decode and full-model comparison | Earlier model comparison passed; repeat it with the combined engine |
| Performance evaluation | Result files, aggregate timings, and a repeated fixed-batch harness | Profiling, benchmark runs, and fixed/continuous comparisons remain |

Rayaan completed Vista validation on November 10, 2026. The [build records](docs/validation-results/vista-midterm/) and [model generation record](docs/validation-results/vista-model-20261110/README.md) show CUDA compilation, CPU tests, 21 corrected kernel comparisons, and successful two-request generation on an NVIDIA GH200. The initial RoPE factor 32 was corrected to the pinned checkpoint's factor 8 in `c411fce`.

The [full validation record](docs/validation-results/vista-validation-20261110/README.md) contains six passing model comparisons across two prompts and three steps each. All greedy choices match and logits meet `rtol=0.02, atol=0.25`. [Executor checks](docs/validation-results/vista-contracts-20261110/) passed, including the 16-request capacity and 2,048-token sequence boundary. GPU memory, race, and synchronization checks reported no errors in the exercised cases. Both CPU ThreadSanitizer suites passed.

These records identify the earlier paged-cache engine with the RoPE correction. This branch carries over that correction and the original evidence while keeping the simplified fixed-slot cache and input thread. A full GPU rerun of this combined source remains pending. The recorded generation timing is a single smoke test, not a repeated benchmark or scheduler speedup. See [validation instructions](docs/validation.md) and the [profiling guide](docs/profiling.md) for the next runs.

A later [eight-request fixed-batch demonstration](docs/validation-results/vista-fixed-batch-demo-20261110/README.md) completed successfully. Its timeline shows two short requests finishing by 82.79 ms while the next group waited until 550.78 ms. The figure uses timings transcribed from terminal output; it illustrates admission behavior, not a measured continuous-batching speedup.

Additional [longer-prompt checks](docs/validation-results/vista-long-prefill-20261110/README.md) found an unresolved numerical discrepancy: 23 of 24 comparisons passed, all 24 greedy tokens matched, but the 473-token prompt's initial logits exceeded the existing tolerance in 29 entries. The isolated run reproduced it. A follow-up full-versus-split diagnostic also found path sensitivity in Hugging Face itself. No inference math or tolerances were changed; short-prompt passing results do not establish universal numerical agreement.

An additional [eight-prompt text-generation demo](docs/validation-results/vista-midpoint-text-demo-20261110/README.md) completed with 466 generated tokens in 1,037.02 ms (449.36 tokens/s in this single run). Six requests ended at EOS and two reached their 128-token output limits. The preserved prompt/answer transcript demonstrates end-to-end generation; it is not an independent numerical validation or repeated performance benchmark.

## Team ownership

These responsibilities come from the committed [proposal](continuous-batching-project-proposal.pdf); this table maps them onto today's files rather than assigning new work. The owners should confirm any later team changes.

| Owner | Responsibility | Starting points |
| --- | --- | --- |
| Tu Duong | Validate and optimize decode attention and KV-cache updates; measure memory behavior and context-length scaling | `engine/kernels.cu`, cache lifecycle in `engine/engine.cu`, engine smoke and model reference checks |
| Aaron Cheng | Normalization, RoPE, residual and activation kernels; launch, occupancy, and memory analysis | `engine/kernels.cu`; Aaron also committed the shared baseline infrastructure |
| Andrew Yin | Scheduler, continuous batching, batch preparation, coordination, and end-to-end latency | `engine/runtime.cpp`, `engine/executor.h`, `tests/runtime_test.cpp` |
| Rayaan Hasan | Matrix projections and output-path optimization; numerical validation and throughput | `Engine::State::project` and logits/selection in `engine/engine.cu` |

Baseline code already existing in someone's area does not mean that owner's task is complete. Each owner must understand it, establish correctness, and provide measurements for a bounded change. Coordinate edits because multiple owners share `engine/kernels.cu` and `engine/engine.cu`.

Tu's concrete first task and the attention/cache data layout are described in [Tu's attention and KV-cache work plan](docs/tu-attention-plan.md).

## Code map and execution contract

```text
prompts.json
  -> python/tokenizer.py encode
  -> requests.json (token IDs)
  -> engine/main.cpp
  -> run_fixed_batches in engine/runtime.cpp
  -> Executor: prefill / decode_step / release
  -> Engine in engine/engine.cu
  -> CUDA operations in engine/kernels.cu + cuBLAS projections
  -> results.jsonl + summary
  -> python/tokenizer.py decode
```

- `prefill(id, prompt)` reserves a free cache slot, consumes the prompt, and returns its first generated token. The cache contains the prompt, not that returned token yet.
- `decode_step(ids, last_tokens)` consumes one token for each selected request and returns the next token. Output rows correspond to the input ID order, not necessarily slot order. Requests can have unequal cached lengths.
- `release(id)` makes that request's slot available for reuse.
- An `Engine` must be used by its creating thread. One CPU input thread parses the request file, then converts records and feeds a bounded queue while the main thread runs inference. Record conversion can overlap GPU work. The input does not specify timed arrivals.
- The same position-aware attention path serves prefill and decode. Numerical changes to that shared path can affect both.

The baseline already batches KV writes into one kernel per layer and projects only the final prompt row to vocabulary logits. These are existing behaviors. It still transfers full logits to the CPU for greedy selection.

## Design

- **CPU scheduling:** read requests on one CPU thread, queue them for the GPU runner, manage batches and token limits, and report completed responses
- **GPU inference:** keep model weights and a fixed key/value cache with one slot per active request in GPU memory, process prompts, and generate tokens through the transformer layers
- **Text tools:** use the model's tokenizer to convert text to token IDs and generated IDs back to text
- **Evaluation:** compare numerical outputs against PyTorch and measure throughput, time to first token, and request latency

The scheduler uses three executor operations: `prefill` processes a prompt and returns its first generated token, `decode_step` advances a batch by one token per request, and `release` frees a request's cache. This boundary lets scheduling policies share the same inference code. The cache reserves 1 GiB for up to 16 active requests of 2,048 tokens each.

The implementation uses C++20 and CUDA with cuBLAS for matrix projections. The selected model is BF16 Llama 3.2 1B Instruct, targeting one Vista GH200 GPU node at TACC. Python supplies text tools and reference checks; the C++/CUDA executable accepts token IDs and has no Python runtime dependency.

## Build and run

Team members: the shared Stockyard directory is `/work/11856/tud/379k-transformers`, using Unix group `G-828326` and charge code `TRA25006`. Follow the [Vista shared workspace and GPU access guide](docs/vista-shared-workspace.md) to access it from your own account, verify permissions, and request a temporary GPU session. Keep personal code checkouts and builds separate; the shared directory is persistent storage, not a reserved compute node.

Requirements: CMake 3.24 or newer, a C++20 compiler, and CUDA 12 or newer. The default GPU target is `sm_90` for Vista's Hopper GPU. Build on Vista because its Grace CPU uses Arm. Run the GPU commands below in a Vista GPU allocation, such as `gh-dev`; see the [Vista guide](https://docs.tacc.utexas.edu/hpc/vista/) for access and job setup.

```sh
module load gcc/13.2.0 cuda/12.5
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build --parallel
```

Other compatible CUDA GPUs can serve as development fallbacks. For an A100, configure with `-DCMAKE_CUDA_ARCHITECTURES=80` instead. Use Vista for final performance measurements.

For the text tools, install the Python dependencies and download the selected checkpoint using your approved Hugging Face access. Keep weights outside the repository. This command pins the model revision and downloads the BF16 checkpoint files the engine uses.

```sh
python -m pip install -r python/requirements.txt
hf download meta-llama/Llama-3.2-1B-Instruct \
  --revision 898999bd25b40516fce5a5b8f0948f4c81c650bc \
  --local-dir /path/to/llama-1b \
  --include "config.json" "generation_config.json" "tokenizer*" \
            "special_tokens_map.json" "model.safetensors" "LICENSE.txt" "USE_POLICY.md"
```

Put requests in `prompts.json`:

```json
[
  {"id": 1, "prompt": "Explain what a mutex does.", "max_new_tokens": 32},
  {"id": 2, "prompt": "What is a GPU thread block?", "max_new_tokens": 24}
]
```

Run the fixed-batch baseline:

```sh
python python/tokenizer.py encode --model /path/to/llama-1b --input prompts.json --output requests.json
./build/inference --model /path/to/llama-1b --input requests.json --output results.jsonl --batch-size 16
python python/tokenizer.py decode --model /path/to/llama-1b --input results.jsonl --output answers.jsonl
```

Each request needs a unique nonnegative ID, 1 to 512 prompt tokens, and a positive output-token limit. Prompt plus requested output must fit 2,048 tokens. Generation is greedy and stops at EOS or the output limit. Use new output filenames for each run.

The program writes completed requests to `results.jsonl` and aggregate timings to `results.jsonl.summary.json`. Model loading is measured separately from request processing. The input thread parses the file before queueing requests, then converts records while the GPU runner consumes fixed batches. Request times start when the runner starts, so they include waiting for input and earlier batches. A later invalid request can leave earlier completed results in the output; failed runs exit with an error and do not write a completed summary.

Prefill is serial. Finished requests are reported immediately, but replacement requests are admitted only after the current fixed group finishes. `decode_ms` accumulates the duration of whole decode steps in which a request participates; it is not that request's exclusive GPU time.

Only fixed batching is currently selectable; there is no `--policy continuous` option. For the eventual study, first compare fixed and continuous scheduling with identical GPU math, then compare an optimized engine against that baseline. Freeze inputs, model revision, precision, output/stop rules, and measurement settings. Retain an unoptimized attention path for paired comparisons.

## Tests and sources

Tests exercise public request behavior and numerical outputs. CPU tests can run without CUDA:

```sh
cmake -S . -B build-cpu -DBUILD_GPU=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

On Windows with MSYS2, use the `MinGW Makefiles` generator and `mingw32-make`. See [testing](docs/validation.md) for the model comparison and GPU memory check.

The [project proposal](continuous-batching-project-proposal.pdf) describes the research goals. The inference code adapts Tiny-vLLM; [third-party sources](THIRD_PARTY.md) records attribution, and [AI disclosure](AI_LOG.md) records assistance.
