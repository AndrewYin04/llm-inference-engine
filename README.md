# ECE379K LLM scheduling project

This project studies how CPU request scheduling affects GPU transformer inference. The main question is whether continuous batching can increase throughput while keeping request latency close to a fixed-batch baseline.

Fixed batching admits a group of requests and waits for the whole group to finish before admitting another. Continuous batching fills available slots as individual requests finish. Comparing the two policies with the same model and GPU separates scheduler effects from model computation.

The proposal targets at least 16 simultaneously active requests and at least 25% higher throughput with p95 request latency no more than 25% above the fixed-batch baseline on the same mixed-length workload. On a Vista GH200 both targets are met: with 64 mixed-length requests on 16 slots, continuous batching gave 1.80x the throughput of fixed batching at 0.56x its p95 latency with every optimization (7,404 against 4,103 output tokens/s), and 1.76x at 0.57x with the original kernels. From one request at a time on the original engine (188.6 tokens/s) to every optimization, throughput rose 39.3x. See the [GH200 record](docs/validation-results/vista-gh200-20261128/README.md) and the [report](report/paper.pdf).

## Visual progress demo

The [Inference Observatory](demo/README.md) replays the measured GH200 fixed and continuous runs (64 requests, 16 slots, original and optimized engines), shows the optimization ladder on the GH200 and the GTX 1650 Ti, Tu's attention checks and kernel timings, and an interactive admission illustration. Open `demo/dist/index.html` directly in a modern browser; no GPU or dependencies are needed. It replays recorded data, with links to the original evidence. See the demo guide for a three-minute presentation walkthrough and data regeneration instructions.

## Record live answers

`python/terminal_demo.py` runs 16 prompts through one shared engine with
four active slots. Four tmux panes show live answers and scroll to keep the
newest text visible. A finished request's pane is reused when the scheduler
admits another request. Full answers and timings are saved for all 16.
A full-width scheduler strip below the answers shows all 16 prompts in
four rows as yellow **QUEUED**, cyan **SERVICING**, or green
**DONE**. Servicing includes prefill and decode. Failed requests appear red.
Each prompt has a live progress bar showing generated tokens against its limit.
An answer that stops early at EOS turns green with its actual count; the bar
does not estimate time remaining.
The prompts mix short definitions with longer lists and explanations.
Twelve requests initially wait behind the four active slots, making the
difference between fixed and continuous admission visible.

Run inside a Vista GPU allocation after loading the modules and activating
the Python environment described in the [Vista runbook](docs/vista-runbook.md).
The model and tmux must be available locally. Rebuild the engine after pulling
this branch so `--stream` reports admission before the first token. Start tmux from the
compute node, since a session on the login node does not move with an allocation.

```sh
cmake -S . -B build-demo -DBUILD_GPU=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build-demo --target inference --parallel 8
python python/terminal_demo.py --model "$MODEL_DIR" --engine build-demo/inference --policy fixed --out results/video-fixed
python python/terminal_demo.py --model "$MODEL_DIR" --engine build-demo/inference --policy continuous --out results/video-continuous
```

Start screen recording on your computer, then press Enter in the top-left pane.
After the run, press Ctrl-b followed by d to detach. The script prints commands
to reopen or close its own tmux session. It leaves existing sessions alone.
Use a fresh output directory for each run.
To stop an unfinished run, detach with Ctrl-b then d and press Ctrl-C in the
original terminal. Ctrl-C inside a pane stops only that viewer.

Both commands use the same 16 prompts, four slots, the baseline engine,
warmup, and a 512-token output limit for every prompt. `--max-new-tokens N`
changes that common limit. Use `--preset optimized` on both to compare the
faster engine, or `--prompts prompts.json` to supply 16 `id` and `prompt`
records. The common limit also overrides any limits in that file.
`--batch-size` accepts 1–4 and defaults to 4. EOS remains enabled, so output lengths and
completion order depend on the answers.

The demo reads real admission and token events from `tokens.jsonl`; updates may show several
tokens together between screen refreshes. Each `answer-<id>.json` contains
the growing text and is replaced with the full answer and timings at completion.
The final engine output, summary, and log are retained alongside it.

Displayed times come from the engine and exclude model loading and warmup.
Streaming adds file I/O to the run, so omit the engine's optional `--stream`
flag for normal benchmarks. The demo always enables it. tmux arranges the
terminals; screen recording on your computer produces the video file.

## Current implementation status

Continuous batching, the optimized kernels, the benchmark suite, the report, and the GH200 and MSI GPU results are merged into `main`. To run everything on Vista, follow the [Vista runbook](docs/vista-runbook.md). The repository contains an adapted inference engine that loads the supported BF16 Safetensors checkpoint directly. It does not use llama.cpp or GGUF. The old Tiny-vLLM submodule has been removed.

| Component | Present in source | Validation or remaining work |
| --- | --- | --- |
| Model loader | BF16 checkpoint loading, configuration and tensor checks, RoPE factor read from `config.json`, fused weight layout | Loaded on Vista (GH200) and on the MSI (GTX 1650 Ti) |
| Transformer executor | Shared prefill/decode, batched prefill, up to 16 active request slots, every optimization a run-time switch | All 16 kernel/projection combinations pass the executor contracts on the MSI |
| Attention and KV cache | Original kernel and a grouped-query kernel; fixed 1 GiB cache across 16 slots | Both match PyTorch; optimized kernel 15-42x faster in decode on the GH200 |
| Norms, RoPE, activation | Original kernels and fused, vectorized replacements | Both match PyTorch |
| Projections and output | cublasGemmEx, fused, tuned cuBLASLt, and a custom decode GEMM; CPU, GPU, and fused token selection | All match within tolerance; engine at least as close to FP32 as Hugging Face BF16 |
| Scheduler | Fixed and continuous batching, timed arrivals, group timeout, batched prefill | CPU and ThreadSanitizer tests pass |
| Evaluation | `scripts/run_suite.sh`: validation, kernel benchmarks, end-to-end ladder and sweeps, Nsight Systems and Compute | Ran end to end on the GH200 (Vista jobs 1176854, 1176902, 1177672) and the MSI ([runbook](docs/vista-runbook.md)) |
| Report and slides | `report/paper.tex`, `report/slides.tex`, tables generated from results | Built from the GH200 results, with the GTX 1650 Ti for comparison |

Rayaan completed Vista validation on November 10, 2026. The [build records](docs/validation-results/vista-midterm/) and [model generation record](docs/validation-results/vista-model-20261110/README.md) show CUDA compilation, CPU tests, 21 corrected kernel comparisons, and successful two-request generation on an NVIDIA GH200. The initial RoPE factor 32 was corrected to the pinned checkpoint's factor 8 in `c411fce`.

The [full validation record](docs/validation-results/vista-validation-20261110/README.md) contains six passing model comparisons across two prompts and three steps each. All greedy choices match and logits meet `rtol=0.02, atol=0.25`. [Executor checks](docs/validation-results/vista-contracts-20261110/) passed, including the 16-request capacity and 2,048-token sequence boundary. GPU memory, race, and synchronization checks reported no errors in the exercised cases. Both CPU ThreadSanitizer suites passed.

These records identify the earlier paged-cache engine with the RoPE correction. This branch carries over that correction and the original evidence while keeping the simplified fixed-slot cache and input thread. The combined source has since run on the MSI GTX 1650 Ti and on Vista (below). The recorded generation timing is a single smoke test, not a repeated benchmark or scheduler speedup. See [validation instructions](docs/validation.md) and the [profiling guide](docs/profiling.md) for the next runs.

A later [eight-request fixed-batch demonstration](docs/validation-results/vista-fixed-batch-demo-20261110/README.md) completed successfully. Its timeline shows two short requests finishing by 82.79 ms while the next group waited until 550.78 ms. The figure uses timings transcribed from terminal output; it illustrates admission behavior, not a measured continuous-batching speedup.

Additional [longer-prompt checks](docs/validation-results/vista-long-prefill-20261110/README.md) found an unresolved numerical discrepancy: 23 of 24 comparisons passed, all 24 greedy tokens matched, but the 473-token prompt's initial logits exceeded the existing tolerance in 29 entries. The isolated run reproduced it. A follow-up full-versus-split diagnostic also found path sensitivity in Hugging Face itself. No inference math or tolerances were changed; short-prompt passing results do not establish universal numerical agreement.

An additional [eight-prompt text-generation demo](docs/validation-results/vista-midpoint-text-demo-20261110/README.md) completed with 466 generated tokens in 1,037.02 ms (449.36 tokens/s in this single run). Six requests ended at EOS and two reached their 128-token output limits. The preserved prompt/answer transcript demonstrates end-to-end generation; it is not an independent numerical validation or repeated performance benchmark.

On November 27-28, 2026, the combined engine with both schedulers ran end to end on the team's [MSI GTX 1650 Ti](docs/validation-results/msi-gtx1650ti-20261127/README.md). Executor contracts, memcheck, and ThreadSanitizer passed, and Vista's two reference requests passed again with Vista's tokens. On 64 mixed-length requests submitted at once to 16 slots, continuous batching produced 107.0 output tokens/s against 64.0 for fixed batching (1.67x), with p95 latency at 0.60x the fixed policy's and identical tokens. This meets both proposal targets on this GPU. With Poisson arrivals at 0.8 requests/s, throughput rose only 1.10x because arrivals limited it, while p95 latency fell to 0.64x. These are laptop-GPU results from an early version; the [GH200 record](docs/validation-results/vista-gh200-20261128/README.md) has the final measurements.

## November 30 cache follow-up and final report

The review branch adds optional `--fused-rope-cache`, stronger cache reuse/graph
checks and paired experiments. On GH200, repeated component timings improve
1.14–1.38x with clean focused checks/sanitizers. Model-backed contracts and
memcheck pass with explicitly logged near ties. A five-pair fixed 16-slot
control improves throughput only 0.54%; continuous controls show no consistent
benefit and include token differences with different prefill groups. Fusion
stays outside the optimized preset. These results are separate from the
November 28 headline suite above. See the [reviewed model-backed record](docs/validation-results/vista-cache-model-20261130/README.md).

The [report and slide build guide](report/README.md) identifies the canonical
sources and evidence figures. The [submission checklist](docs/final-report-checklist.md)
maps the professor's requirements, including the approved GPU-baseline
substitution and remaining role/final-tag reproduction sign-offs.

## Team ownership

These responsibilities come from the committed [proposal](continuous-batching-project-proposal.pdf); this table maps them onto today's files rather than assigning new work. The team has confirmed this division of responsibility.

| Owner | Responsibility | Starting points |
| --- | --- | --- |
| Tu Duong | Validate and optimize decode attention and KV-cache updates; measure memory behavior and context-length scaling | `engine/kernels.cu`, cache lifecycle in `engine/engine.cu`, engine smoke and model reference checks |
| Aaron Cheng | Normalization, RoPE, residual and activation kernels; launch, occupancy, and memory analysis | `engine/kernels.cu`; Aaron also committed the shared baseline infrastructure |
| Andrew Yin | Scheduler, continuous batching, batch preparation, coordination, and end-to-end latency | `engine/runtime.cpp`, `engine/executor.h`, `tests/runtime_test.cpp` |
| Rayaan Hasan | Matrix projections and output-path optimization; numerical validation and throughput | `Engine::State::project` and logits/selection in `engine/engine.cu` |

Baseline code already existing in someone's area does not mean that owner's task is complete. Each owner must understand it, establish correctness, and provide measurements for a bounded change. Coordinate edits because multiple owners share `engine/kernels.cu` and `engine/engine.cu`.

Tu's completed evidence, cache data layout, and remaining opportunities are described in [Tu's attention and KV-cache work plan](docs/tu-attention-plan.md).

For the progress checkpoint, [Tu's model-free attention/cache demo](docs/checkpoint-attention-demo.md) provides focused cache-isolation and attention checks plus baseline GPU timings, without model weights or Python packages. The checkpoint work is now merged into `main`; the old feature branch is historical. Tu completed six fixed-cache attention/cache cases on Vista with no cache mismatches and a clean memcheck, and recorded CUDA-event timings. The [original reports and logs](docs/checkpoint-evidence/attention-20261110-142939/) identify the tested source. Both kernels subsequently passed the [November 28 GH200 fixture](docs/validation-results/vista-gh200-20261128/README.md). These component checks are separate from whole-model comparisons. See [cache capacity analysis](docs/cache-capacity.md) for useful-prefix storage and paging tradeoffs.

## Code map and execution contract

```text
prompts.json
  -> python/tokenizer.py encode
  -> requests.json (token IDs)
  -> engine/main.cpp
  -> run_scheduler in engine/runtime.cpp (--policy fixed | continuous)
  -> Executor: prefill / decode_step / release
  -> Engine in engine/engine.cu
  -> CUDA operations in engine/kernels.cu + cuBLAS projections
  -> results.jsonl + summary
  -> python/tokenizer.py decode
```

- `prefill(id, prompt)` reserves a free cache slot, consumes the prompt, and returns its first generated token. The cache contains the prompt, not that returned token yet.
- `decode_step(ids, last_tokens)` consumes one token for each selected request and returns the next token. Output rows correspond to the input ID order, not necessarily slot order. Requests can have unequal cached lengths.
- `release(id)` makes that request's slot available for reuse.
- An `Engine` must be used by its creating thread. One CPU input thread parses the request file, then converts records and submits each one to a bounded queue at its optional `arrival_ms`, while the main thread runs inference. Record conversion can overlap GPU work.
- The same position-aware attention path serves prefill and decode. Numerical changes to that shared path can affect both.

The engine batches KV writes into one kernel per layer and projects only each prompt's final row to vocabulary logits. [Scheduler and continuous batching](docs/continuous-batching.md) describes both policies and their options; [engine variants](docs/engine-variants.md) describes each GPU optimization switch, its owner, and its measured effect.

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

Other CUDA GPUs can serve as development fallbacks: use `-DCMAKE_CUDA_ARCHITECTURES=80` for an A100 and `75` for the team's GTX 1650 Ti test laptop. The engine has no compute-capability minimum. On GPUs below 8.0, BF16 GEMMs run without tensor cores and are much slower. Use Vista for final performance measurements.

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

Run the fixed-batch baseline and continuous batching:

```sh
python python/tokenizer.py encode --model /path/to/llama-1b --input prompts.json --output requests.json
./build/inference --model /path/to/llama-1b --input requests.json --output fixed.jsonl --policy fixed --batch-size 16 --warmup
./build/inference --model /path/to/llama-1b --input requests.json --output continuous.jsonl --policy continuous --batch-size 16 --warmup
./build/inference --model /path/to/llama-1b --input requests.json --output optimized.jsonl --policy continuous --warmup --preset optimized
python python/tokenizer.py decode --model /path/to/llama-1b --input continuous.jsonl --output answers.jsonl
```

Each request needs a unique nonnegative ID, 1 to 512 prompt tokens, and a positive output-token limit. Prompt plus requested output must fit 2,048 tokens. Generation is greedy and stops at EOS or the output limit. Use new output filenames for each run.

The program writes completed requests to the output file and aggregate timings to `<output>.summary.json`. Model loading and `--warmup` are measured separately from request processing. Request times start at the request's `arrival_ms` (0 if absent), so they include waiting for a slot. A later invalid request can leave earlier completed results in the output; failed runs exit with an error and do not write a completed summary.

Prefill defaults to serial; `--prefill batched` packs admitted prompts into passes of at most 512 tokens, and `--preset optimized` enables it. Fixed batching admits replacement requests only after the current group finishes; continuous batching admits them between decode steps. `decode_ms` accumulates the duration of whole decode steps in which a request participates; it is not that request's exclusive GPU time. See [the scheduler guide](docs/continuous-batching.md) for `--ignore-eos`, `--batch-timeout-ms`, `--cuda-graphs`, timed arrivals, and the summary fields.

Compare the two policies on a seeded mixed-length workload with `python/compare_schedulers.py`; run every variant, sweep, and profile with `scripts/run_suite.sh` (see the [runbook](docs/vista-runbook.md)). Freeze inputs, model revision, precision, output/stop rules, and measurement settings, and retain an unoptimized attention path for paired comparisons of later kernel work.

## Tests and sources

Tests exercise public request behavior and numerical outputs. CPU tests can run without CUDA:

```sh
cmake -S . -B build-cpu -DBUILD_GPU=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

On Windows with MSYS2, use the `MinGW Makefiles` generator and `mingw32-make`. See [testing](docs/validation.md) for the model comparison and GPU memory check.

The [project proposal](continuous-batching-project-proposal.pdf) describes the research goals. The inference code adapts Tiny-vLLM; [third-party sources](THIRD_PARTY.md) records attribution, and [AI disclosure](AI_LOG.md) records assistance.
