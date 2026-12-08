# ECE379K LLM scheduling project

We built a C++/CUDA engine for Llama 3.2 1B Instruct and compared two ways to schedule requests on one GPU. Fixed batching waits for a whole group to finish. Continuous batching fills each slot as its request finishes.

On Vista's GH200, continuous batching reached **7,404 tokens/s versus 4,103** for fixed batching with the optimized engine. Its p95 request latency was **0.72 s versus 1.27 s**. These are medians of three runs on the same 64 requests and 16 slots. The scheduler gain was **1.80x**. The full set of scheduler and kernel changes gave **39.3x** over serial GPU inference with the original kernels. See the [results](docs/validation-results/vista-gh200-20261128/README.md) and [report](report/paper.pdf).

The numerical target is partly met. Some whole-model logits fail the original BF16 tolerance. The later FP32 study is a separate comparison, and the [testing guide](docs/validation.md) explains its scope.

## Demo

Open `demo/dist/index.html` in a browser for the scheduling replay and kernel results. It uses recorded GPU runs and works offline. The [demo guide](demo/README.md) gives the presentation walkthrough.

## Build and run

Use a Vista GPU allocation with CMake 3.24+, a C++20 compiler, and CUDA 12+. The [Vista runbook](docs/vista-runbook.md) covers GPU access and the full experiment suite.

```sh
module load gcc/13.2.0 cuda/12.5
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build --parallel
```

The engine loads a BF16 Safetensors checkpoint. Download the public copy behind the report's main results, outside the repository. Its weights are byte-identical to Meta's checkpoint. Its `config.json` sets RoPE factor 32, and the engine reads the factor from that file.

```sh
python -m pip install -r python/requirements.txt
hf download unsloth/Llama-3.2-1B-Instruct \
  --revision 5a8abab4a5d6f164389b1079fb721cfab8d7126c \
  --local-dir /path/to/llama-1b
sha256sum /path/to/llama-1b/model.safetensors   # 1ff795ff...538f
```

Put requests in `prompts.json`:

```json
[
  {"id": 1, "prompt": "Explain what a mutex does.", "max_new_tokens": 32},
  {"id": 2, "prompt": "What is a GPU thread block?", "max_new_tokens": 24}
]
```

Tokenize the prompts, run either policy, and decode the answers:

```sh
python python/tokenizer.py encode --model /path/to/llama-1b --input prompts.json --output requests.json
./build/inference --model /path/to/llama-1b --input requests.json --output fixed.jsonl --policy fixed --batch-size 16 --warmup --preset optimized
./build/inference --model /path/to/llama-1b --input requests.json --output continuous.jsonl --policy continuous --batch-size 16 --warmup --preset optimized
python python/tokenizer.py decode --model /path/to/llama-1b --input continuous.jsonl --output answers.jsonl
```

Each request needs a unique nonnegative ID, 1–512 prompt tokens, and a positive output limit. Prompt and output together must fit 2,048 tokens. Generation stops at EOS or the limit. Results are written when a request finishes, with aggregate timings in `<output>.summary.json`. Use new output filenames for each run. Use the [comparison tools](docs/continuous-batching.md#comparing-the-policies) for repeated measurements.

Python converts text to token IDs and back. The C++/CUDA executable performs inference without a Python runtime dependency.

## Code and tests

The input thread submits requests to a bounded queue. The scheduler in `engine/runtime.cpp` admits requests and calls the GPU engine through `engine/executor.h`. `engine/engine.cu` owns weights, buffers, and the fixed 1 GiB KV cache. `engine/kernels.cu`, `engine/gemm.cu`, and cuBLAS carry out the transformer operations.

CPU tests run without a GPU:

```sh
cmake -S . -B build-cpu -DBUILD_GPU=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

On Windows with MSYS2, use the `MinGW Makefiles` generator and `mingw32-make`. See [testing](docs/validation.md) for model comparisons and sanitizers.

## Project details

- [Scheduler](docs/continuous-batching.md), [GPU optimizations](docs/engine-variants.md), and [KV-cache layout](docs/cache-capacity.md)
- [Vista workspace](docs/vista-shared-workspace.md) and [profiling](docs/profiling.md)
- [Proposal](continuous-batching-project-proposal.pdf), [report and slides](report/README.md)

Andrew Yin owns scheduling and integration. Aaron Cheng owns normalization, RoPE, residual, and activation kernels. Tu Duong owns attention and the KV cache. Syed Rayaan Hasan owns projections, output selection, and model validation.

The inference code adapts Tiny-vLLM. [Third-party sources](THIRD_PARTY.md) lists libraries and licenses, and [AI disclosure](AI_LOG.md) records assistance.
