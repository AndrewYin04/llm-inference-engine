# ECE379K LLM scheduling project

This project studies how CPU request scheduling affects GPU transformer inference. The main question is whether continuous batching can increase throughput while keeping request latency close to a fixed-batch baseline.

Fixed batching admits a group of requests and waits for the whole group to finish before admitting another. Continuous batching fills available slots as individual requests finish. Comparing the two policies with the same model and GPU separates scheduler effects from model computation.

The project target is at least 25% higher throughput with p95 request latency no more than 25% above the baseline, using workloads with at least 16 requests. These are evaluation targets, not measured results.

## Design

- **CPU scheduling:** read requests on one CPU thread, queue them for the GPU runner, manage batches and token limits, and report completed responses
- **GPU inference:** keep model weights and a fixed key/value cache with one slot per active request in GPU memory, process prompts, and generate tokens through the transformer layers
- **Text tools:** use the model's tokenizer to convert text to token IDs and generated IDs back to text
- **Evaluation:** compare isolated and batched engine outputs and measure throughput, time to first token, and request latency

The scheduler uses three executor operations: `prefill` processes a prompt and returns its first generated token, `decode_step` advances a batch by one token per request, and `release` frees a request's cache. This boundary lets scheduling policies share the same inference code. The cache reserves 1 GiB for up to 16 active requests of 2,048 tokens each.

The implementation uses C++20 and CUDA with cuBLAS for matrix projections. The selected model is BF16 Llama 3.2 1B Instruct, targeting one Vista GH200 GPU node at TACC. Python supplies text tools; the C++/CUDA executable accepts token IDs and has no Python runtime dependency.

## Build and run

Requirements: CMake 3.24 or newer, a C++20 compiler, and CUDA 12 or newer. The default GPU target is `sm_90` for Vista's Hopper GPU. Build on Vista because its Grace CPU uses Arm. Run the GPU commands below in a Vista GPU allocation, such as `gh-dev`; see the [Vista guide](https://docs.tacc.utexas.edu/hpc/vista/) for access and job setup.

```sh
module load gcc cuda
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

The program writes completed requests to `results.jsonl` and aggregate timings to `results.jsonl.summary.json`. Model loading is measured separately from request processing. The input thread reads the request file and converts its records while the GPU runner consumes fixed batches. Request times start when the runner starts, so they include waiting for input and earlier batches. A later invalid request can leave earlier completed results in the output; failed runs exit with an error and do not write a completed summary.

## Tests and sources

Tests exercise public request behavior and numerical outputs. CPU tests can run without CUDA:

```sh
cmake -S . -B build-cpu -DBUILD_GPU=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

On Windows with MSYS2, use the `MinGW Makefiles` generator and `mingw32-make`.

The GPU smoke check compares isolated and batched requests, reordered IDs, reused cache slots, and the 16-request capacity:

```sh
./build/engine_contract --model /path/to/llama-1b --contracts
```

The CPU tests cover runtime behavior and tokenizer input/output. CPU tests do not establish GPU correctness.

The [project proposal](continuous-batching-project-proposal.pdf) describes the research goals. The inference code adapts Tiny-vLLM; [third-party sources](THIRD_PARTY.md) records attribution, and [AI disclosure](AI_LOG.md) records assistance.
