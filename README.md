# ECE379K LLM scheduling project

This project studies how CPU request scheduling affects GPU transformer inference. The main question is whether continuous batching can increase throughput while keeping request latency close to a fixed-batch baseline.

Fixed batching admits a group of requests and waits for the whole group to finish before admitting another. Continuous batching fills available slots as individual requests finish.

## Design

The C++20/CUDA engine loads the BF16 Llama 3.2 1B Instruct checkpoint and uses cuBLAS for matrix projections. It implements `prefill`, `decode_step`, and `release` for the runtime's executor interface.

Model weights stay in GPU memory. A fixed key/value cache reserves 1 GiB for up to 16 active requests with 2,048 tokens each. The engine supports prompts of up to 512 tokens and returns greedy token choices and logits.

## GPU build

Requirements: CMake 3.24 or newer, a C++20 compiler, and CUDA 12 or newer. The default GPU target is `sm_90` for Vista's Hopper GPU. Build on Vista because its Grace CPU uses Arm. Use a Vista GPU allocation, such as `gh-dev`, for GPU commands; see the [Vista guide](https://docs.tacc.utexas.edu/hpc/vista/) for access and job setup.

```sh
module load gcc cuda
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build --parallel
```

For development on an A100, configure with `-DCMAKE_CUDA_ARCHITECTURES=80` instead. Vista is the target for final measurements.

## Engine check

Keep model weights outside the repository. Use the selected Llama 3.2 1B Instruct BF16 checkpoint with `config.json`, `generation_config.json`, and `model.safetensors` in the model directory.

```sh
./build/engine_contract --model /path/to/llama-1b --contracts
```

This smoke check compares isolated and batched requests, reordered IDs, reused cache slots, and the 16-request capacity. It requires a CUDA GPU and model weights. CPU tests do not establish GPU correctness.

## CPU tests

The runtime test uses a fake executor to check queued input, fixed batches, token limits, EOS, and cleanup after an executor error. It does not need CUDA or model weights.

```sh
cmake -S . -B build-cpu -DBUILD_GPU=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

On Windows with MSYS2, use the `MinGW Makefiles` generator and `mingw32-make`.

The [project proposal](continuous-batching-project-proposal.pdf) describes the research goals. The CUDA code adapts Tiny-vLLM; [third-party sources](THIRD_PARTY.md) records attribution, and [AI disclosure](AI_LOG.md) records assistance.
