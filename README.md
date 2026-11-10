# ECE379K LLM scheduling project

This project studies how CPU request scheduling affects GPU transformer inference. The main question is whether continuous batching can increase throughput while keeping request latency close to a fixed-batch baseline.

Fixed batching admits a group of requests and waits for the whole group to finish before admitting another. Continuous batching fills available slots as individual requests finish.

## Design

The CPU runtime processes fixed batches through the executor interface. The CUDA library supplies embedding, RMS normalization, rotary position encoding, residual addition, gated activation, KV-cache writes, and causal attention for the Llama 3.2 1B dimensions.

The GPU operations use BF16 tensors and fixed cache slots. The library exposes the operations separately so model execution can combine them with matrix projections.

## GPU build

Requirements: CMake 3.24 or newer, a C++20 compiler, and CUDA 12 or newer. The default GPU target is `sm_90` for Vista's Hopper GPU. Build on Vista because its Grace CPU uses Arm. Use a Vista GPU allocation, such as `gh-dev`, for GPU commands; see the [Vista guide](https://docs.tacc.utexas.edu/hpc/vista/) for access and job setup.

```sh
module load gcc cuda
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build --parallel
```

For development on an A100, configure with `-DCMAKE_CUDA_ARCHITECTURES=80` instead. Vista is the target for final measurements.

## CPU tests

The runtime test uses a fake executor to check queued input, fixed batches, token limits, EOS, and cleanup after an executor error. It does not need CUDA or model weights.

```sh
cmake -S . -B build-cpu -DBUILD_GPU=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

On Windows with MSYS2, use the `MinGW Makefiles` generator and `mingw32-make`.

The [project proposal](continuous-batching-project-proposal.pdf) describes the research goals. The CUDA code adapts Tiny-vLLM; [third-party sources](THIRD_PARTY.md) records attribution, and [AI disclosure](AI_LOG.md) records assistance.
