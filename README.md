# ECE379K LLM scheduling project

This project studies how CPU request scheduling affects GPU transformer inference. The main question is whether continuous batching can increase throughput while keeping request latency close to a fixed-batch baseline.

Fixed batching admits a group of requests and waits for the whole group to finish before admitting another. Continuous batching fills available slots as individual requests finish.

## Runtime

The C++20 runtime consumes requests from a bounded queue and processes fixed groups. Each request has prompt token IDs and an output-token limit. Completed requests report their output tokens, stop reason, and timing.

The executor interface has three operations: `prefill` processes a prompt and returns its first generated token, `decode_step` advances a batch by one token per request, and `release` frees a request's state. The runtime accepts any implementation of that interface.

## CPU tests

The runtime test uses a fake executor to check queued input, fixed batches, token limits, EOS, and cleanup after an executor error. It does not need CUDA or model weights.

```sh
cmake -S . -B build-cpu
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

On Windows with MSYS2, use the `MinGW Makefiles` generator and `mingw32-make`.

The [project proposal](continuous-batching-project-proposal.pdf) describes the research goals. [Third-party sources](THIRD_PARTY.md) records the upstream reference, and [AI disclosure](AI_LOG.md) records assistance.
