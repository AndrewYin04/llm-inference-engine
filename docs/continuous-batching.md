# Scheduler and continuous batching

The runner in `engine/runtime.cpp` implements both policies the proposal compares,
over the same executor and the same GPU math:

- **Fixed batching** (`--policy fixed`, the default) admits a group of up to
  `--batch-size` requests and admits nothing else until every member finishes.
- **Continuous batching** (`--policy continuous`) admits a waiting request into a
  slot as soon as the slot's previous request finishes, between two decode steps.

Both policies share one loop. Each iteration admits requests, runs one
`decode_step` over every active request, and retires the requests that reached EOS
or their output limit. The policies differ only in when admission may happen. A
retired request's slot is released before its result is reported, so the next
admission can reuse it.

## Execution flow

```text
input thread                      scheduler (engine-owning thread)
------------                      --------------------------------
parse requests.json               loop:
for each request:                   admit:  fixed      -> only when no request is active
  sleep until arrival_ms                    continuous -> while a slot is free and a
  push to BoundedQueue(16) ------->                       request is already queued
close queue                                 each admission = prefill(id, prompt)
                                    decode_step(all active ids, their last tokens)
                                    retire finished requests: release(id), report result
```

- The input thread plays the clients. It submits each request at its `arrival_ms`
  offset from the run start. Without `arrival_ms`, every request arrives at 0.
- Continuous admission never blocks while requests are active; it uses
  `BoundedQueue::try_pop`. With nothing active it blocks in `pop` until a request
  arrives or the input ends.
- Fixed admission blocks for the first request of a group. It then waits for the
  group to fill, or, with `--batch-timeout-ms T`, at most `T` ms (`pop_until`). With
  timed arrivals, `T = 0` starts a group from whatever is already waiting.
- Latency is measured from each request's arrival time, not from when the queue
  delivered it. Queue backpressure therefore counts as waiting time.

## Engine changes that serve the scheduler

- **GPU token selection.** The runner needs only the greedy token. With
  `EngineOptions::return_logits = false` (what `inference` uses), a block-per-row
  argmax kernel picks each row's first maximum, the tie rule `std::max_element`
  uses, and returns a negative ID for a nonfinite row. Each step copies one `int`
  per row to the CPU instead of 128,256 BF16 logits (4 MB at batch 16). The
  contract and reference tools keep the logits path.
- **One packed upload per step.** Token IDs, cache slots, and positions go into one
  pinned host buffer and one `cudaMemcpyAsync`, replacing three synchronous copies.
- **CUDA graph replay** (`--cuda-graphs`). The first decode step at each batch size
  captures the whole step on the engine's stream: index upload, all layers, argmax,
  and the copy of the selected tokens. Later steps of that size replay the graph.
  At most 16 graphs exist. cuBLAS gets a fixed 32 MiB workspace because it may not
  allocate during capture. Prefill always launches directly, since its row count
  varies per prompt.
- **In-process warm-up** (`--warmup`). Before the timed run, the engine runs one
  prefill at each of the lengths 4, 64, 256, and 512 and one decode step at every
  batch size, which also captures every graph. Model loading and warm-up are
  reported separately and are not part of `elapsed_ms`.
- **RoPE factor from `config.json`.** The loader reads `rope_scaling.factor`
  instead of requiring 8, and the kernel uses it. Every public copy of the
  checkpoint checked on November 27 declares 32, while the team's Vista config
  declared 8. Reading the value makes the engine match whichever config the
  Hugging Face reference also reads.
- **No compute-capability minimum.** The engine no longer refuses GPUs below
  compute capability 8.0. BF16 storage and conversion work on older GPUs, and
  cuBLAS runs BF16 GEMMs with FP32 accumulation on Turing (sm_75). The arithmetic
  is slower there because Turing tensor cores do not support BF16.

## Options

```sh
./build/inference --model DIR --input requests.json --output results.jsonl \
  --policy continuous --batch-size 16 --warmup --cuda-graphs [--ignore-eos] \
  [--batch-timeout-ms MS]
```

| Option | Meaning |
| --- | --- |
| `--policy fixed\|continuous` | Admission policy; default `fixed` |
| `--batch-size N` | Fixed: group size. Continuous: maximum active requests. 1 to 16, default 16 |
| `--batch-timeout-ms MS` | Fixed only: longest wait to fill a group after its first request |
| `--ignore-eos` | Stop only at `max_new_tokens`, so both policies generate identical counts |
| `--warmup` | Run first-use GPU work before the timed run |
| `--cuda-graphs` | Replay decode steps from captured CUDA graphs |

Request records may add `"arrival_ms"`, which must be nondecreasing through the file.

Each result line adds `arrival_ms`, `admitted_at_ms`, and `finished_at_ms`, all
offsets from the run start, for timelines. `queue_ms`, `ttft_ms`, and `total_ms`
are measured from arrival. The summary adds:

| Field | Meaning |
| --- | --- |
| `total_ms`, `ttft_ms`, `queue_ms` | Mean, p50, p95, p99, and max over requests |
| `decode_steps` | Number of `decode_step` calls |
| `mean_decode_batch` | Mean number of requests per decode step |
| `slot_occupancy` | `mean_decode_batch / batch_size`: the fraction of slots doing useful work |
| `executor_busy_fraction` | Time inside `prefill` and `decode_step`, divided by `elapsed_ms` |
| `executor_idle_ms` | Elapsed time outside the executor: waiting for arrivals plus CPU overhead |

## Why continuous batching produces more tokens per second

A decode step reads all 2.47 GB of weights whether it advances one request or
sixteen. Its cost therefore depends far more on the number of steps than on the
batch size. Under fixed batching, a group runs for as many steps as its longest
member needs, and a slot whose request has finished does no work for the rest of
the group. Continuous batching refills that slot. The same tokens then take fewer
steps at a larger mean batch. `tests/runtime_test.cpp` checks the step counts of a small case:
seven requests on four slots need 14 decode steps under fixed batching and
8 under continuous batching for the same 26 tokens.

Continuous batching has a cost. Each admission runs a prefill between two decode
steps, and every active request waits for it. Prefill remains serial, one prompt
per call.

## Comparing the policies

`python/compare_schedulers.py` (standard library only) generates a seeded
mixed-length workload and runs both policies in alternating fresh processes, each
with `--warmup`. It reports medians and the proposal's two targets: at least 1.25x
the fixed policy's output tokens per second, with p95 latency at most 1.25x the
fixed policy's.

```sh
python python/compare_schedulers.py --model /path/to/llama-1b --engine ./build/inference \
  --output results/compare-$(date +%Y%m%d-%H%M%S) --requests 64 --repeats 3 --cuda-graphs
# Timed arrivals: add --arrival-rate 0.8 (Poisson, requests per second)
```

The workload mixes prompt lengths of 16 to 64 and 128 to 384 tokens. Output limits
fall into three bands: 50% between 8 and 64 tokens, 35% between 64 and 128, and 15%
between 128 and 256. EOS is ignored by default, so both policies generate the same
tokens. Token content then has no effect on timing, and prompts are synthetic token
IDs. Add `--stop-at-eos` to stop at EOS instead. The output directory holds the
requests, every run's results and log, `summary.json`, `report.md`, and
`timeline.svg`, which draws each request's waiting and active intervals.
