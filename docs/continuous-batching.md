# Scheduler and continuous batching

Both policies use the same GPU engine. **Fixed batching** admits a group and waits until every request in it finishes. **Continuous batching** fills free slots between decode steps.

The input thread submits requests to a bounded queue at their `arrival_ms`. The main thread owns the engine, admits requests, runs decode steps, and releases finished slots.

## Request flow

```text
input thread                    scheduler and GPU engine
------------                    ------------------------
parse requests.json             admit waiting requests
wait until arrival_ms           prefill newly admitted prompts
push to BoundedQueue(16) ------> decode one token per active request
close queue                     release and report finished requests
                                repeat until input and active requests end
```

The scheduler uses the interface in `engine/executor.h`:

- `prefill(id, prompt)` reserves a cache slot, consumes the prompt, and returns the first generated token
- `prefill_batch(ids, prompts)` processes several admitted prompts together
- `decode_step(ids, last_tokens)` consumes one token per selected request and returns the next token in the same ID order
- `release(id)` frees a slot for the next request

The returned token enters the cache when a later decode step consumes it. The [cache guide](cache-capacity.md) explains layout and reuse.

An engine stays on the thread that created it. Request conversion can overlap GPU work, but prefill and decode share one GPU stream. They do not run concurrently.

Continuous admission uses `try_pop` while requests are active. When none are active, it waits for input. Fixed admission waits for the first request, then fills the group up to its size or timeout. With timed arrivals and a zero timeout, it starts from the requests already queued.

## Options

```sh
./build/inference --model DIR --input requests.json --output results.jsonl \
  --policy continuous --batch-size 16 --prefill batched --warmup
```

| Option | Meaning |
| --- | --- |
| `--policy fixed\|continuous` | Admission policy; default `fixed` |
| `--batch-size N` | Fixed group size or maximum continuous requests; 1–16, default 16 |
| `--batch-timeout-ms MS` | Fixed only; maximum wait to fill a group after its first request |
| `--prefill serial\|batched` | One prompt at a time or packs of up to 512 prompt tokens; default `serial` |
| `--ignore-eos` | Generate each request's full `max_new_tokens` budget |
| `--warmup` | Run prefill lengths 4, 64, 256, and 512 and one decode step at each batch size before timing |

`--preset optimized` enables batched prefill and selects the [GPU optimizations](engine-variants.md). Request records may include nondecreasing `arrival_ms` values. Without them, all requests arrive at zero.

## Timings and output

Each completed request is written to JSONL. `arrival_ms`, `admitted_at_ms`, and `finished_at_ms` are offsets from run start. `queue_ms`, `ttft_ms`, and `total_ms` start at arrival and include waiting. `decode_ms` sums the shared decode steps in which the request participates, so it is not exclusive GPU time.

The summary file includes:

| Field | Meaning |
| --- | --- |
| `total_ms`, `ttft_ms`, `queue_ms` | Mean, p50, p95, p99, and maximum request times |
| `decode_steps` | Number of decode calls |
| `mean_decode_batch` | Mean active requests per decode step |
| `slot_occupancy` | `mean_decode_batch / batch_size` |
| `executor_busy_fraction` | Time inside prefill/decode divided by elapsed time |
| `executor_idle_ms` | Waiting and CPU work outside the executor |
| `gpu_prefill`, `gpu_decode` | Calls, rows, and CUDA-event time by phase |
| `host_overhead_ms` | Executor wall time not covered by GPU time |

Model loading and warmup are reported separately. `--op-timing` adds operation times and disables graph replay.

## Why refilling helps

A decode step reads the model weights while advancing the active requests. On the GH200, processing more rows changes the step cost much less than repeating a whole step. Fixed batching leaves slots idle after short requests finish. Continuous batching fills them, allowing the same output budget to finish in fewer steps.

For example, the runtime test's seven requests on four slots need 14 fixed-batch decode steps or eight continuous steps for the same 26 tokens.

Admission also costs time. New prompts must prefill before the next decode step, so existing requests wait. Batched prefill combines admitted prompts into passes, but it still runs sequentially with decode. Chunked prefill is future work.

## Comparing the policies

`python/compare_schedulers.py` generates a seeded mixed-length workload and alternates the policies in fresh processes with in-process warmup. It reports medians and the proposal targets of at least 1.25x throughput with p95 latency at most 1.25x the fixed policy's.

```sh
python python/compare_schedulers.py --model /path/to/llama-1b --engine ./build/inference \
  --output results/compare-$(date +%Y%m%d-%H%M%S) --requests 64 --repeats 3 --cuda-graphs
```

Add `--arrival-rate 0.8` for Poisson arrivals at 0.8 requests/s. The synthetic token prompts mix lengths 16–64 and 128–384. Half the output budgets are 8–64 tokens, 35% are 64–128, and 15% are 128–256.

EOS is ignored by default to hold output counts fixed. Equal counts do not guarantee equal tokens. `--stop-at-eos` enables EOS stopping. The output directory retains requests, per-run results and logs, `summary.json`, `report.md`, and `timeline.svg`.
