# LLM scheduling demo

The demo compares recorded fixed and continuous batching runs and shows the GPU optimization results. It runs offline in a browser using the included data. It does not connect to the inference engine or require a GPU.

## Open

Open `demo/dist/index.html` in a browser, or run this from the repository root:

```sh
python3 -m http.server 8765 --directory demo/dist
```

Then open [localhost:8765](http://localhost:8765).

## Presentation walkthrough

1. **Scheduling.** Start with the original kernels. The replay opens when continuous batching has finished but fixed batching is still running. Both runs use the same 64 requests and 16 slots. Point out the idle slots, then use **Replay runs** to start both from zero.
2. **Optimized results.** Switch to **Optimized engine** to compare the policies with the optimized kernels. Open **Optimizations** to show throughput as each change is added. The GPU selector compares the GH200 and GTX 1650 Ti runs.
3. **Attention.** Show the original and fast kernels on the same six test cases. All 12 kernel-case runs passed with zero cache mismatches. At 2,047 context tokens, the fast kernel took 40.5 microseconds and the original took 1,678.7 microseconds.

The offered-load table below Scheduling covers arrivals spread over time. The **Batching simulator** illustrates slot refills. **Sources** links each result to its run records. The midpoint recordings and generated responses are also available for questions.

**1–5** switch views. **Space** plays or pauses, and **Right arrow** advances one event or iteration. Shortcuts yield to focused controls. The expand button requests full screen when supported.

## Measurements and limits

| View | What it shows |
| --- | --- |
| Scheduling | Per-request admission, first-token and finish times. Each replay uses the repeat with median throughput. Times are rounded to 0.01 ms. Slot numbers were not logged, so lanes are reconstructed by assigning the lowest free slot at admission and releasing it at completion. Decode spans include waits between steps. |
| Offered load | Fixed and continuous batching with Poisson arrivals, one run per load and policy. |
| Optimizations | Median throughput from three repeats per configuration on the same 64-request workload. The final rows are controls. Source revisions and working-tree status are shown for each GPU. |
| Attention | Isolated CUDA-event timings and comparisons against a CPU reference. The GH200 fixture covers six cases for both kernels. Its run includes build and contract checks, but no sanitizer stage. The November 10 record covers the original kernel and includes memcheck results. |
| Kernel benchmark | Original and fast attention over additional query-row and context sizes. These are isolated kernel timings, not whole-engine speedups. |
| Midpoint replay | Rayaan's November 10 fixed-batch run: eight requests, four slots, 544 output tokens in 1,050.31 ms. This was one run without controlled warmup. |
| Generated responses | Rayaan's separate eight-prompt transcript with 466 output tokens. These answers do not belong to the timed midpoint workload. |
| Batching simulator | One token per occupied slot per iteration. All requests arrive together. Prefill and hardware costs are omitted. |

The midpoint replay's first prefill took 47.63 ms and its second took 2.49 ms. These are host wall-clock intervals reconstructed from rounded timestamps. The first call is marked unwarmed. **Timeline scale → Zoom: Request 2 prefill** shows the second call with five milliseconds of context on each side. Hover values retain the full timestamps.

The architecture panel shows Llama's decoder-only forward pass, prefill and decode. It also includes the supplied figure from [Attention Is All You Need](https://arxiv.org/abs/1706.03762) for comparison with the original Transformer.

## Source records

- GH200 suite and kernel benchmark: [`vista-gh200-20261128`](../docs/validation-results/vista-gh200-20261128/). The archive README explains how to reassemble the split files.
- GH200 attention fixture: [`attention-fixture-1177696`](../docs/validation-results/vista-gh200-20261128/attention-fixture-1177696/), job 1177696 at commit `18ca81c`, from Tu's tests.
- GTX 1650 Ti suite: [`msi-gtx1650ti-20261128b`](../docs/validation-results/msi-gtx1650ti-20261128b/).
- Midpoint timings and answers: Rayaan's [`vista-fixed-batch-demo-20261110`](../docs/validation-results/vista-fixed-batch-demo-20261110/) and [`vista-midpoint-text-demo-20261110`](../docs/validation-results/vista-midpoint-text-demo-20261110/).
- Original attention checks: Tu's [`attention-20261110-142939`](../docs/checkpoint-evidence/attention-20261110-142939/).

## Update the data

`dist/data.js` and `dist/replay-bundle.json` contain the offline data in schema version 2. `build_data.py` reads the suite files and pins commit `a969277` for the midpoint timing record. Extract the archived run folders before rebuilding the current bundle:

```sh
python3 demo/build_data.py --gh200 results/vista-1177672 \
  --kernel-bench results/vista-1176854/kernel-bench.json \
  --turing docs/validation-results/msi-gtx1650ti-20261128b/suite/bench/summary.json
```

`--fixture DIR` selects the attention fixture. It defaults to `docs/validation-results/vista-gh200-20261128/attention-fixture-1177696` when present; pass `--fixture ""` to omit it. `--kernel-bench` otherwise defaults to `<run>/kernel-bench.json`. Run 1177672 has no such file, so the command above uses run 1176854. Without `--gh200`, the page falls back to the midpoint replay. The builder records each run's hardware, source revision and working-tree status.

**Download replay data** exports the loaded bundle. **Open replay bundle** accepts schema versions 1 and 2, including the older midpoint and two-request recordings.

## Checks

```sh
node --test demo/tests/core.test.cjs
node --check demo/dist/app.js
python3 demo/tests/test_bundle.py
```

The checks cover replay timing, slot capacity, request and token counts, invalid inputs, and agreement with source records. Checks that need extracted `results/` files are skipped when those files are absent. Browser checks are recorded in `AI_LOG.md`. Import/export, full screen and narrow-screen layout still need a presentation rehearsal.
