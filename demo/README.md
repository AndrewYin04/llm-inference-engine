# Inference Observatory

A presentation dashboard for the engine's recorded runs: the GH200 benchmark suite (fixed versus continuous batching, the optimization ladder, an offered-load sweep, attention kernel timings), the same ladder on a GTX 1650 Ti, Tu's attention fixture on the GH200 with both kernels, Rayaan's November 10 midpoint run, and Tu's November 10 attention/cache checks. It runs entirely in the browser. No model download, CUDA build, Python packages, or GPU reservation is needed to present it.

## Open the demo

Open `demo/dist/index.html` in a modern browser. All assets and recorded data are included, so this also works offline. Alternatively, from the repository root:

```sh
python3 -m http.server 8765 --directory demo/dist
```

Then open **http://localhost:8765**. Use your laptop for the presentation; this version does not need a Vista tunnel. The static dashboard makes no inference API calls.

## A walkthrough

1. **Execution replay (GH200):** The page opens at the moment the continuous run finishes while fixed batching is still running. Both policies run the same 64 requests on 16 slots and share one time axis. In the fixed lanes, slots empty out as short requests finish and stay empty until the whole group is done; in the continuous lanes a freed slot takes the next request. The metric row gives continuous ÷ fixed for throughput, p95 latency, decode steps and slot occupancy. **Original kernels / Optimized engine** switches the engine. **Replay runs** plays both from zero.
2. **Offered load:** Below the lanes, the sweep with Poisson arrivals shows the same comparison when requests do not all arrive at once.
3. **Optimization ladder:** One bar per configuration. Switch between **GH200** and **GTX 1650 Ti**: the highlighted GEMM rows show cuBLASLt winning on GH200 and the custom weight-streaming GEMM winning on Turing.
4. **Attention lab:** Opens on the GH200 fixture run (job 1177696): the six cases with the original and fast kernels side by side, 12/12 kernel-case runs passed with 0 cache mismatches; at 2,047 tokens the fast kernel takes 40.5 µs against 1,678.7 µs. **Midpoint record** switches to the November 10 run, which timed the original kernel only. Below, the suite's kernel benchmark covers more row and context combinations.
5. **Batching sandbox:** Steps through the admission policies on a toy clock. **Midpoint recording** in the replay view keeps the November 10 eight-request run; its **Compare scheduling policies** button opens the sandbox at the idle-slot moment.

Keyboard shortcuts: **1–5** switch views, **Space** plays/pauses, and **Right arrow** advances one event or iteration. Shortcuts yield to focused controls. The expand button requests full screen when available.

## What is measured, and what is illustrated?

| View | Source | Meaning |
| --- | --- | --- |
| Execution replay (GH200) | `results/<run>/bench/runs/ladder-<config>-r<n>.jsonl` and `.summary.json` | Recorded per-request admission, first-token and finish times for `fixed-naive`, `continuous-naive`, `fixed-optimized`, and `preset-optimized` (or `+cuda-graphs` in older runs). Each is the median-throughput repeat. Times rounded to 0.01 ms. Slot lanes are **reconstructed**: the engine does not log slot numbers, so a request takes the lowest free slot at admission and frees it at finish. |
| Offered load | `results/<run>/bench/summary.json` `tables.load` | Poisson arrivals at fractions of the optimized engine's capacity, fixed vs continuous, one run each. |
| Optimization ladder | `tables.ladder` of the GH200 and GTX 1650 Ti suite summaries | Median of three repeats per configuration on the same 64-request workload. |
| Kernel benchmark | `results/<run>/kernel-bench.json` `attention` | Naive vs fast attention kernel, CUDA-event timings of isolated calls. |
| Midpoint replay | Rayaan’s `vista-fixed-batch-demo-20261110` timing CSV and printed summary | Eight requests, four slots, 544 output tokens in 1,050.31 ms. The terminal table provides request timings rounded to 0.01 ms. |
| Generated responses | Rayaan’s `vista-midpoint-text-demo-20261110` transcript | Eight different prompts and 466 output tokens. The transcript supplies text and finish reasons. |
| Attention lab (GH200 fixture) | `docs/validation-results/vista-gh200-20261128/attention-fixture-1177696/attention-fixture-{naive,fast}.json` | Tu’s model-free fixture, both kernels on the same six cases: cache-isolation check, CPU-reference error, CUDA-event means. Job 1177696, commit dea3e73; stages env, build, contracts (no sanitizer stage). |
| Attention lab (midpoint record) | `docs/checkpoint-evidence/attention-20261110-142939/` | Tu’s November 10 checks of the original kernel, CUDA-event means, and memcheck evidence from the fixed-cache branch. |
| Batching sandbox | Deterministic browser simulator | One token per occupied slot per iteration. All requests arrive together. The simulator omits prefill and hardware costs. |

In the midpoint run, requests 1 and 3 both finish by 82.79 ms. The first fixed group finishes at 550.77 ms and the next starts at 550.78 ms. The two freed slots are visible for about 468 ms while the next group waits. The dashboard shows logical request occupancy reconstructed from rounded timings. The measured continuous-batching comparison is the GH200 replay above.

## Data and updates

The committed `dist/data.js` and `dist/replay-bundle.json` (schema version 2) include all data for offline use. The builder pins Rayaan’s evidence commit `a969277` for the midpoint run and reads the suite results from the paths you give it. The `results/` folders are not committed; the run archives are, under `docs/validation-results/vista-gh200-20261128/archive/` (its README explains reassembly), and the evidence cards link there. The current bundle was built with:

```sh
git fetch origin
py -3 demo/build_data.py --gh200 results/vista-1177672 \
  --kernel-bench results/vista-1176854/kernel-bench.json \
  --turing docs/validation-results/msi-gtx1650ti-20261128b/suite/bench/summary.json
```

`--fixture DIR` defaults to `docs/validation-results/vista-gh200-20261128/attention-fixture-1177696` when that folder exists (pass `--fixture ""` to leave it out); the builder takes the job from the folder name and the commit from the run table in the parent README. `--kernel-bench` defaults to `<gh200 dir>/kernel-bench.json`; run 1177672 has none, so the kernel table comes from run 1176854. Without `--gh200` the builder writes only the midpoint and attention sections, and the page falls back to the midpoint replay. The builder records each run's folder, Slurm job, device, and the commit and tree state from `env.log`.

**Download replay data** exports the current bundle. **Open replay bundle** also accepts schema-1 bundles (the midpoint bundle and the earlier two-request bundle, with its answer text and token IDs).

To add a genuinely live backend later, record explicit request admission, prefill completion, token emission, and release events in the engine, then serve those events through a local adapter. Keep actual event timestamps and the existing recorded fallback. No production engine changes are required for this first demo.

## Checks and files

```sh
node --test demo/tests/core.test.cjs
node --check demo/dist/app.js
py -3 demo/tests/test_bundle.py
```

- `dist/index.html`, `styles.css`, `app.js`: dependency-free dashboard.
- `dist/core.js`: phase and slot reconstruction, fixed/continuous ratios, bundle validation, and the deterministic admission simulator.
- `build_data.py`: small committed evidence files to browser bundle.
- `tests/`: replay boundaries, slot reconstruction (no overlap, lowest free slot, capacity), request conservation, equal-workload behavior, invalid input, and bundle agreement with the suite files (skipped when `results/<run>` is absent).
- `.openai/hosting.json`: private Sites identity and static output declaration; contains no credential.

The schema-2 page was checked in headless Chrome from disk: all five views render, the attention lab switches between the GH200 fixture and the midpoint record, the engine and GPU toggles, event stepping, playback and the 1–5 shortcuts run without script errors. Earlier Chrome verification of the midpoint version covered opening the page directly from disk, timed playback, reset, event stepping, switching all four views, changing the selected attention case, and stepping the batching illustration. A desktop screenshot was inspected. Hosted publication was blocked by sandbox DNS restrictions; the local version works independently. Logic and artifact checks are recorded in `AI_LOG.md`. Import/export, full screen, and narrow-screen layout still deserve a rehearsal before presentation.

## Interpreting the first prefill

The first recorded prefill call in the scheduling run spans 47.63 ms and the second spans 2.49 ms. These are host wall-clock intervals reconstructed from the rounded prefill start and first-token times. The first call is marked “unwarmed” because the run did not control warmup. A future steady-state comparison needs in-process warmup, repeated measurements, and a profiler trace to attribute first-use costs.

Use **Timeline scale → Zoom: Request 2 prefill** to inspect the second request’s short prefill. The axis shows a cropped window from five milliseconds before admission to five milliseconds after first-token completion. All request lanes use the same linear scale, bars are clipped at the viewport edges, and hover text retains full interval boundaries. The playback clock and scrubber continue to cover the whole run; **Full run** restores the overview.

The architecture panel shows the engine’s decoder-only forward pass, then explains how prefill and decode use the KV cache. The supplied image of Figure 1 from [Attention Is All You Need](https://arxiv.org/abs/1706.03762) is available under **Compare with the original Transformer** for context.
