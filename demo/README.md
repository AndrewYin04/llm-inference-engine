# Inference Observatory

A presentation dashboard built around Rayaan's committed Vista generation run and Tu's committed attention/cache measurements. It runs entirely in the browser. No model download, CUDA build, Python packages, or GPU reservation is needed to present it.

## Open the demo

Open `demo/dist/index.html` in a modern browser. All assets and recorded data are included, so this also works offline. Alternatively, from the repository root:

```sh
python3 -m http.server 8765 --directory demo/dist
```

Then open **http://localhost:8765**. Use your laptop for the presentation; this version does not need a Vista tunnel. The static dashboard makes no inference API calls.

## A three-minute walkthrough

1. **Execution replay:** The page opens at 316.8 ms. Requests 1 and 3 have completed, leaving slots 1 and 3 free while requests 5–8 wait. Point out the hatched intervals and the 2 / 4 occupancy. **Replay run** starts from the beginning. **Show idle slots** returns to this snapshot.
2. **Batching sandbox:** Click **Compare scheduling policies**. The comparison opens just after the short requests finish, using the recorded output lengths as token budgets. The continuous scheduler admits Requests 5 and 6 while the fixed scheduler leaves the slots free. Iterations illustrate admission policy and omit prefill and hardware costs.
3. **Generated responses:** Expand an answer below the replay. The answers are from a separate four-slot run with eight varied prompts.
4. **Attention lab:** Show the six passing cases, cache-isolation checks, and clean memcheck. Select `ragged-4` to see requests occupying noncontiguous cache slots.

Keyboard shortcuts: **1–4** switch views, **Space** plays/pauses, and **Right arrow** advances. Shortcuts yield to focused controls. The expand button requests full screen when available.

## What is measured, and what is illustrated?

| View | Source | Meaning |
| --- | --- | --- |
| Execution replay | Rayaan’s `vista-fixed-batch-demo-20261110` timing CSV and printed summary | Eight requests, four slots, 544 output tokens in 1,050.31 ms. The terminal table provides request timings rounded to 0.01 ms. |
| Generated responses | Rayaan’s `vista-midpoint-text-demo-20261110` transcript | Eight different prompts and 466 output tokens. The transcript supplies text and finish reasons. |
| Attention lab | `docs/checkpoint-evidence/attention-20261110-142939/` | Tu’s component checks, CUDA-event means, and memcheck evidence from the fixed-cache branch. |
| Batching sandbox | Deterministic browser simulator | One token per occupied slot per iteration. All requests arrive together. The simulator omits prefill and hardware costs. |

Requests 1 and 3 both finish by 82.79 ms. The first fixed group finishes at 550.77 ms and the next starts at 550.78 ms. The two freed slots are visible for about 468 ms while the next group waits. The dashboard shows logical request occupancy reconstructed from rounded timings. GPU utilization and the performance benefit of continuous batching require separate measurements.

## Data and updates

The committed `dist/data.js` and `dist/replay-bundle.json` include all data for offline use. The builder pins Rayaan’s evidence commit `a969277` by default and reads the scheduling timings and text transcript independently.

```sh
git fetch origin
python3 demo/build_data.py
```

**Download replay data** exports the current bundle. **Open replay bundle** also accepts the earlier two-request bundle, including its answer text and token IDs.

To add a genuinely live backend later, record explicit request admission, prefill completion, token emission, and release events in the engine, then serve those events through a local adapter. Keep actual event timestamps and the existing recorded fallback. No production engine changes are required for this first demo.

## Checks and files

```sh
node --test demo/tests/core.test.cjs
node --check demo/dist/app.js
python3 demo/tests/test_bundle.py
```

- `dist/index.html`, `styles.css`, `app.js`: dependency-free dashboard.
- `dist/core.js`: phase reconstruction, validation, and deterministic admission simulator.
- `build_data.py`: small committed evidence files to browser bundle.
- `tests/`: replay boundaries, request conservation, equal-workload behavior, invalid input, artifact consistency.
- `.openai/hosting.json`: private Sites identity and static output declaration; contains no credential.

Chrome verification covered opening the page directly from disk, timed playback, reset, event stepping, switching all four views, changing the selected attention case, and stepping the batching illustration. A desktop screenshot was inspected. Hosted publication was blocked by sandbox DNS restrictions; the local version works independently. Logic and artifact checks are recorded in `AI_LOG.md`. Import/export, full screen, and narrow-screen layout still deserve a rehearsal before presentation.

## Interpreting the first prefill

The first recorded prefill call in the scheduling run spans 47.63 ms and the second spans 2.49 ms. These are host wall-clock intervals reconstructed from the rounded prefill start and first-token times. The first call is marked “unwarmed” because the run did not control warmup. A future steady-state comparison needs in-process warmup, repeated measurements, and a profiler trace to attribute first-use costs.

Use **Timeline scale → Zoom: Request 2 prefill** to inspect the second request’s short prefill. The axis shows a cropped window from five milliseconds before admission to five milliseconds after first-token completion. All request lanes use the same linear scale, bars are clipped at the viewport edges, and hover text retains full interval boundaries. The playback clock and scrubber continue to cover the whole run; **Full run** restores the overview.

The architecture panel shows the engine’s decoder-only forward pass, then explains how prefill and decode use the KV cache. The supplied image of Figure 1 from [Attention Is All You Need](https://arxiv.org/abs/1706.03762) is available under **Compare with the original Transformer** for context.
