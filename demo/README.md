# Inference Observatory

A presentation dashboard built around Rayaan's committed Vista generation run and Tu's committed attention/cache measurements. It runs entirely in the browser. No model download, CUDA build, Python packages, or GPU reservation is needed to present it.

## Open the demo

Open `demo/dist/index.html` in a modern browser. All assets and recorded data are included, so this also works offline. Alternatively, from the repository root:

```sh
python3 -m http.server 8765 --directory demo/dist
```

Then open **http://localhost:8765**. Use your laptop for the presentation; this version does not need a Vista tunnel. The static dashboard makes no inference API calls.

## A three-minute walkthrough

1. **Execution replay:** Start with the completed answers visible. Explain that the BF16 Llama 3.2 1B engine ran two prompts on Vista's GH200. Open **How inference works** if the audience needs a quick architecture refresher. Click **Replay run** at the default 0.05× speed. Watch serial prefill, shared decode activity, the shorter request finishing, and the longer request continuing. Use **Next event** or the time scrubber to explain individual boundaries.
2. **Attention lab:** Show all six passing cases, complete cache-isolation checks, and clean memcheck. Select `ragged-16` to show the 16 noncontiguous cache slots, then inspect the four single-request context lengths. This is Tu's validated component baseline and the starting point for attention optimization.
3. **Batching sandbox:** Start the mixed-length illustration. Point out the idle fixed-group slots while work waits; continuous replacement admits the next request at the following iteration boundary. Switch to uniform output lengths to show a workload where the toy model has no benefit. This explains the mechanism the team plans to implement and measure.
4. **Evidence:** Show the source commits, separate cache layouts, and boundaries around the claims.

Keyboard shortcuts: **1–4** switch views, **Space** plays/pauses, and **Right arrow** advances. Shortcuts yield to focused controls. The expand button requests full screen when available.

## What is measured, and what is illustrated?

| View | Source | Meaning |
| --- | --- | --- |
| Execution replay | Rayaan's `vista-model-20261110` JSON files, originally from `feature/basic-gpu-inference` and preserved on `feature/inference-baseline` | Real text, token IDs, request timings, and run throughput. The timeline and logical lanes are reconstructed from those coarse timings. |
| Attention lab | `docs/checkpoint-evidence/attention-20261110-142939/` | Actual component correctness, CUDA-event means, and memcheck evidence from Tu's fixed-cache branch. |
| Batching sandbox | A deterministic browser simulator | An admission-policy illustration, with one token per active request per iteration. All requests arrive together; prefill and hardware costs are omitted. |

The generation run uses a **paged cache**; the component study uses a **fixed 1 GiB cache**. They are separate experiments. The dashboard neither combines their timing into an end-to-end estimate nor claims a measured optimization or continuous-batching speedup.

The generation log has no per-token timestamps. Answers therefore appear only at measured completion; the UI does not manufacture token streaming. “Decode” includes waiting between decode steps and is not a GPU utilization measurement. The reported 138.3 output tokens/s is one two-request smoke run, without controlled warmup or repeated throughput measurements. Model loading is measured separately from the processing interval. Token totals include the engine's recorded EOS token.

## Data and updates

The committed `dist/data.js` and `dist/replay-bundle.json` make presentation independent of Git remote access. Each bundle records where the evidence is stored, while its tested-source fields retain the original run's source identity. To rebuild from the evidence preserved on the baseline branch:

```sh
git fetch origin
python3 demo/build_data.py --generation-ref origin/feature/inference-baseline
```

For exact reproduction of the current generation snapshot, use its full `generation.evidence_commit` from the bundle instead of the moving branch reference. The attention builder reads the existing local evidence directory and verifies a clean memcheck summary. It does not rerun inference or GPU tests.

**Download replay data** exports the current bundle. **Open replay bundle** reads a compatible JSON bundle locally with size, schema, timing, token, and slot checks. Imported strings are inserted as text, and source links are restricted to HTTPS GitHub URLs. Imported evidence is user-supplied, not independently reverified by the browser. This first presentation layout is tailored to the committed two-request run and fixed-cache component suite; another experiment may need corresponding labels/layout changes.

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

The replay preserves the first prefill call at 269.82 ms and the second at 2.49 ms. These are host wall-clock timings around the entire `executor.prefill` call, including prompt processing and first-token selection. They are not CUDA-event measurements of GPU compute alone. CUDA setup, cuBLAS handle creation, and model loading happen before the request timers (the separate recorded load interval is about 1.50 seconds). Lazy kernel loading or other later first-use costs could affect the first forward pass, but this run does not establish their contribution.

The first prefill bar is hatched and marked “unwarmed,” and a visible note explains the uncertainty. The shading does not estimate an overhead interval. No time is subtracted, relabeled as proven initialization, or replaced with a fabricated steady-state value. NVIDIA's [lazy-loading documentation](https://docs.nvidia.com/cuda/archive/12.1.1/cuda-c-programming-guide/lazy-loading.html) explains why warmup matters; it does not diagnose this run.

For a valid follow-up: warm up the same model and relevant execution shapes in the same process, release warmup request slots, synchronize, and repeat measured requests in both orders. Record host wall time and GPU execution separately, with multiple repetitions. Simply rerunning the executable starts another process and does not establish an in-process warmed baseline. A profiler trace is needed to assign a particular delay to module loading, library work, host work, or GPU kernels. Keep the current recorded replay separate from any future warmed measurement.

Use **Timeline scale → Zoom: Request 2 prefill** to inspect the second request’s short prefill. The axis shows a cropped window from five milliseconds before admission to five milliseconds after first-token completion. Both lanes use the same linear scale, bars are clipped at the viewport edges, and hover text retains full interval boundaries. The playback clock and scrubber continue to cover the whole run; **Full run** restores the overview.

The architecture panel shows the engine’s decoder-only forward pass, then explains how prefill and decode use the KV cache. The supplied image of Figure 1 from [Attention Is All You Need](https://arxiv.org/abs/1706.03762) is available under **Compare with the original Transformer** for context.
