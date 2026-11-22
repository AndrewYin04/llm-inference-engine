# Tu's checkpoint demo: attention and KV-cache validation

## What blocks a demo?

This work builds on `feature/inference-baseline` at `69f95d7`, on the separate branch `feature/tu-attention-checkpoint`. That newer baseline uses a fixed 1 GiB cache, not the older paged implementation on `feature/basic-gpu-inference`.

The reviewed baseline already implements the attention/cache operations. There is no known missing attention function that must be implemented before single-model text generation can run. However, CUDA compilation and GPU numerical correctness have not been established by the available local results. A real text demo additionally requires the authorized model files and reference setup. Continuous scheduling is not implemented on this branch.

For today's checkpoint, first establish a small model-free GPU demo of Tu's owned component. This is a component demo, not a deployed text-generation service or evidence of continuous-batching speedup.

## New executable

`attention_demo` directly calls the engine's KV-store and attention kernels: the original `store_kv` and `attention` by default, or `store_kv_fast` and `attention_fast` with `--kernel fast`. `scripts/run_suite.sh` runs both in its `contracts` stage. The November 10 evidence below predates the fast kernels and the `--kernel` option. It needs a CUDA GPU/toolchain and the vendored JSON header, but no checkpoint or Python dependencies.

Each case:

1. Generates deterministic synthetic Q/K/V values in the supported BF16 shapes.
2. Assigns reordered request slots, unequal history lengths, and a selected layer in the fixed slot/layer cache.
3. Stores prior history, then appends one current token per request.
4. Checks every element of the 1 GiB cache, including unused slots/layers and positions beyond each request's history. Downloads use small host chunks rather than a second full host cache; this diagnostic work is outside timing.
5. Compares attention outputs with a separate scalar CPU reference over contiguous K/V history. The reference uses stable softmax and the baseline's explicit BF16 rounding. Tolerances remain `rtol=0.02, atol=0.02`.
6. Only for a passing case, records CUDA-event mean times for KV append and attention using resident device buffers, three warmups, and repeated identical operations. Copies, allocation, CPU reference, and JSON writing are outside the measured intervals. Host launch spacing can affect these intervals; these are microbenchmark timings, not request latencies or exclusive hardware instruction times.

Cases: single-request lengths 16, 128, 512, 2047; a four-request unequal-length batch on layer 7; a sixteen-request unequal-length batch on layer 15. Slots are not batch-row indices. Query head h uses KV head h/4.

The synthetic reference complements the PyTorch checks; it does not replace real-model validation. The CPU-only fixture test checks address generation, BF16 rounding ties, one-token attention, and an analytic equal-score case. Passing that test does not exercise CUDA.

## Run on Vista

From a login node, obtain a GPU allocation:

```sh
idev -A TRA25006 -p gh-dev -N 1 -n 1 -t 01:00:00
```

Once on a compute node, fetch the new branch into a personal checkout. Preserve any local edits before switching branches:

```sh
hostname
nvidia-smi
module load gcc cuda
cd "$WORK/llm-inference-engine"
git fetch origin
git switch feature/tu-attention-checkpoint
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build --target attention_demo --parallel 4
```

If `cmake` is unavailable, inspect `module spider cmake` and load the available module. An alternative for building this model-free target directly with the CUDA compiler is:

```sh
mkdir -p build
nvcc -std=c++20 -O3 -arch=sm_90 -lineinfo -Iengine -Ithird_party tests/attention_demo.cu engine/kernels.cu -o build/attention_demo
```

Create a distinct run directory and preserve metadata:

```sh
export TEAM_DIR=/work/11856/tud/379k-transformers
RUN_DIR="$TEAM_DIR/results/$USER/attention-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR"
git rev-parse HEAD > "$RUN_DIR/git-head.txt"
git diff > "$RUN_DIR/local-changes.diff"
sha256sum tests/attention_demo.cu tests/attention_fixture.h engine/kernels.cu engine/kernels.cuh build/attention_demo > "$RUN_DIR/source-and-binary.sha256"
module list > "$RUN_DIR/modules.txt" 2>&1
nvidia-smi > "$RUN_DIR/gpu.txt"
./build/attention_demo --output "$RUN_DIR/attention.json" --iterations 20
```

Inspect the final `status` and every case. Exit 0 means all six cases passed. Exit 1 means an error/failure; preserve the report and diagnose it. Exit 77 means skipped because no CUDA device was found, not a pass. A CUDA-runtime initialization error is a failure with a recorded reason. Existing report paths are preserved.

The JSON records device/runtime information, tolerances, maximum and mean absolute errors, cache mismatches, contexts, slots, and per-case times. To print a compact table without third-party Python packages:

```sh
python3 - "$RUN_DIR/attention.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print('Overall:', r['status'])
print('case | batch | cache mismatches | max error | KV append us | attention us')
for c in r['cases']:
    print(c['case'], c.get('batch_size'), c['cache_mismatches'],
          c.get('max_absolute_error'), c.get('kv_append_us'), c.get('attention_us'), sep=' | ')
PY
```

If time allows, run memory checking with fewer timing repetitions and a fresh report:

```sh
compute-sanitizer --tool memcheck --error-exitcode 1 ./build/attention_demo --output "$RUN_DIR/attention-memcheck.json" --iterations 1
```

Sanitizer timings are not performance evidence. Keep sanitizer logs as well as the JSON. Then use the existing engine smoke and full-model checks from [validation.md](validation.md) when dependencies/checkpoints are ready. The new baseline no longer contains the older `python/kernel_reference.py` program.

## Suggested 90-minute checkpoint sequence

| Time | Deliverable |
| --- | --- |
| First 15 minutes | GPU allocation, code present, executable compiles; diagnose the first build failure if any |
| Next 25 minutes | Six-case numerical/cache report; fix or accurately record any failure |
| Next 20 minutes | Repeat passing timing runs; optional memory checking |
| Next 15 minutes | Explain slot/layer addressing and the two-pass attention baseline using the actual source |
| Final 15 minutes | Prepare progress slides from actual results, separating completed work from pending validation |

The first candidate optimization remains eliminating repeated QK score computation while preserving rounding. Do not put an unvalidated replacement into the shared engine shortly before the checkpoint.

## Defensible progress statement

Before a successful GPU run: "Implemented a model-free attention/cache validation and timing executable; CPU fixture/reference tests pass; GPU validation is pending."

After a passing GPU report: "Validated the existing KV append and decode-attention kernels across six synthetic cases, including sixteen unequal-length requests, reordered slots, multiple layers, and cache isolation. Recorded baseline kernel timings."

Only claim memory-checking success after a clean sanitizer run. Do not claim trained-model correctness, scheduler speedup, a completed optimized kernel, or measured throughput improvement from this component demo.
