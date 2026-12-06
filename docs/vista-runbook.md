# Running experiments on Vista

`scripts/run_suite.sh` builds, tests, benchmarks, and profiles the engine. The [November 28 GH200 record](validation-results/vista-gh200-20261128/README.md) contains the main results. The optional November 30 cache experiment uses a separate revision and commands at the end of this guide.

## Prepare the checkout and model

Update your personal checkout on the login node before allocating a GPU. Compute nodes may not reach GitHub. Preserve any local edits before switching branches.

```sh
cd /path/to/your/llm-inference-engine
git fetch origin
git switch main
git pull --ff-only origin main
export MODEL_DIR="$SCRATCH/models/Llama-3.2-1B-Instruct"
ls "$MODEL_DIR"/model.safetensors "$MODEL_DIR"/config.json
```

Use the actual model directory if it differs. The root [README](../README.md) pins the checkpoint revision. The [workspace guide](vista-shared-workspace.md) covers shared storage and account access.

Set up the Python environment once for reference comparisons:

```sh
module load python3
python3 -m venv .venv-vista
source .venv-vista/bin/activate
python -m pip install -r python/requirements.txt
```

Without the reference packages, the script skips those stages and runs the others.

## Allocate and run

Check `qlimits`, then request a GPU allocation:

```sh
idev -A TRA25006 -p gh-dev -N 1 -n 1 -t 02:00:00
```

Inside the allocation:

```sh
module load gcc/13.2.0 cuda/12.5 python3
cd /path/to/your/llm-inference-engine
source .venv-vista/bin/activate
MODEL_DIR="$SCRATCH/models/Llama-3.2-1B-Instruct"
nvidia-smi
squeue -j "$SLURM_JOB_ID" -o "%.10M %.10L"
RUN_DIR="results/vista-$(date +%Y%m%d-%H%M%S)"
mkdir -p results
set -o pipefail
scripts/run_suite.sh --model "$MODEL_DIR" --arch 90 --python "$(command -v python)" \
  --out "$RUN_DIR" 2>&1 | tee "$RUN_DIR.log"
```

The full benchmark repeats each ladder configuration three times on 64 requests. Slot, context, and load sweeps use one run per point. `--profile quick` uses one repeat of 24 short requests. Use `--stages` to split work across allocations, for example `--stages env,build,contracts,kernel-bench,suite`. Choose a new output directory for each invocation.

## Outputs

| Stage | Check or measurement | Output |
| --- | --- | --- |
| `env` | GPU, driver, toolchain, revision, model hashes | `env.log` |
| `build` | Release build for `sm_90` | `build.log` |
| `cpu`, `tsan` | CPU tests and five ThreadSanitizer runs | Stage logs |
| `contracts` | Both attention fixtures and engine contracts | `contracts.log`, `attention-fixture-*.json` |
| `modes` | All 16 attention/norm/projection combinations | `modes.log` |
| `kernel-ref` | Kernels against PyTorch | `kernel-reference.json` |
| `model-ref` | Original and optimized configurations against Hugging Face BF16 | `model-reference-*.json` |
| `precision` | Engine and Hugging Face BF16 against FP32 | `precision-study.json` |
| `sanitizers` | Memory, race, and synchronization checks | `sanitizers.log` |
| `kernel-bench` | Timings over batch sizes and context lengths | `kernel-bench.json` |
| `suite` | Optimization ladder and slot/context/load sweeps | `bench/report.md`, `bench/*.csv`, `bench/summary.json` |
| `nsys` | Nsight Systems traces with NVTX step ranges | `nsys-*.nsys-rep`, `nsys-*_*.csv` |
| `ncu` | Nsight Compute kernel profile | `ncu-kernels.ncu-rep`, `ncu-summary.csv` |

`stages.tsv` records PASS, FAIL, or SKIP and duration for each stage. A failure does not stop later stages, but the script exits nonzero if any stage failed. `ERR_NVGPUCTRPERM` means the node does not expose the requested GPU counters; that profiling stage is skipped. Check every stage before interpreting the results.

## Read the measurements

Compare `fixed-naive` with `continuous-naive` for the original scheduler experiment, or `fixed-optimized` with `preset-optimized` for the optimized engine. Ladder rows add individual changes; the final reference configurations are separate controls. The proposal targets at least 1.25x throughput with p95 request latency at most 1.25x the fixed policy's.

`gpu_decode` and `gpu_prefill` use CUDA-event phase timings. `host_overhead_ms` is executor wall time not covered by GPU time. `ops.csv` uses separate operation timing with graphs disabled. These intervals are not an exclusive breakdown of the headline preset. The attention bandwidth figure is useful KV bytes divided by time, not measured DRAM traffic.

The [testing guide](validation.md) explains the BF16 failures, FP32 comparison, and accepted near ties. The report also includes the [November 30 CPU and profiling measurements](validation-results/vista-evidence-20261130-190709-1183811/README.md). The [report reproduction guide](report-reproduction.md) gives the commands for those comparisons and the graph-enabled headline trace.

## Keep and inspect the results

Keep each run's logs, input, summaries, revision, and source diff together. `results/` is ignored by Git. Large Nsight records can be archived in parts like the existing [GH200 archive](validation-results/vista-gh200-20261128/archive/).

From the repository root on the login node, with `RUN_DIR` set to the completed run:

```sh
RUN_NAME=$(basename "$RUN_DIR")
ARCHIVE_DIR="docs/validation-results/$RUN_NAME/archive"
mkdir -p "$ARCHIVE_DIR"
tar czf - -C "$(dirname "$RUN_DIR")" "$RUN_NAME" | split -b 45M -d - "$ARCHIVE_DIR/$RUN_NAME.tar.gz.part-"
( cd "$ARCHIVE_DIR" && sha256sum "$RUN_NAME".tar.gz.part-* > SHA256SUMS )
```

Reassemble with `cat <archive>.tar.gz.part-* | tar xzf - -C results`. Open `.nsys-rep` in Nsight Systems and `.ncu-rep` in Nsight Compute. A trace from a newer release may require a newer viewer.

Regenerate tables with `python python/report_tables.py "$RUN_DIR" report/generated`. See [report build instructions](../report/README.md) for figures and PDFs, and [profiling](profiling.md) for individual traces.

## Cache-fusion experiment

The optional `--fused-rope-cache` code and its runner are on `feature/tu-cache-followup`. They are not in the main engine. The review tag `final-review-20261130` resolves to commit `56699bc41ee26bc11812fef3b3272b7d039381a4` and includes the experiment commands below. This is an experiment review tag, not the final submission revision.

Clone that tag into a separate checkout on the login node:

```sh
cd "$WORK"
git clone --depth 1 --filter=blob:none --sparse --branch final-review-20261130 \
  https://github.com/AndrewYin04/llm-inference-engine.git llm-cache-followup
cd llm-cache-followup
git sparse-checkout set engine third_party tests python scripts
```

Inside a GPU allocation, set `MODEL_DIR` to the checkpoint directory and run:

```sh
module load gcc/13.2.0 cuda/12.5 python3
RUN_DIR="/work/11856/tud/379k-transformers/results/$USER/cache-followup-$(date +%Y%m%d-%H%M%S)"
bash scripts/run_cache_followup.sh --model "$MODEL_DIR" --out "$RUN_DIR"
```

The script builds the executable, runs CPU and cache checks, runs sanitizers, then compares separate and fused updates. It saves source/model/binary hashes and stops on failure. The recorded continuous experiment failed strict token equality, so this command is a reproduction attempt, not an expected all-pass run.

After the build, reproduce the passing fixed-policy control separately:

```sh
python3 python/cache_experiment.py --engine build-cache-followup/inference \
  --model "$MODEL_DIR" --output "$RUN_DIR/fixed-control" \
  --gemm fused --policy fixed --slots 16 --repeats 5
```

Here `--gemm fused` selects cuBLAS fused projections for both variants; the experiment changes only RoPE/cache fusion. The recorded five pairs gave identical tokens and a 0.54% throughput gain. Continuous controls had no consistent gain and included token mismatches with different prefill groups. See the [component results](validation-results/vista-cache-fusion-20261130/README.md) and [full-model results](validation-results/vista-cache-model-20261130/README.md).

To run just the component checks without weights, build `cache_fusion` and use new report paths:

```sh
cmake -S . -B build-cache-followup -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build-cache-followup --target cache_fusion --parallel 4
mkdir -p results/cache-check
./build-cache-followup/cache_fusion --output results/cache-check/fusion.json
./build-cache-followup/cache_fusion --reuse-only --output results/cache-check/stale-tail.json
```

The same commands can run under `compute-sanitizer --tool memcheck`, `racecheck`, or `synccheck`, with `--error-exitcode 1` and separate reports. Component checks do not exercise model logits, `Engine::release`, or CUDA graph reuse; those are covered by the model-backed checks.
