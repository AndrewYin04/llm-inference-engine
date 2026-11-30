# Running the full suite on Vista

One script, `scripts/run_suite.sh`, builds the engine, validates every variant,
benchmarks it, and profiles it. The same script ran end to end on the team's
GTX 1650 Ti before this runbook was written; see
[the MSI record](validation-results/msi-gtx1650ti-20261128/README.md) for its
output and stage times.

The completed [November 28 GH200 runs](validation-results/vista-gh200-20261128/README.md) are the current Vista evidence. Use `main` for new runs and retain the tested revision and dirty state.

## What the run produces

| Stage | What it does | Output |
| --- | --- | --- |
| `env` | GPU, driver, clocks, toolchain, Git revision, model hashes | `env.log` |
| `build` | Release build for `sm_90` | `build.log` |
| `cpu`, `tsan` | Scheduler and queue tests; ThreadSanitizer, 5 runs | logs |
| `contracts` | Tu's attention fixture (both kernels against a CPU reference, all 1 GiB of cache checked); slot isolation, 16-request capacity, admission during decode; original and optimized kernels | `contracts.log`, `attention-fixture-*.json` |
| `modes` | Each of 16 kernel/projection combinations against the original engine, with batched prefill, GPU and fused selection, and CUDA graph capture and replay | `modes.log` |
| `kernel-ref` | Every original and optimized kernel against PyTorch tensors | `kernel-reference.json` |
| `model-ref` | Whole model against Hugging Face BF16, original and optimized kernels | `model-reference-*.json` |
| `precision` | Engine and Hugging Face BF16 against Hugging Face FP32 | `precision-study.json` |
| `sanitizers` | memcheck over the contracts; memcheck, racecheck, synccheck over every kernel variant | `sanitizers.log` |
| `kernel-bench` | Original against optimized kernel timings over batch sizes and context lengths | `kernel-bench.json` |
| `suite` | End-to-end ladder from serialized naive to fully optimized, per-operation GPU time, slot-count, context-length, and offered-load sweeps | `bench/report.md`, `bench/*.csv`, `bench/summary.json` |
| `nsys` | Nsight Systems traces of the naive and optimized engines with NVTX step ranges | `nsys-*.nsys-rep`, `nsys-*_*.csv` |
| `ncu` | Nsight Compute `--set full` on one launch of every kernel variant | `ncu-kernels.ncu-rep`, `ncu-summary.csv` |

`stages.tsv` lists each stage's status (PASS, FAIL, or SKIP) and duration. A
failed stage does not stop the later ones.

## 1. Prepare on the login node

Compute nodes may not reach GitHub, so update the checkout before allocating.

```sh
cd /path/to/your/llm-inference-engine
git fetch origin
git switch main
git pull --ff-only origin main
MODEL_DIR="$SCRATCH/models/Llama-3.2-1B-Instruct"
ls "$MODEL_DIR"/model.safetensors "$MODEL_DIR"/config.json
```

The reference stages need the Python environment from the
[profiling guide](profiling.md) (`.venv-vista` with `python/requirements.txt`).
Without `torch`, `transformers`, and `numpy` they report SKIP and everything else runs.

## 2. Allocate a GPU node

```sh
idev -A TRA25006 -p gh-dev -N 1 -n 1 -t 02:00:00
```

Check the queue limits with `qlimits` first and request the maximum `gh-dev`
allows.

## 3. Run everything

```sh
module load gcc/13.2.0 cuda/12.5 python3
source .venv-vista/bin/activate
cd /path/to/your/llm-inference-engine
command -v nsys ncu compute-sanitizer   # if nsys or ncu is missing: module spider nsight
squeue -j "$SLURM_JOB_ID" -o "%.10M %.10L"   # elapsed and remaining time
scripts/run_suite.sh --model "$MODEL_DIR" --arch 90 --python "$(command -v python)" \
  --out "results/vista-$(date +%Y%m%d-%H%M)" 2>&1 | tee "results/vista-$(date +%Y%m%d-%H%M).log"
```

The full profile repeats each ladder configuration 3 times on 64 requests. If
little time remains, split the run across two allocations with `--stages`, for
example `--stages env,build,contracts,kernel-bench,suite` first and
`--stages env,build,modes,kernel-ref,model-ref,precision,sanitizers,nsys,ncu`
second, each with a new `--out`. `--profile quick` runs one repeat of 24 short
requests for a fast check.

If `ncu` reports `ERR_NVGPUCTRPERM`, the node does not expose GPU performance
counters to users; the stage reports SKIP. Everything else still runs.

## 4. Bring the results back

`results/` is ignored by Git, and a run directory (with Nsight reports) is
larger than GitHub's 100 MB file limit. Archive it in 45 MB parts, from the
repository root on the login node:

```sh
D=docs/validation-results/vista-gh200-<date>
mkdir -p $D/archive
cp results/vista-<jobid>.out results/vista-<jobid>/
tar czf - -C results vista-<jobid> | split -b 45M -d - $D/archive/vista-<jobid>.tar.gz.part-
( cd $D/archive && sha256sum vista-<jobid>.tar.gz.part-* >> SHA256SUMS )
git add -f $D && git commit -m "Archive GH200 run <jobid>" && git push
```

Reassemble anywhere with `cat vista-<jobid>.tar.gz.part-* | tar xzf - -C results`.

The `.nsys-rep` and `.ncu-rep` files open in the Nsight Systems and Nsight Compute GUIs, which the team laptop has
(Nsight Systems 2023.2.3 and Nsight Compute 2023.2.2; files from newer versions
may need a newer GUI).

Then regenerate the report tables and figures:

```sh
python python/report_tables.py results/vista-<stamp> report/generated
make -C report
```

## Reading the results

- `bench/report.md` row by row: each ladder step adds one change to the row
  above it. `fixed-naive` against `continuous-naive` isolates the scheduler on
  the original engine; `fixed-optimized` against `+cuda-graphs` isolates it on
  the optimized engine. The proposal targets are at least 1.25x throughput and
  at most 1.25x p95 latency for continuous over fixed batching.
- `decode GPU ms/step` is CUDA event time per decode step. `host overhead` is
  executor wall time not covered by GPU time; CUDA graphs and GPU selection
  should shrink it.
- `ops.csv` splits GPU time by operation (attention, projections, norms, and
  so on) for the naive and optimized engines.
- `kernel-bench.json` gives per-kernel speedups and, for attention, the
  achieved key/value bandwidth.
