# Reproducing the report and measurements

These commands separate rebuilding the report from collecting new measurements. The first recipe reads the committed results and needs no model or GPU. The remaining recipes run on Vista and write new results. Run each shell block from the repository root unless it changes directories explicitly.

## Recorded revisions

The report is assembled from several runs rather than a single final checkout. The evidence directories retain the source identity and settings for each run. Their recorded binary hashes identify the executables used, but the binaries themselves are not included.

| Measurement | Recorded source | Evidence under `docs/validation-results` |
| --- | --- | --- |
| Main GPU ladder and sweeps | `a996d04` | `vista-gh200-20261128`, job 1177672 |
| GPU component timings | `291c8cf` | Same archive, job 1176854 |
| CPU BF16 and repeat checks | `e85aa26` | `vista-evidence-20261130-172955-1183525` |
| CPU FP32 and final phase trace | `b2b49e8` | `vista-evidence-20261130-190709-1183811` |
| Cache component experiment | `3e9f7cd`, `24cc585` | `vista-cache-fusion-20261130` |
| Cache model experiment | `fe7f4dd` (branch `feature/tu-cache-followup`) | `vista-cache-model-20261130` |

The submitted report is tag `final-report`, and the recipes below check out that tag.

## Archived figures and tables

Use the checkout containing this report and `python/report_performance.py`. The following Linux commands verify the archive parts before extracting them. The checksum file also contains a combined-stream entry named `-`, which is checked separately so `sha256sum` does not try to read terminal input.

```sh
python3 -m pip install -r report/requirements.txt
mkdir -p results
(
  set -e
  cd docs/validation-results/vista-gh200-20261128/archive
  awk '$2 != "-"' SHA256SUMS | sha256sum -c -
  expected=$(awk '$2 == "-" {print $1}' SHA256SUMS)
  actual=$(cat vista-runs.tar.gz.part-* | sha256sum | cut -d ' ' -f1)
  test "$actual" = "$expected"
  cat vista-runs.tar.gz.part-* | tar xzf - -C ../../../../results
  cat vista-1177672.tar.gz.part-* | tar xzf - -C ../../../../results
)
```

The combined SHA-256 is `b861ff7a00224525b1190aee65216d0f74e08ffeb49ba4e1a006bfd02b4ca757`. The main tables use the end-to-end run together with the earlier component timings. Copying those inputs to a separate directory preserves both archives.

```sh
mkdir -p results/report-input/bench
cp results/vista-1177672/bench/summary.json results/report-input/bench/
cp results/vista-1177672/precision-study.json results/report-input/
cp results/vista-1176854/kernel-bench.json results/report-input/
python3 python/report_tables.py results/report-input report/generated
python3 python/report_cache_results.py
python3 python/report_performance.py
(cd report && tectonic --keep-logs paper.tex)
```

`report_tables.py` rebuilds the GPU ladder, operation, precision and component tables, plus the input-size and load plot data. `report_performance.py` generates the CPU scaling, input-size and final phase figures in the report's Performance section. It also writes `report/generated/performance-evidence.json` with the source records and derived values. `report_cache_results.py` rebuilds the supplementary batch, cache and earlier profiling figures. Both plotting scripts read the committed evidence directly. The later phase script extracts its SQLite trace to a temporary directory. The figures use Matplotlib.

The laptop comparison uses a separate set of tables. To rebuild those tables as well, run the following before Tectonic.

```sh
MSI=docs/validation-results/msi-gtx1650ti-20261128b
mkdir -p results/report-msi/bench
cp "$MSI/suite/bench/summary.json" results/report-msi/bench/
cp "$MSI/kernels/kernel-bench.json" results/report-msi/
python3 python/report_tables.py results/report-msi report/generated --prefix msi
```

On Windows, the report alone can be built with `mingw32-make -C report paper.pdf`. The archive recipes above use a Linux shell. Tectonic downloads its TeX support files on the first build.

## Vista setup and engine runs

The download is the public copy behind the main GH200 results: revision `5a8abab4` of `unsloth/Llama-3.2-1B-Instruct`. Its weights (SHA-256 `1ff795ff...538f`) match every recorded run, and its `config.json` (SHA-256 `dfb67fd8...`) sets RoPE factor 32. Meta's gated revision `898999bd`, used on November 10, has the same weights but a configuration with factor 8 (`dd3443e5...`). On a Vista login node, run the following.

```sh
cd "$WORK"
git clone https://github.com/AndrewYin04/llm-inference-engine.git llm-report-run
cd llm-report-run
git checkout final-report
mkdir -p results
module load gcc/13.2.0 cuda/12.5 python3
python3 -m venv .venv-vista
source .venv-vista/bin/activate
python -m pip install -r python/requirements.txt
export MODEL_DIR="$SCRATCH/models/Llama-3.2-1B-Instruct"
hf download unsloth/Llama-3.2-1B-Instruct \
  --revision 5a8abab4a5d6f164389b1079fb721cfab8d7126c --local-dir "$MODEL_DIR"
sha256sum "$MODEL_DIR/model.safetensors" "$MODEL_DIR/config.json"
```

To regenerate the headline table unattended, submit the following from the checkout. `results/vista-<jobid>/stages.tsv` lists each stage's result, and `bench/report.md` holds the new ladder.

```sh
sbatch --export=ALL,MODEL_DIR="$MODEL_DIR",STAGES=env:build:cpu:contracts:suite \
  scripts/vista_job.sbatch
```

For the interactive full suite, start `idev -A TRA25006 -p gh-dev -N 1 -n 1 -t 02:00:00` instead. Keep the weights outside Git. The Python requirements pin PyTorch 2.8.0, Transformers 4.56.2, Safetensors 0.6.2 and Hugging Face Hub 0.34.4.

Inside the allocation, return to the checkout if necessary and run the following. The suite builds its own CUDA executable and records each stage's PASS, FAIL or SKIP result in `stages.tsv`.

```sh
module load gcc/13.2.0 cuda/12.5 python3
source .venv-vista/bin/activate
export MODEL_DIR="$SCRATCH/models/Llama-3.2-1B-Instruct"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
RUN_DIR="$PWD/results/vista-$(date +%Y%m%d-%H%M%S)"
bash scripts/run_suite.sh --model "$MODEL_DIR" --arch 90 \
  --python "$(command -v python)" --out "$RUN_DIR"
```

The full suite includes contract tests, references, precision checks, sanitizers, kernel timings, benchmarks and profiles. Its fixed-tolerance numerical failures remain limitations, so completing the suite does not imply every stage passes. It can be split across allocations with `--stages` and a new output directory for each invocation. For a batch allocation, use `scripts/vista_job.sbatch` with `MODEL_DIR` and `VENV` exported. That script selects the same allocation and partition.

## CPU comparisons and profiles

The CPU program loads the same model through Transformers. Its scaling input contains the first eight requests from the 64-request workload generated with seed 37. Its size sweep generates one request per point with 16, 64, 128, 256 or 512 prompt tokens and 32 output tokens. EOS is ignored. The program writes these inputs beside the measured runs.

### Recorded CPU environments

The recorded CPU environments differ. The BF16 job used PyTorch 2.8.0 with OpenBLAS, while the FP32 job used PyTorch 2.9.1 with NVPL BLAS and CUDA runtime 12.8. Both report Release builds. Their `env-*.txt` files preserve the build settings but not the wheel download locations or a complete environment lock. Installing the repository requirements therefore reruns the method with its declared dependencies and does not exactly recreate the later FP32 build. Restoring that build remains part of the final reproduction check. Record the active build before running the comparisons below.

```sh
OUT="$PWD/results/report-extra-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
python -c 'import torch; print(torch.__version__); print(torch.__config__.show())' \
  > "$OUT/torch-build.txt"
python python/cpu_baseline.py --model "$MODEL_DIR" --engine build/inference \
  --output "$OUT/cpu-fp32" --dtype float32 --multi 32 --repeats 3 \
  --phases size,scaling,full,full1 --time-limit 6000
python python/cpu_baseline.py --model "$MODEL_DIR" --engine build/inference \
  --output "$OUT/cpu-bf16" --dtype bfloat16 --multi 72 --repeats 3 \
  --phases scaling --time-limit 6000
```

Run those commands in separate allocations if needed. The default scaling counts are powers of two through the allowed CPU count, including 72 on the recorded Vista nodes. The `full1` phase runs once. A timeout preserves completed trials and exits with status 3. Rerunning with the same output directory and settings resumes the remaining trials, so partial output must be identified before comparing it with complete three-run points.

### GPU profiles and repeat checks

Generate the full input and profile the optimized 16-slot engine with the same settings as the later phase trace.

```sh
OUT="$PWD/results/profile-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
PYTHONPATH=python python - "$OUT/headline.json" <<'PY'
import json, sys
from compare_schedulers import make_workload
with open(sys.argv[1], "w") as output:
    json.dump(make_workload(64, 37, 0.0, 384, 256), output)
PY
nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --sample=none \
  --output="$OUT/nsys-headline" build/inference \
  --model "$MODEL_DIR" --input "$OUT/headline.json" \
  --output "$OUT/nsys-headline.jsonl" --policy continuous --batch-size 16 \
  --warmup --ignore-eos --preset optimized
nsys export --type sqlite --output "$OUT/nsys-headline.sqlite" \
  "$OUT/nsys-headline.nsys-rep"
ncu --section SpeedOfLight --section MemoryWorkloadAnalysis \
  --section MemoryWorkloadAnalysis_Tables --section Occupancy --section LaunchStats \
  --export "$OUT/ncu-memory" build/kernel_bench --profile-once
ncu --import "$OUT/ncu-memory.ncu-rep" --page details > "$OUT/ncu-details.txt"
python python/repeat_outputs.py --engine build/inference --model "$MODEL_DIR" \
  --output "$OUT/repeat" --runs 10
```

Nsight tools must be on `PATH`. The full suite searches the CUDA and NVIDIA HPC SDK installation directories when modules do not expose them. The report's plot scripts intentionally read the archived runs. New runs must be reviewed and selected as new inputs before replacing report figures.

### CPU counters

The CPU counter experiment uses one 64-token prompt and 32 output tokens. The counters include process startup, model loading, warmup and the script's memory-read test, so they are not inference-only measurements.

```sh
PYTHONPATH=python python - "$OUT/perf-input.json" <<'PY'
import json, sys
request = {"id": 0, "prompt_tokens": [128000] + list(range(1000, 1063)),
           "max_new_tokens": 32}
with open(sys.argv[1], "w") as output:
    json.dump([request], output)
PY
for threads in 1 32; do
  OMP_NUM_THREADS=$threads OMP_PLACES=cores OMP_PROC_BIND=close \
    CUDA_VISIBLE_DEVICES='' perf stat \
    -e cycles,instructions,cache-references,cache-misses \
    -e stalled-cycles-backend,context-switches \
    -o "$OUT/perf-$threads.txt" python python/cpu_baseline.py \
    --model "$MODEL_DIR" --dtype float32 --child "$threads" \
    --requests "$OUT/perf-input.json" --result "$OUT/perf-run-$threads.json"
done
```

## Cache experiment

The review tag `final-review-20261130` currently resolves to `56699bc41ee26bc11812fef3b3272b7d039381a4`. This is the cache experiment checkout, not the main engine or a final submission tag. From the login node, clone it separately so its optional changes remain distinct.

```sh
cd "$WORK"
git clone https://github.com/AndrewYin04/llm-inference-engine.git llm-cache-run
cd llm-cache-run
git checkout --detach 56699bc41ee26bc11812fef3b3272b7d039381a4
```

Inside a GPU allocation with the modules, model and Python environment above, build and rerun the passing fixed-policy control.

```sh
source "$WORK/llm-report-run/.venv-vista/bin/activate"
cmake -S . -B build-cache-followup -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build-cache-followup --parallel 4
OUT="$PWD/results/cache-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
build-cache-followup/cache_fusion --output "$OUT/fusion.json"
build-cache-followup/cache_fusion --reuse-only --output "$OUT/stale-tail.json"
python python/cache_experiment.py --engine build-cache-followup/inference \
  --model "$MODEL_DIR" --output "$OUT/fixed-control" \
  --gemm fused --policy fixed --slots 16 --repeats 5
```

`scripts/run_cache_followup.sh` includes the broader sanitizer and continuous-policy experiment. The recorded continuous comparisons failed strict token equality, so that script is not an expected all-pass check. The fixed control changes only RoPE/cache fusion while retaining cuBLAS fused projections in both variants. [The cache result record](validation-results/vista-cache-model-20261130/README.md) reports its limits.
