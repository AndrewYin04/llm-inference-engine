# Resume profiling and repeated benchmarks on Vista

Status at the end of November 10: correctness checks are recorded in
[validation evidence](validation-results/vista-validation-20261110/README.md).
The benchmark harness is prepared but has not run on Vista. No profiler trace
or repeated performance result is available yet.

All commands below run on Vista, inside a personal repository checkout and an
active GPU allocation. Model weights, environments, and builds on shared storage
persist beyond the allocation, subject to the storage system's retention policy.
They do not reserve a GPU. See [GPU access](vista-shared-workspace.md) for allocation
instructions. Check remaining time before launching measurements:

```sh
squeue -j "$SLURM_JOB_ID" -o "%.18i %.10M %.10L"
module load gcc/13.2.0 cuda/12.5 python3
source .venv-vista/bin/activate
MODEL_DIR="$SCRATCH/models/Llama-3.2-1B-Instruct"
```

Ensure the checkpoint-compatible RoPE correction (`c411fce`) and
`python/benchmark.py` are present. The earlier Vista checkout used direct source
transfers because GitHub authentication failed; preserve/reconcile those changes
before updating that checkout. Rebuild when source or toolchain changes.

## Repeated fixed-batch measurements

```sh
BENCH_DIR="results/benchmark-$(date +%Y%m%d-%H%M%S)"
set -o pipefail
python python/benchmark.py \
  --model "$MODEL_DIR" \
  --engine ./build-vista/inference \
  --output "$BENCH_DIR" \
  --repeats 5 \
  --max-seconds 600 \
  2>&1 | tee "${BENCH_DIR}.log"
```

The script generates one fixed 16-request workload with varied prompt lengths
and output limits, then measures batch sizes 1, 4, 8, and 16 in seeded shuffled
order for each round. It retains original inputs, outputs, per-run logs, source,
binary and request hashes, plus medians and ranges in `summary.json`. A different
generated-output fingerprint across batch sizes or repeats requires investigation
before paired performance claims. EOS remains enabled, so actual token counts
are retained and must be compared.

Each run starts a new process. One discarded process per batch size can warm
external caches but does not warm CUDA state in measured processes. Engine
`elapsed_ms` excludes model loading but includes first-use work during inference,
serial prefill, scheduling, output selection, and result writing. This measures
fresh-process application behavior, not steady-state kernel throughput. The time
budget stops new runs; it does not interrupt an active run. Partial results are
saved after each completed measurement.

Interpret throughput alongside actual output counts and p95 request latency.
Every request arrives at the workload start, so latency includes queueing.
Do not sum per-request `decode_ms`: each request is charged the entire shared
decode-step duration. Record GPU identity, software versions, source modifications,
and workload hashes for comparisons. An eventual steady-state benchmark needs
warm-up and repeated measurement in the same engine process.

## One separate Nsight Systems trace

```sh
command -v nsys
nsys --version
nsys profile \
  --trace=cuda,cublas \
  --sample=none \
  --cpuctxsw=none \
  --output="$BENCH_DIR/profile-b16" \
  ./build-vista/inference \
  --model "$MODEL_DIR" \
  --input "$BENCH_DIR/requests.json" \
  --output "$BENCH_DIR/profile-results.jsonl" \
  --batch-size 16

nsys stats \
  --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum \
  "$BENCH_DIR/profile-b16.nsys-rep" \
  2>&1 | tee "$BENCH_DIR/profile-summary.txt"
```

If unavailable, inspect `module spider nsight` before changing toolchain modules.
These options follow the [NVIDIA Nsight Systems user guide](https://docs.nvidia.com/nsight-systems/UserGuide/).
Keep profiler runs separate from uninstrumented measurements. The trace includes
model initialization; inspect the timeline to distinguish startup transfers from
repeated decode transfers. Kernel totals alone do not identify prefill versus
decode. Start with kernel time, transfer time, API overhead, and GPU idle gaps;
then select individual kernels for Nsight Compute analysis.

Keep large binary traces in results storage and copy them locally for analysis.
Commit concise reports and provenance when available. These measurements compare
batch sizes under the fixed scheduler; continuous scheduling is not implemented.
