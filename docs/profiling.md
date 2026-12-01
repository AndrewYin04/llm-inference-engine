# Profiling on Vista

The [full suite](vista-runbook.md) runs repeated benchmarks and Nsight profiles. Use this guide for a focused run. The [November 28 GH200 record](validation-results/vista-gh200-20261128/README.md) contains the completed performance results and traces.

Run these commands in a personal checkout inside a GPU allocation. Use the same model, workload, kernel options, and stop rules when comparing versions. Keep instrumented profiles separate from ordinary timing runs.

## Repeated fixed-batch runs

`python/benchmark.py` runs a fixed 16-request text workload at batch sizes 1, 4, 8, and 16 in seeded shuffled order. It retains inputs, outputs, hashes, logs, medians, and ranges. This older benchmark keeps EOS enabled, so compare actual output counts as well as time.

```sh
module load gcc/13.2.0 cuda/12.5 python3
source .venv-vista/bin/activate
MODEL_DIR="$SCRATCH/models/Llama-3.2-1B-Instruct"
BENCH_DIR="results/benchmark-$(date +%Y%m%d-%H%M%S)"
mkdir -p results
set -o pipefail
python python/benchmark.py --model "$MODEL_DIR" --engine ./build/inference \
  --output "$BENCH_DIR" --repeats 5 --max-seconds 600 2>&1 | tee "$BENCH_DIR.log"
```

The [runbook](vista-runbook.md#prepare-the-checkout-and-model) sets up `.venv-vista`. Each measurement starts a fresh engine process. The discarded warmup process can warm external caches but does not initialize CUDA state in later processes. `elapsed_ms` excludes model loading and includes inference startup work, prefill, scheduling, and output. The time limit stops new runs and leaves completed measurements intact.

For the main fixed-versus-continuous comparison, use `python/compare_schedulers.py` or the full suite. Both support in-process warmup. Per-request `decode_ms` includes the shared decode steps in which that request participates, so summing it across requests double-counts GPU time.

## Nsight Systems

Capture a separate fixed-batch run using the saved requests:

```sh
nsys profile --trace=cuda,nvtx,cublas --sample=none --cpuctxsw=none \
  --output="$BENCH_DIR/profile-b16" \
  ./build/inference --model "$MODEL_DIR" --input "$BENCH_DIR/requests.json" \
  --output "$BENCH_DIR/profile-results.jsonl" --batch-size 16
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum \
  "$BENCH_DIR/profile-b16.nsys-rep" 2>&1 | tee "$BENCH_DIR/profile-summary.txt"
```

If `nsys` is missing, check `module spider nsight`. The options are documented in the [NVIDIA user guide](https://docs.nvidia.com/nsight-systems/UserGuide/).

The trace includes model initialization. Separate startup transfers from repeated decode work in the timeline. Use the engine's NVTX step ranges to identify phases; aggregate kernel totals do not distinguish prefill and decode. Look for long kernels, copies, API overhead, and idle gaps before choosing a kernel to inspect with Nsight Compute.

## Nsight Compute

The suite's `ncu` stage profiles one launch of each kernel variant with `--set full`. This avoids profiling a whole model run. It stores `ncu-kernels.ncu-rep` and `ncu-summary.csv` beside the other results.

Use profiler counters to discuss memory traffic, occupancy, and instruction behavior. Useful bytes divided by elapsed time is an effective workload rate, not a measurement of DRAM bandwidth. Keep the exact configuration with each profile because graph replay and operation timing change the execution path.
