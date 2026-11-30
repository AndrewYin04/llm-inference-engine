# Testing

CPU tests check request handling and scheduling. GPU tests compare the kernels and model outputs, check cache reuse, and run sanitizers. The [Vista runbook](vista-runbook.md) runs these checks together and saves their results.

The [November 28 GH200 record](validation-results/vista-gh200-20261128/README.md) contains the main engine checks. Some whole-model logits fail the original fixed tolerance against Hugging Face BF16. The later FP32 study characterizes that difference; it does not replace the original criterion. Its optimized configuration uses fast attention, fused norms, and custom GEMM, so its result does not directly validate every optimized preset.

## CPU tests

```sh
cmake -S . -B build-cpu -DBUILD_GPU=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

Runtime tests cover both admission policies, request limits, EOS, late arrivals, timeouts, and cleanup after an executor error. Python tests cover tokenization, comparison tools, workload generation, and output-file handling. On Linux, add `-DENABLE_TSAN=ON` in a separate CPU build to check concurrency with ThreadSanitizer. CPU checks do not exercise CUDA.

## Attention and cache tests

`attention_demo` calls the KV-store and attention kernels directly. It needs a CUDA GPU but no model weights or Python packages. Its six synthetic cases cover lengths 16, 128, 512, and 2,047 plus four- and sixteen-request batches with unequal lengths, reordered slots, and different layers.

Each case checks the whole 1 GiB cache, including untouched regions, then compares attention with an independent scalar CPU reference at `rtol=0.02, atol=0.02`. Passing cases also record CUDA-event timings after three warmups. Allocation, copies, the CPU reference, and report writing are outside those timings.

After building inside a [Vista allocation](vista-shared-workspace.md), run both kernels with new output paths:

```sh
cmake --build build --target attention_demo --parallel 4
mkdir -p results/attention-check
./build/attention_demo --kernel naive --output results/attention-check/naive.json --iterations 20
./build/attention_demo --kernel fast --output results/attention-check/fast.json --iterations 20
compute-sanitizer --tool memcheck --error-exitcode 1 ./build/attention_demo \
  --kernel fast --output results/attention-check/fast-memcheck.json --iterations 1
```

Exit 0 means the cases passed. Exit 1 means a failure. Exit 77 means no CUDA device was available and the check was skipped. Keep the logs with the JSON report. Sanitizer timings are not performance measurements.

Both kernels passed the [November 28 GH200 fixture](validation-results/vista-gh200-20261128/attention-fixture-1177696/). The [November 10 fixture](checkpoint-evidence/attention-20261110-142939/) tested the original kernel only. These component tests complement whole-model comparisons.

## Model and kernel comparisons

Use a fresh report path for each run:

```sh
mkdir -p results
./build/engine_contract --model /path/to/llama-1b --contracts
./build/engine_contract --model /path/to/llama-1b --modes
python python/kernel_reference.py --kernel-bench ./build/kernel_bench --report results/kernels.json
python python/reference.py --model /path/to/llama-1b --engine-contract ./build/engine_contract \
  --requests requests.json --report results/reference.json --keep-reference
python python/reference.py --model /path/to/llama-1b --engine-contract ./build/engine_contract \
  --requests requests.json --report results/reference-optimized.json \
  --engine-arg=--attention --engine-arg=fast --engine-arg=--fused-norm --engine-arg=--gemm --engine-arg=custom
python python/precision_study.py --model /path/to/llama-1b \
  --teacher-requests results/reference.requests.json --hf-bf16 results/reference.hf.json \
  --engine baseline=results/reference.engine.jsonl --engine optimized=results/reference-optimized.engine.jsonl \
  --report results/precision.json
compute-sanitizer --tool memcheck --leak-check full ./build/engine_contract --model /path/to/llama-1b --contracts
compute-sanitizer --tool racecheck ./build/kernel_bench --profile-once
compute-sanitizer --tool synccheck ./build/kernel_bench --profile-once
```

| Check | Coverage |
| --- | --- |
| `--contracts` | Isolated and batched requests, reordered IDs, slot reuse, capacity, and admission during decode, with original and optimized kernels |
| `--modes` | All 16 attention/norm/projection combinations, serial/batched prefill, GPU/fused selection, and graph capture/replay |
| `kernel_reference.py` | Original and optimized kernels against PyTorch inputs at `rtol=0.02, atol=0.02`; selected tokens must match exactly; no model weights needed |
| `reference.py` | Whole model against Hugging Face BF16 for three teacher-forced steps per request by default; `--steps N` changes the count |
| `precision_study.py` | Engine and Hugging Face BF16 logit error and greedy choices against Hugging Face FP32; needs about 12 GB of free memory |

Teacher forcing feeds the same preceding tokens into both implementations. The engine contracts compare logits at `rtol=0.02, atol=0.25` and accept and log token differences when the leading logits are within the contract's near-tie tolerance. They do not require every generated token to be identical.

The reference script runs Hugging Face in a child process that exits before the engine starts, allowing the comparison on a 4 GB GPU. Missing dependencies or no CUDA device produce a skipped report and exit 77. Reports record the revision, dirty state, model and input identity, GPU, and comparison results. Preserve the source diff when testing uncommitted changes.

## Cache-fusion experiment

The optional cache implementation is on `feature/tu-cache-followup`, separate from the main engine. The [runbook](vista-runbook.md#cache-fusion-experiment) provides the checkout and commands.

Its model-free tests compare QKV bytes, all cache bytes, and attention outputs for separate and fused updates. A stale-tail case fills old history with distinctive values, overwrites short request prefixes, and checks subsequent appends. The model-backed tests exercise long-to-short slot reuse, a live neighbor, reordered decode rows, and graph switching under both attention modes and serial/batched prefill.

The [November 30 results](validation-results/vista-cache-model-20261130/README.md) include passing model-backed checks and memcheck, with eight logged near ties. The model-free checks passed memcheck, racecheck, and synccheck. All ten fixed-control runs produced identical tokens and measured a 0.54% throughput gain. Continuous comparisons retained token differences with different prefill groups, so full continuous-run equivalence remains unresolved.
