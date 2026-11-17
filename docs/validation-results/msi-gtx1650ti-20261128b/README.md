# GTX 1650 Ti, second run (November 28, 2026)

`scripts/run_suite.sh` on the team's MSI laptop (GeForce GTX 1650 Ti, Turing,
compute capability 7.5, 4 GB, CUDA 13.2), after the GH200 run showed that the
best projection and output kernels depend on the GPU. Commands:

```sh
export PATH=$HOME/cuda-13.2/bin:$PATH LD_LIBRARY_PATH=$HOME/cuda-13.2/lib64
scripts/run_suite.sh --model models/Llama-3.2-1B-Instruct --arch 75 \
  --python .venv/bin/python --stages STAGES --out results/msi/NAME
```

| Folder | Commit | Stages | Result |
| --- | --- | --- | --- |
| `validation/` | a55f8cf | env, build, cpu, contracts, modes, kernel-ref, model-ref, sanitizers, kernel-bench | contracts and modes pass with 0 near ties; 72/72 tokens match Hugging Face. kernel-ref, kernel-bench, and the kernel half of sanitizers FAIL because `LD_LIBRARY_PATH` was unset (`libcudart.so.13` not found); memcheck over the contracts reports 0 errors |
| `kernels/` | a55f8cf | build, kernel-ref, sanitizers, kernel-bench | all PASS with the library path set; memcheck, racecheck, synccheck 0 errors |
| `suite/` | GPU-argmax preset | env, build, contracts, suite (full profile) | all PASS; 3,832 s |

Kernel-reference tensors (`*.data`), raw engine logits, and Hugging Face
outputs were left on the laptop; the JSON verdicts are here.

The FP32 precision study needs about 12 GiB of GPU memory and does not run on
this 4 GB card; the study in
[the first MSI record](../msi-gtx1650ti-20261128/precision-study.json) ran
on the CPU.

## Headline numbers (`suite/bench/report.md`)

| Configuration | Tokens/s | vs serial-naive |
| --- | ---: | ---: |
| serial-naive | 50.2 | 1.00 |
| continuous-naive | 102.6 | 2.04 |
| +cuda-graphs (cuBLASLt, GPU argmax) | 126.3 | 2.52 |
| custom-gemm | 253.4 | 5.05 |
| custom-fused-output | 248.9 | 4.96 |
| preset-optimized | 253.5 | 5.05 |

Scheduler effect, continuous over fixed batching: 1.64x throughput at 0.61x
p95 latency with the original engine; 1.13x at 0.90x with the optimized one.
