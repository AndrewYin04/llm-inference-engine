# Vista full-model smoke test — November 10, 2026

Evidence source: Rayaan's Vista terminal output and the original JSON/JSONL
artifacts copied back from Vista. Codex did not execute the remote run. Local
verification confirmed all 21 kernel comparisons passed, the corrected loader,
CUDA kernel, and Python reference hashes match the local committed source, and
the generation files consistently record two requests and 72 output tokens.

## Configuration and correction

- GPU: NVIDIA GH200 120GB, as reported by the inference executable.
- Model: `meta-llama/Llama-3.2-1B-Instruct`, downloaded with requested revision
  `898999bd25b40516fce5a5b8f0948f4c81c650bc`.
- Scheduler: fixed batching, batch size 2, serial prefill, greedy generation.
- Vista checkout previously reported `084200f`; three files were transferred
  directly from the local correction committed as `c411fce`. The remote Git HEAD
  alone therefore does not identify the corrected source used in this run.
- Loader, CUDA RoPE math, and kernel reference changed from factor 32 to factor 8
  to match the downloaded checkpoint. Other RoPE parameters were unchanged.
- The rebuild recompiled both CUDA source files successfully.
- Corrected reference check reported `passed` for
  `results/kernels-rope8-fixed-20261110-142711.json`.
- Earlier factor-32 reports remain historical evidence for those fixtures;
  they do not validate the factor-8 checkpoint configuration.

## Observed generation

| Request | Prompt | Output limit | Observed result |
| --- | --- | --- | --- |
| 1 | What is the capital of France? Answer in one sentence. | 32 | "The capital of France is Paris."; 8 output tokens including EOS; stopped at EOS |
| 2 | Explain what a mutex does in two sentences. | 64 | Coherent explanation; stopped at the 64-token limit mid-sentence |

Request 2's decoded output:

> A mutex (short for "mutual exclusion") is a synchronization primitive that allows only one thread to access a shared resource at a time, preventing multiple threads from interfering with each other. By locking a mutex, a thread can ensure that its operations on a shared resource are atomic and thread-safe, preventing data corruption or other

This is model-generated text, not a reviewed technical definition. In particular,
a mutex protects shared data only when participating threads follow the locking
protocol.

## Reported summary

| Metric | Value |
| --- | --- |
| Status | completed |
| Requests | 2 |
| Output tokens | 72 |
| Processing elapsed | 520.641497 ms |
| Model load | 1504.297449 ms |
| Output throughput | 138.29093611414535 tokens/s |
| p95 total request latency | 520.604857 ms |
| First-request prefill | 269.824414 ms |
| Second-request prefill | 2.494027 ms |

This single run has no controlled warm-up or repetition. The first prefill was
much slower than the second; its cause has not been profiled. With two requests,
the reported p95 is the slower request's latency. These observations establish
end-to-end generation, not a representative performance benchmark or speedup.

## Original files retained

This directory includes `prompts.json`, `requests.json`, `results.jsonl`,
`results.jsonl.summary.json`, and `answers.jsonl` from Vista's
`results/model-20261110-142149/`, plus the corrected kernel report named above. Source/binary hashes in that
report help identify the tested build despite the direct source-file transfer.

Subsequent full-model PyTorch comparison, executor contracts (including the full
sequence limit), and sanitizer runs passed; see the
[full validation record](../vista-validation-20261110/README.md). Controlled
performance evaluation and profiling remain pending.
