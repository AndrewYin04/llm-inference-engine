# MSI GTX 1650 Ti validation and scheduler comparison, November 27-28, 2026

Claude Code ran these checks on the team's MSI laptop, an NVIDIA GeForce GTX 1650 Ti
(compute capability 7.5, 4 GB). The source was `main` (`efdbb4f`) plus the
`feature/continuous-batching` changes. [environment.txt](environment.txt) records
the toolchain and the hashes.

This GPU is a correctness and scheduling check, not a performance reference.
Turing tensor cores do not run BF16, so the projections use CUDA cores, and one
decode step takes about 100 ms. Final numbers must come from Vista.

## Checkpoint

The gated `meta-llama` repository could not be downloaded without a Hugging Face
token. The weights came from the public `unsloth/Llama-3.2-1B-Instruct` copy. Its
`model.safetensors` SHA-256, `1ff795ff…538f`, equals the `model_sha256` in the
team's [Vista validation report](../vista-validation-20261110/model-reference.json),
so the weights are byte-identical. Its `config.json` differs from Vista's
(`dfb67fd8…` against `dd3443e5…`) and declares RoPE factor 32 where Vista's
declared 8. The engine now reads the factor from the config, and the Hugging Face
reference reads the same file.

## Correctness

| Check | Result |
| --- | --- |
| CPU runtime tests (11) and Python tests (5) | Passed |
| Runtime tests under ThreadSanitizer, 5 runs | Passed, no reports ([tsan.log](tsan.log)) |
| Executor contracts on the GPU | Passed ([contracts.log](contracts.log)), including 16 active requests, admission while another request decodes, GPU-versus-CPU greedy selection, and CUDA graph replay |
| Compute Sanitizer memcheck of the contracts | 0 errors, 0 bytes leaked ([memcheck.log](memcheck.log): before CUDA graphs were added; [memcheck-final.log](memcheck-final.log): final binary) |
| Hugging Face reference, Vista's two validation requests, 3 steps each | Passed, 6 of 6. Same 6 tokens as Vista; maximum logit error 0.127 to 0.25 ([report](reference-vista-requests.json)) |
| Hugging Face reference, 24 chat prompts of 38 to 60 tokens, 3 steps each | All 72 greedy tokens match. 63 of 72 steps within `rtol=0.02, atol=0.25`; the other 9 have 1 to 12 of 128,256 logits outside, maximum error 0.375 ([report](reference.json)) |

The 9 out-of-tolerance steps are the same kind of discrepancy as the team's open
[long-prefill finding](../vista-long-prefill-20261110/README.md) (maximum error
0.34, every token matching). Their cause is not established. The tolerance was not
changed. The engine's raw logit files (82 MB) were not copied.

## End-to-end text generation

[e2e-text](e2e-text/) holds 24 chat prompts, tokenized with the model's chat
template, run with `--batch-size 16 --warmup --cuda-graphs` under each policy, and
decoded back to text. Generation stopped at EOS or at each request's limit.

| | Fixed | Continuous |
| --- | ---: | ---: |
| Output tokens | 2,548 | 2,548 |
| Output tokens per second | 64.9 | 104.8 |
| p95 request latency (s) | 38.9 | 24.3 |
| Decode steps | 454 | 255 |
| Slot occupancy | 0.35 | 0.62 |

All 24 requests generated identical tokens under both policies; 5 stopped at EOS.
The answers are readable, for example request 0: "A mutex (short for "mutual
exclusion") is a synchronization primitive that allows only one thread to access a
shared resource at a time, preventing concurrent modifications and ensuring data
consistency."

## Scheduler comparison

`python/compare_schedulers.py`, 64 requests, 16 slots, seed 37, 3 fresh-process runs
per policy in alternating order, EOS ignored so both policies generate the same
tokens. Each cell is the median over the 3 runs; per-run values varied by less than 1%.

| Workload | Throughput, fixed → continuous (tokens/s) | Throughput ratio | p95 latency ratio | p95 time to first token (s) | Tokens differing |
| --- | --- | ---: | ---: | --- | ---: |
| [All at start, CUDA graphs](burst-graphs/report.md) | 64.0 → 107.0 | 1.67 | 0.60 | 70.9 → 34.9 | 0 of 64 |
| [All at start, no graphs](burst-no-graphs/report.md) | 64.0 → 106.7 | 1.67 | 0.60 | 71.0 → 35.0 | 0 of 64 |
| [Poisson 0.8/s, CUDA graphs](poisson-0.8-graphs/report.md) | 48.4 → 53.5 | 1.10 | 0.64 | 15.6 → 0.58 | 2 of 64 |

- **All requests at the start.** Both proposal targets are met: 1.67x throughput,
  above 1.25x, and p95 latency at 0.60x, below the 1.25x limit. Continuous batching
  needed 419 decode steps where fixed batching needed 872, and kept 0.82 of the
  slots busy against 0.39.
- **Poisson arrivals.** Requests arrive at about 62 output tokens per second, below
  what either policy can serve, so throughput mostly measures the arrival rate.
  The gain is in latency: with fixed batching (group timeout 0), a request that
  arrives while a group runs waits for the whole group. Continuous batching starts
  it within one decode step. In 2 requests, a different batch composition changed
  BF16 rounding enough to change a greedy token.
- **CUDA graphs.** Graph replay changed throughput by less than 0.3% on this GPU. A
  100 ms decode step is long compared with the cost of its roughly 250 kernel
  launches. The effect should be measured on the GH200, where steps are much shorter.

Each directory holds `requests.json`, every run's JSONL results, summaries and
logs, `summary.json`, `report.md`, and `timeline.svg`. The timeline draws each
request's wait for a slot and its active interval in the last run of each policy.

Reproduce from the repository root on the MSI:

```sh
export LD_LIBRARY_PATH=$HOME/cuda-13.2/lib
python3 python/compare_schedulers.py --model models/Llama-3.2-1B-Instruct \
  --engine build-msi/inference --requests 64 --repeats 3 --cuda-graphs --output results/msi/burst-graphs
```
