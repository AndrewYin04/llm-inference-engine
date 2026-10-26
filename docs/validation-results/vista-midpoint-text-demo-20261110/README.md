# Eight-prompt midpoint text-generation demo

Rayaan ran the standalone C++/CUDA engine on Vista, using short prompts, fixed
batch size 4, serial prefill, and greedy generation. The encode, inference, and
decode commands completed successfully.

| Metric | Reported value |
| --- | --- |
| GPU | NVIDIA GH200 120GB |
| Requests | 8 |
| Generated tokens | 466 |
| Processing time | 1,037.024485 ms |
| Model load time, measured separately | 499.199 ms |
| Output throughput | 449.36258182949274 tokens/s |
| p95 total request latency | 1,036.99559 ms |
| Ended at EOS | 6 requests |
| Ended at output-token limit | 2 requests |

## Presentation transcript

See [demo-transcript.txt](demo-transcript.txt) for all eight prompts, answers,
generated-token counts, and finish reasons. Topics include Paris, mutexes, CPU,
GPU, arithmetic, caching, RAM, and race conditions.

The CPU/GPU explanation and race-condition example reached their 128-token
limits and were truncated. Answers are preserved model-generated text, not
reviewed technical definitions. This is an end-to-end functionality demonstration,
not a numerical comparison, model-quality evaluation, or repeated benchmark.

## Evidence provenance

- [terminal-output.txt](terminal-output.txt): original user-supplied terminal paste,
  including earlier diagnostics and the successful demo.
- [prompts-from-transcript.json](prompts-from-transcript.json): extracted from the
  displayed prompt-creation command.
- [summary-from-transcript.json](summary-from-transcript.json): extracted from the
  executable's printed summary.
- [demo-transcript.txt](demo-transcript.txt): readable excerpt of the printed
  answers, preserved without rewriting the model output.

Original Vista `requests.json`, `results.jsonl`, and `answers.jsonl` have not been
copied for this particular run. These extracted files do not replace those raw
artifacts or establish source/binary hashes for this run. Local verification
confirmed eight answer records, token counts summing to 466, six EOS completions,
and two length completions, consistent with the printed summary.

The separate [long-prefill numerical discrepancy](../vista-long-prefill-20261110/README.md)
remains open. This successful short-prompt generation demo does not resolve it.
