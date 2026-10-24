# Vista baseline validation — November 10, 2026

These original files were produced by Rayaan on Vista and copied locally. Codex
verified the reports and logs locally; it did not perform the remote GPU runs.

| Check | Evidence | Result and scope |
| --- | --- | --- |
| Full-model comparison | [model-reference.json](model-reference.json) | 2 prompts, 3 steps each; all 6 greedy choices match; no logits outside rtol 0.02 / atol 0.25 |
| Model-backed executor | [contracts](../vista-contracts-20261110/contracts.json) | 6 contract groups passed |
| Full sequence boundary | [limit contracts](../vista-contracts-20261110/contracts-limits.json) | 7 groups passed, including exact 2,048-token prompt-plus-output boundary |
| GPU memory/leaks | [memcheck.log](memcheck.log) | Model-backed contracts passed; 0 errors and 0 bytes leaked |
| GPU shared-memory hazards | [racecheck.log](racecheck.log) | Kernel fixtures: 0 hazards, errors, or warnings |
| GPU synchronization | [synccheck.log](synccheck.log) | Kernel fixtures: 0 errors |
| CPU ThreadSanitizer | [tsan.log](tsan.log) | Queue and runtime suites passed |

The full-model check uses BF16 Hugging Face eager attention on CUDA-enabled
PyTorch 2.8.0+cu129, Transformers 4.56.2, and an NVIDIA GH200. Logits are within
tolerance, not bitwise identical: maximum absolute error across the six
comparisons is 0.25. Both engines consume reference-selected tokens, so the check
uses identical prefixes and does not establish agreement over a long independently
generated sequence. It ignores EOS to exercise the selected steps.

The report's hashes for every recorded source file match the local source at
verification time. Vista's Git HEAD remained `084200f` with three modified source
files transferred directly from correction `c411fce`; Git HEAD alone does not
identify the tested build. The report also retains model, config, binary, and
request hashes. `model_revision` is null because the optional revision sidecar
was absent; the model hash identifies the actual weights tested.

`model-reference.engine.jsonl` retains the raw engine logits;
`model-reference.requests.json` retains reference-selected teacher tokens.
The two sanitizer output JSON files retain numerical kernel outputs; the `.log`
files carry the sanitizer findings. Original paths inside reports refer to
Vista's result directory. [environment.txt](environment.txt) records tool versions
and remote source modifications. Failed initial attempts to find Compute
Sanitizer were followed by successful runs using its installed CUDA-toolkit path.

The full-sequence boundary was tested separately; the memcheck invocation did not
include `--limits`. Sanitizer success applies to exercised code paths and inputs.
Profiling and repeated performance benchmarks have not been run. No throughput
improvement or continuous-batching result is claimed.
