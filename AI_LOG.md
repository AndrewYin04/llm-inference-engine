# AI assistance

On November 6, 2026, Codex helped diagnose a mismatch between the downloaded
checkpoint's RoPE factor (8) and the baseline's hardcoded factor (32). Codex
updated the loader, CUDA math, and Python kernel reference together in `c411fce`;
all nine Python unit tests passed locally. Rayaan rebuilt and ran the corrected
kernel references and full-model generation on Vista, supplying passing output
and a two-request generation transcript. Codex updated the README and recorded
that transcript with its provenance and validation limits. A direct artifact
transfer could not authenticate to TACC; original files still require transfer
by the user. Full-model numerical agreement and performance improvements are
not claimed.

On October 20, 2026, OpenAI Codex helped implement the basic inference branch. This included the C++ request runner, CUDA executor and operations, Python preparation and reference tools, tests, build configuration, and documentation. The implementation adapts the Tiny-vLLM sources identified in `THIRD_PARTY.md`.

The user requested a small, readable implementation and tests of public contracts. AI assistance does not establish correctness or student understanding. CPU checks were run locally. CUDA compilation, numerical model checks, Compute Sanitizer, and GPU profiling still require a class GPU run. Students must review and understand the code before submission and apply any assignment-specific disclosure format.

On October 29, 2026, OpenAI Codex reviewed the locally cloned implementation through `5fc56fe`, expanded the root README with status, code navigation, and proposal-based ownership, and wrote `docs/tu-attention-plan.md`. The queue/runtime C++ tests were compiled directly with the local C++20 compiler and passed; all nine Python unit tests passed. CMake and CUDA were unavailable in this review environment. No numerical GPU validation or performance result was produced, and no engine implementation was changed. A network pull failed because GitHub DNS resolution was unavailable; the review used the remote-tracking branch included in the user's fresh clone.

Later on November 3, 2026, OpenAI Codex documented the Vista shared workspace in `docs/vista-shared-workspace.md` and linked it from the README. The path, group, charge code, and observed permissions came from Tu's supplied TACC output; access and GPU-session instructions were checked against official TACC documentation. Codex did not access TACC or verify a second teammate's access, model download, or GPU allocation. The user explicitly requested committing and pushing these documentation changes.

Later, Rayaan copied the original corrected kernel report and model generation
artifacts locally. Codex verified their JSON structure, successful kernel status,
matching hashes for the three corrected source files, and consistent generation
counts and token arrays, then committed the artifacts and updated their provenance
notes. The model-backed executor and full-model reference checks remain pending.

At the end of the November 10 session, Rayaan copied the executor contracts,
full-model reference report and raw outputs, GPU sanitizer logs, CPU ThreadSanitizer
log, and environment record. Codex verified report status, all source hashes in
the model report, input hash, and JSON structure; the full-model report contains
six passing comparisons and six matching greedy tokens. Codex updated current
validation status and added a standard-library repeated-run benchmark harness
and next-session profiling instructions. The harness CLI and Python unit tests
were checked locally; the harness, profiling, and repeated benchmarks have not
yet run on the GPU. Remote runs were performed by Rayaan, not Codex.

During the later November 10 GPU session, Rayaan supplied a longer-prompt
reference failure and copied its reports locally. Codex verified 23 of 24 logit
comparisons passed, all 24 selected tokens matched, and isolated engine logits
were identical to the combined run. Codex added a full-versus-split HF diagnostic;
Rayaan ran it and supplied path-dependent differences in both implementations.
The cause remains unresolved and tolerances were not changed. Codex also rendered
a midpoint scheduling figure from Rayaan's successful eight-request timing table,
explicitly labeling the CSV as transcribed evidence rather than original JSONL.
The figure shows request intervals, not exclusive GPU timing. The diagnostic CLI
and nine existing Python unit tests passed locally.

Rayaan subsequently supplied terminal output for an eight-prompt midpoint text
generation demo. Codex retained the original supplied terminal paste and extracted
the prompts, summary, and readable answer transcript, labeling their provenance.
The eight reported token counts sum to 466; six requests stopped at EOS and two
at the output limit. No original Vista tokenized-input or JSONL files were supplied
for this demo, and no new numerical validation or repeated benchmark is claimed.

On November 27-28, 2026, Claude Code (Anthropic, Claude Opus 5.5) implemented
the continuous-batching scheduler and its evaluation at Andrew's request: the
shared fixed/continuous scheduler loop, timed arrivals, the fixed-group timeout,
`--ignore-eos`, GPU greedy selection, the packed index upload, optional CUDA
graph replay of decode steps, in-process warm-up, latency percentiles and slot
occupancy in the summary, `python/compare_schedulers.py`, and new runtime,
executor, and Python tests. It removed the compute-capability 8.0 minimum at
Andrew's request, made the RoPE factor come from `config.json`, and ran the
Hugging Face reference in a child process so that both fit on a 4 GB GPU.
Claude built and ran everything on the team's GTX 1650 Ti laptop with a public
copy of the checkpoint whose weights match the Vista SHA-256; see
`docs/validation-results/msi-gtx1650ti-20261127/`. The changes touch kernel
launch signatures and the output path owned by other members; they should
review them. No Vista run or Nsight profile was made.

On November 28, 2026, at Andrew's request to finish the project including the
other members' parts, Claude Code (Anthropic) implemented the optimized kernels
in every proposal area: Tu's grouped-query attention and vectorized KV store;
Aaron's fused residual + RMSNorm, single-launch RoPE, and vectorized SiLU;
Rayaan's fused and cuBLASLt projections, custom decode GEMM, and fused
logits + argmax; and Andrew's batched prefill with its packing kernel. It made
every optimization a run-time switch with the original kernels as defaults,
and wrote `kernel_bench`, `engine_contract --modes`, `kernel_reference.py`,
`precision_study.py`, `bench_suite.py`, `report_tables.py`,
`scripts/run_suite.sh`, the Vista runbook, the final report draft
(`report/paper.tex`), and the slides (`report/slides.tex`). Everything was
built and run on the team's GTX 1650 Ti; the FP32 precision study ran on
Andrew's laptop CPU. The tolerance criterion in the precision study was chosen
after seeing the first measurement. The contributions section of the report
lists the proposal's ownership; each member must confirm or correct it and
review the code in their area, since an AI wrote it. No Vista run was made.
