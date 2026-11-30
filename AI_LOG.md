# AI assistance

On October 13, 2026, Codex helped diagnose a mismatch between the downloaded
checkpoint's RoPE factor (8) and the baseline's hardcoded factor (32). Codex
updated the loader, CUDA math, and Python kernel reference together in `c411fce`;
all nine Python unit tests passed locally. Rayaan rebuilt and ran the corrected
kernel references and full-model generation on Vista, supplying passing output
and a two-request generation transcript. Codex updated the README and recorded
that transcript with its provenance and validation limits. A direct artifact
transfer could not authenticate to TACC; original files still require transfer
by the user. Full-model numerical agreement and performance improvements are
not claimed.

On October 5, 2026, OpenAI Codex helped implement the basic inference branch. This included the C++ request runner, CUDA executor and operations, Python preparation and reference tools, tests, build configuration, and documentation. The implementation adapts the Tiny-vLLM sources identified in `THIRD_PARTY.md`.

The user requested a small, readable implementation and tests of public contracts. AI assistance does not establish correctness or student understanding. CPU checks were run locally. CUDA compilation, numerical model checks, Compute Sanitizer, and GPU profiling still require a class GPU run. Students must review and understand the code before submission and apply any assignment-specific disclosure format.

On October 9, 2026, OpenAI Codex reviewed the locally cloned implementation through `5fc56fe`, expanded the root README with status, code navigation, and proposal-based ownership, and wrote `docs/tu-attention-plan.md`. The queue/runtime C++ tests were compiled directly with the local C++20 compiler and passed; all nine Python unit tests passed. CMake and CUDA were unavailable in this review environment. No numerical GPU validation or performance result was produced, and no engine implementation was changed. A network pull failed because GitHub DNS resolution was unavailable; the review used the remote-tracking branch included in the user's fresh clone.

Later on October 10, 2026, OpenAI Codex documented the Vista shared workspace in `docs/vista-shared-workspace.md` and linked it from the README. The path, group, charge code, and observed permissions came from Tu's supplied TACC output; access and GPU-session instructions were checked against official TACC documentation. Codex did not access TACC or verify a second teammate's access, model download, or GPU allocation. The user explicitly requested committing and pushing these documentation changes.

Later, Rayaan copied the original corrected kernel report and model generation
artifacts locally. Codex verified their JSON structure, successful kernel status,
matching hashes for the three corrected source files, and consistent generation
counts and token arrays, then committed the artifacts and updated their provenance
notes. The model-backed executor and full-model reference checks remain pending.

At the end of the October 15 session, Rayaan copied the executor contracts,
full-model reference report and raw outputs, GPU sanitizer logs, CPU ThreadSanitizer
log, and environment record. Codex verified report status, all source hashes in
the model report, input hash, and JSON structure; the full-model report contains
six passing comparisons and six matching greedy tokens. Codex updated current
validation status and added a standard-library repeated-run benchmark harness
and next-session profiling instructions. The harness CLI and Python unit tests
were checked locally; the harness, profiling, and repeated benchmarks have not
yet run on the GPU. Remote runs were performed by Rayaan, not Codex.

For Tu's checkpoint preparation on October 16, 2026, OpenAI Codex fetched the newer `feature/inference-baseline` at `69f95d7` and added work on `feature/tu-attention-checkpoint`. It added a model-free CUDA attention/cache demo, deterministic fixtures and an independent scalar CPU reference, analytic CPU tests, CMake targets, and run instructions. This exercises the fixed-cache kernels without changing production inference math. The fixture/reference and runtime C++ tests compiled directly with C++20 and strict warnings and passed; all four current Python unit tests passed. The demo's host-side C++ syntax was checked using temporary CUDA declarations, which does not validate nvcc or actual CUDA headers. CUDA compilation, GPU numerical validation, sanitizer checks, and measurements remain pending a Vista run. No GPU speedup is claimed. The previously documented shared-workspace guide was carried onto this branch from `d95c183` and updated to reference the newer branches.

On October 19, 2026, OpenAI Codex implemented the dependency-free Inference Observatory on `feature/visual-demo`, based on the user's request for a visual checkpoint demo and approval to begin with Rayaan's committed run. It includes recorded execution playback, generated answers revealed at recorded completion, coarse request phases and logical occupancy, measured attention-case exploration, a deterministic fixed/continuous admission illustration, evidence links, local replay-bundle import/export, and a presentation guide. The generated browser dataset copies Rayaan's generation evidence at `1b7c5d6` and Tu's existing checkpoint evidence; the original GPU kernels and scheduler were not modified or rerun. The simulator explicitly omits prefill and hardware costs and supplies no GPU speedup claim. The full-model and component experiments retain their separate branch/cache provenance.

Validation: all six Node tests passed (recorded phase boundaries, completion-only token accounting, next-iteration replacement, equal-length workload behavior, request/token conservation, invalid-input rejection); all four Python artifact tests passed (offline JS/JSON agreement, exact source generation evidence, exact attention evidence/hash, local asset completeness). JavaScript syntax checks and `git diff --check` passed. The sandbox denied local HTTP server binding and browser-provider access was unavailable. Native Chrome access subsequently recovered; the dashboard loaded successfully from disk. Browser checks covered all four views, reset hiding future answers, next-event admission at the recorded boundary, timed playback advancing, attention-case selection updating details, and scheduler iteration stepping updating replacement/queue state. A desktop screenshot was inspected. Import/export, full screen, and narrow-screen layout were not browser-tested. Private Sites registration succeeded, but source synchronization/publication failed because `git.chatgpt-team.site` could not resolve in the sandbox. No hosted deployment is claimed. The offline source remains usable by opening `demo/dist/index.html`; a presentation rehearsal is recommended. The hosting manifest contains only Site identity/configuration, with no credential.


For the prefill-timing clarification, Codex inspected the generation branch's constructor, request timer boundaries, prefill executor, and synchronous output readback. CUDA setup/cuBLAS handle creation/model loading occur outside the request timers. The dashboard now describes prefill as a measured host wall-clock call, hatches the unwarmed first call, and explicitly states that possible first-use overhead was not diagnosed or separated. The builder adds timing-protocol metadata; durations are unchanged. NVIDIA's primary lazy-loading documentation was consulted as support for the warmup hypothesis, not as evidence of this run's cause. No GPU experiment or overhead estimate was performed.


Codex updated the Inference Observatory with Rayaan’s scheduling evidence from `8f65d4a` and text transcript from `a969277`. The replay reconstructs four logical slots from the eight-request timing CSV, highlights the roughly 468 ms wait, and opens an illustrative policy comparison using the recorded token counts as budgets. The separate eight-prompt answers retain their own provenance. No inference or GPU profiling was rerun.

During the later October 25 GPU session, Rayaan supplied a longer-prompt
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

On October 28–30, 2026, Claude Code (Anthropic, Claude Opus 5.5) implemented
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

On November 1–6, 2026, at Andrew's request to finish the project including the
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

Later on November 13–21, 2026, Andrew submitted three Vista jobs (1176854,
1176902, 1177672) running `scripts/run_suite.sh`, archived their output in
`docs/validation-results/vista-gh200-20261128/`, and Claude Code analyzed
them. From the first run's results Claude made the contract and mode tests
accept BF16 near ties under teacher forcing, limited cuBLASLt algorithm tuning
to decode shapes, made `--preset optimized` choose projection kernels by
compute capability with GPU argmax on both, and restructured the benchmark
ladder; it validated each change on the GTX 1650 Ti before the next Vista job.
It merged `feature/visual-demo` (including Tu's attention checkpoint), ported
Tu's attention fixture to the current kernel signatures with a
`--kernel naive|fast` option, and added it to the suite. A Claude subagent
extended the Inference Observatory demo with the measured GH200 replays, the
optimization ladder, and kernel timings. Claude then regenerated the report
tables from the GH200 and GTX 1650 Ti results and rewrote the evaluation,
abstract, conclusion, and slides (restyled after the team's midpoint deck).
Teammates should review the report's statements about their areas.


On November 30, 2026, OpenAI Codex updated stale branch, validation, prefill and ownership documentation at Tu's request. It added `python/cache_budget.py`, standard-library unit tests, and a reproducible logical KV-capacity report derived from the existing GH200 attention fixture (source hash included). The analysis separates live prefixes, inactive slots, active-slot tails, and hypothetical page payload/tails. Paging is not implemented; no new GPU execution, allocator reduction, memory-traffic measurement or speedup is claimed. Seven Python tests, the CPU attention fixture/reference and runtime tests passed locally. The generated JSON was reproduced exactly. Tu supplied `tu@utexas.edu` as the GitHub-linked email; the repository's future commit identity was set to Tu Duong with that email. The team confirmed its existing division of work.

On November 30, 2026, OpenAI Codex prepared `feature/tu-cache-followup` at Tu's request: long-to-short slot-reuse contracts with fresh-engine references and live-neighbor checks; opt-in RoPE/KV-store fusion preserving in-place Q/K and BF16 rounding; graph invalidation when toggling fusion; model-free full-cache/QKV/attention comparisons with paired CUDA-event samples; and a paired end-to-end experiment plus Vista runner. The optimized preset remains unchanged. Ten Python tests passed, including fake-engine orchestration and rejection of mismatched/incomplete outputs; the existing CPU runtime and scalar attention-reference tests passed. Changed C++ host entry points passed strict syntax checks, and the shell runner passed `bash -n`. No CUDA compiler/device is available locally: nvcc compilation, new GPU correctness, graph behavior, sanitizer checks and speedups remain unverified pending Tu's Vista execution. Paging remains an optional extension, with the existing capacity analysis as its motivation. Vista allocation instructions were checked against TACC's official guide. These are prepared experiments, not new GPU results.


While Tu awaited model access on November 30, Codex added `cache_fusion --reuse-only`: a model-free clean-versus-stale cache comparison, independent host append-address checks, packed causal attention and reordered decode appends across both attention and fusion variants, with an explicit distinct-tail negative control. This simulates kernel-level reuse and does not test `Engine::release`. The default timed experiment and production kernels are unchanged. Ten Python tests passed, shell syntax passed, and the updated host C++ test source passed syntax checking with temporary CUDA declarations (not real CUDA headers, nvcc or linking). The new mode still needs a Vista GPU run. Codex documented Tu's supplied six-case timing and sanitizer terminal summaries with their provenance and missing raw-artifact limits; it did not rerun or independently retrieve those results.


After Tu pulled artifact commit `99b3411` locally, Codex reviewed all 11 JSON reports (six-case fusion checks/repeats and four-case stale-tail checks), six clean sanitizer summaries, and source manifests against the recorded revisions `3e9f7cd` and `24cc585`. All recorded source hashes matched their respective revisions; binaries were unavailable for independent verification. Codex recomputed the medians and speedups from the 31 saved samples for each of 24 unsanitized timing cases and updated evidence/status documentation. Tu separately supplied terminal output of a passing full CUDA build, all three CTest suites, and both independent attention fixtures; those newer raw logs have not yet been copied locally. No new GPU execution was performed by Codex, and model-backed validation/performance remains pending.


Tu reported passing model-backed contracts and memcheck on November 30, with eight logged batched near ties and zero memory errors. The first end-to-end experiment stopped on a token mismatch in the third fused fresh process at one slot, after five preceding runs matched exactly. Codex added optional shared projection-backend and slot-count controls to the Python experiment runner, plus durable first-divergence diagnostics, preserving the strict equality gate and the default preset. Ten Python tests passed, including control flag forwarding and failed-report diagnostics with a fake engine. cuBLASLt autotuning is an unconfirmed hypothesis; no causal finding, fix or end-to-end performance result is claimed. Changes were made in a separate worktree to preserve the user's main checkout.


The expanded fixed-projection experiment still failed at 16 slots after completing 1/4-slot comparisons. Tu supplied a prefill-group diagnostic showing request 47 was prefilling with request 46 in one run and alone in another, confirming differing admission shapes as a confound. Codex added a fixed-policy control to the runner while retaining continuous as the default, fixed token equality, and explicit policy metadata. Ten Python tests passed, including forwarded policy flags using a fake engine. This is preparation for a controlled measurement, not a confirmed numerical diagnosis or GPU result.


Codex pulled model artifact commit `98e8a2e` and reviewed contracts, clean model-backed memcheck, all 45 inference outputs and summaries, workload hashes, configuration flags, and completed paired measurements. It independently recomputed saved medians/ranges and checked exact tokens in completed comparison groups. It also confirmed different prefill grouping signatures in the failed continuous 16-slot comparison and identical groups across all ten fixed-control runs. Evidence documentation records the small fixed-control gain (about 0.54%), noisy/negative four-slot continuous result, qualified numerical passes and unresolved continuous token variation. The review did not execute CUDA, independently verify absent binaries/model blobs, establish a causal numerical diagnosis, or recommend enabling fusion by default.


On November 30, Codex aligned the report/presentation and maintained documentation with the professor's skeleton/handout and 10-page-before-references announcement. Tu confirmed instructor approval to substitute GPU baselines and slot scaling for CPU-only baselines/thread scaling. The report now follows all seven headings, quotes the proposal criterion, marks numerical agreement partly met, adds shared-data/decision/risk/team-role/reproduction evidence, and incorporates reviewed cache results and failures. New reproducible figures read committed GH200 summaries and SQLite traces; graph spans and direct copies/kernels are distinguished, and sweep points are correctly labeled as one run rather than three. Existing Beamer style and editable TeX were preserved; two cache-result slides were added. Tectonic builds produced 10 main report pages plus one references page and 18 slides, rendered and visually reviewed with PDFKit. Ten Python tests passed. No implementation or GPU result was changed; the optimized preset remains unchanged. Team role confirmations and exact submitted-tag Vista rehearsal remain team sign-offs, not claims of completed submission.
