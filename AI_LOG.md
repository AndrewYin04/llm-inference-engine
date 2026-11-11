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

For Tu's checkpoint preparation on November 10, 2026, OpenAI Codex fetched the newer `feature/inference-baseline` at `69f95d7` and added work on `feature/tu-attention-checkpoint`. It added a model-free CUDA attention/cache demo, deterministic fixtures and an independent scalar CPU reference, analytic CPU tests, CMake targets, and run instructions. This exercises the fixed-cache kernels without changing production inference math. The fixture/reference and runtime C++ tests compiled directly with C++20 and strict warnings and passed; all four current Python unit tests passed. The demo's host-side C++ syntax was checked using temporary CUDA declarations, which does not validate nvcc or actual CUDA headers. CUDA compilation, GPU numerical validation, sanitizer checks, and measurements remain pending a Vista run. No GPU speedup is claimed. The previously documented shared-workspace guide was carried onto this branch from `d95c183` and updated to reference the newer branches.

On November 10, 2026, OpenAI Codex implemented the dependency-free Inference Observatory on `feature/visual-demo`, based on the user's request for a visual checkpoint demo and approval to begin with Rayaan's committed run. It includes recorded execution playback, generated answers revealed at recorded completion, coarse request phases and logical occupancy, measured attention-case exploration, a deterministic fixed/continuous admission illustration, evidence links, local replay-bundle import/export, and a presentation guide. The generated browser dataset copies Rayaan's generation evidence at `1b7c5d6` and Tu's existing checkpoint evidence; the original GPU kernels and scheduler were not modified or rerun. The simulator explicitly omits prefill and hardware costs and supplies no GPU speedup claim. The full-model and component experiments retain their separate branch/cache provenance.

Validation: all six Node tests passed (recorded phase boundaries, completion-only token accounting, next-iteration replacement, equal-length workload behavior, request/token conservation, invalid-input rejection); all four Python artifact tests passed (offline JS/JSON agreement, exact source generation evidence, exact attention evidence/hash, local asset completeness). JavaScript syntax checks and `git diff --check` passed. The sandbox denied local HTTP server binding and browser-provider access was unavailable. Native Chrome access subsequently recovered; the dashboard loaded successfully from disk. Browser checks covered all four views, reset hiding future answers, next-event admission at the recorded boundary, timed playback advancing, attention-case selection updating details, and scheduler iteration stepping updating replacement/queue state. A desktop screenshot was inspected. Import/export, full screen, and narrow-screen layout were not browser-tested. Private Sites registration succeeded, but source synchronization/publication failed because `git.chatgpt-team.site` could not resolve in the sandbox. No hosted deployment is claimed. The offline source remains usable by opening `demo/dist/index.html`; a presentation rehearsal is recommended. The hosting manifest contains only Site identity/configuration, with no credential.


For the prefill-timing clarification, Codex inspected the generation branch's constructor, request timer boundaries, prefill executor, and synchronous output readback. CUDA setup/cuBLAS handle creation/model loading occur outside the request timers. The dashboard now describes prefill as a measured host wall-clock call, hatches the unwarmed first call, and explicitly states that possible first-use overhead was not diagnosed or separated. The builder adds timing-protocol metadata; durations are unchanged. NVIDIA's primary lazy-loading documentation was consulted as support for the warmup hypothesis, not as evidence of this run's cause. No GPU experiment or overhead estimate was performed.


Codex updated the Inference Observatory with Rayaan’s scheduling evidence from `8f65d4a` and text transcript from `a969277`. The replay reconstructs four logical slots from the eight-request timing CSV, highlights the roughly 468 ms wait, and opens an illustrative policy comparison using the recorded token counts as budgets. The separate eight-prompt answers retain their own provenance. No inference or GPU profiling was rerun.
