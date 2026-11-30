# Final report requirements and submission checks

Checked against `report-skeleton.md`, `ProjectReport-379K.pdf`, and the user's
professor announcement on November 30, 2026. The announcement excludes
references from the 10-page limit; we use that stricter interpretation and
keep all main sections/figures before references. The PDFs are candidates for
team review, not a Canvas submission.

## Required content

| Requirement | Where addressed | Status / limitation |
| --- | --- | --- |
| Seven headings in the required order | `report/paper.tex` inputs | Implemented |
| Plain-language opening and verbatim proposal criterion | Summary; Against the proposal | Implemented; numerical criterion marked partly met |
| Architecture, both CPU threads, queue, GPU and buffers; readable in grayscale | What we built, architecture figure | Vector black-and-white diagram |
| CPU/GPU division, copies, waits and overlap limits | What we built; Performance phase figures | Explicit single stream; no unsupported overlap percentage |
| Shared-data safety table | What we built | Queue lock, join ordering, single owners, immutable weights |
| Decisions, rejected alternatives and scope changes | What we built | Fixed slots, one owner, per-GPU preset; paging not implemented |
| Reference/tolerance, tests/CI, known limitations | Correctness | Fixed BF16 failures, near ties and failed continuous repeats retained |
| ThreadSanitizer and GPU sanitizer inputs/machines/results | Correctness table; evidence links | Recorded runs identified; CI is CPU-only |
| Method table, flags, timers, runs and thread placement | Performance 4.1 | No application affinity; ladder 3 runs, sweeps 1/point |
| Single/multithread CPU baselines and CPU scaling | Performance 4.2, scaling figure | **Instructor-approved substitution**, confirmed by Tu Nov. 30: GPU baselines/slot scaling. Do not call these CPU results |
| Problem-size figure | Context-scaling figure | Same GH200 engine, original/fast attention, 16 requests |
| End-to-end phases, copies, waits and overlap | Phase accounting + Nsight timeline | Trace is a labeled profiling control; input-thread exclusive time/overlap was not measured |
| CPU/GPU analysis and bottleneck evidence | Performance 4.4 | Host-overhead experiment, Nsight SM/warp metrics, effective bandwidth correctly labeled |
| One optimization from symptom through bottleneck shift | Performance 4.5 | Attention bottleneck shifts to projections. New fusion has no new bottleneck-shift profile |
| Proposal risk rows and added risks | Against the proposal | All five original risk wordings retained |
| Every member's name/EID and owned work | Title; Team and process 6.1 | From proposal; evidence references included |
| One four-role table per member | Team and process 6.2 | **Members must confirm** role descriptions, especially Aaron/Rayaan planning records |
| Actual PR/CI/process discussion and retrospective | Team and process 6.3–6.4 | Eight explicit merged PRs visible; no invented reviewer approvals or issue board |
| Reproduction, model revision, scripts, figure commands and licenses | Section 7; report README | Exact commands and evidence sources recorded |
| Rebuilt PDF page count and visual QA | Generated document validation | Verified: 10 main pages + 1 references page; presentation: 18 slides |

## Remaining team actions before submission

1. Each member reads and confirms/corrects their four-role table. These are
   artifact-based descriptions; Git does not independently prove every
   architecture or planning action.
2. Select the actual submitted tag. `final-review-20261130` is a review
   candidate, not a claim that the team has submitted it.
3. One member follows Section 7 from a fresh clone at that exact tag on Vista,
   records the command log, source/binary/model hashes, and all pass/skip/fail
   statuses. Tu's fresh sparse checkout and passing runs establish source
   evidence for the implementation, but not a final-tag submission rehearsal.
4. Confirm the final PDF has no more than 10 main pages, plus references, and
   upload one team PDF to Canvas by the handout's December 6, 11:59 p.m. deadline.

## Claims that must stay qualified

- 39.3x is the combined scheduling/kernel path versus serial GPU inference.
- 1.80x is continuous versus fixed batching on the November 28 main workload.
- 1.14–1.38x is the RoPE/KV component speedup across shapes/runs.
- 0.54% is a fixed-policy full-model control, cuBLAS fused projections, five pairs.
- Continuous fusion comparisons show no consistent benefit and retain token
  failures with differing prefill groups. The causal numerical diagnosis remains open.
- Fixed BF16 logit tolerance is not universally passed. The FP32 criterion was
  selected after initial results and is a separate characterization.

## Local document verification (November 30)

Both canonical PDFs compile with Tectonic using the cached support bundle.
The report has 10 main pages and one references page; all seven required
headings and all four EIDs were checked in extracted text. All report pages
and all 18 slides were rendered with PDFKit and visually reviewed, including
the grayscale architecture, plots, tables and source notes. The slide build
has no overfull box warnings. The ACM bibliography layout emits a 1.4 pt
vertical-box warning on its references page; visual inspection found no
clipped text or footer collision.

The 10 Python contract tests pass. Production C++/CUDA and CMake source
content remains identical to the validated model-backed revision; no new GPU
run was performed for this documentation update. A clean local-clone PDF
build and CPU checks are recorded as local checks, not an exact-tag Vista
submission rehearsal.
