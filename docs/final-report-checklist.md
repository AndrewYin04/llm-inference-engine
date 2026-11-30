# Final report checklist

The report must follow the seven headings in `ProjectReport-379K.pdf` and `report-skeleton.md`. The [November 29 announcement](https://utexas.instructure.com/courses/1463025/discussion_topics/5911344) limits the main report to 10 pages, excluding references. One team PDF is due December 6 at 11:59 p.m.

## Content

| Requirement | Location and remaining check |
| --- | --- |
| Summary and proposal criterion | Summary; numerical target is partly met |
| Architecture and shared data | What we built; both CPU threads, queue, buffers, GPU, and ownership |
| Design choices and alternatives | What we built; fixed slots, one engine owner, per-GPU preset, paging deferred |
| Correctness and limitations | Correctness; tolerances, BF16 failures, near ties, continuous-run mismatches |
| Tests and sanitizers | Correctness; distinguish CPU CI from separately recorded GPU runs |
| Experiment method | Performance; model, flags, timers, hardware, runs, and no application affinity |
| Baselines and scaling | Performance; instructor approved GPU baselines and slot scaling instead of CPU inference and CPU-thread scaling, confirmed by Tu November 30 |
| Problem-size effect | Context-length scaling on the same GH200 engine |
| CPU/GPU time and bottlenecks | Performance; phase accounting, host overhead, Nsight trace, and attention-to-projection bottleneck shift |
| Proposal results and risks | Against the proposal; retain the original risk wording and numerical failure |
| Team work | Team and process; all four names/EIDs, owned work, four-role tables, actual workflow, and retrospective |
| Reproduction and sources | Reproducing; model revision, commands, figure generation, licenses, and attribution |

## Before submission

1. Each member confirms or corrects their role table, especially descriptions of planning and management work
2. Choose the submitted revision or tag. `final-review-20261130` identifies the cache experiment review and is not a submission record
3. Reproduce Section 7 from a fresh Vista checkout at the submitted revision and retain the command log, source/model/binary identity, and pass/skip/fail results
4. Rebuild and inspect every PDF page. Confirm no more than 10 main pages plus references, legible figures and tables, and working source links
5. Upload one team PDF to Canvas

## Results to keep distinct

- **1.80x** is continuous versus fixed batching on the November 28 main workload. **39.3x** combines scheduler and kernel improvements over serial GPU inference
- The main ladder uses three-run medians. Slot, context, and load sweeps use one run per point
- **1.14–1.38x** is the cache-fusion component gain. **0.54%** is the fixed-policy full-model gain with cuBLAS fused projections over five pairs
- Continuous fusion comparisons retain token failures with different prefill groups. The cause remains unresolved
- Some steps fail the original fixed BF16 tolerance. The FP32 study was selected afterward and is a separate characterization
- The Nsight trace uses a labeled profiling configuration. It does not measure exclusive input-thread time or a CPU/GPU overlap fraction
- The optional cache code is on `feature/tu-cache-followup`; its results in the report do not mean the main engine includes it
