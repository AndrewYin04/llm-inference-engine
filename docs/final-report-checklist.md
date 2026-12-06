# Final report checklist

The report follows the seven headings in `ProjectReport-379K.pdf` and `report-skeleton.md`. The skeleton allows ten pages plus appendices. This revision targets ten pages including references so it fits that limit without relying on a separate reference allowance. One team PDF is due December 6 at 11:59 p.m.

## Content

| Requirement | Location and remaining check |
| --- | --- |
| Summary and proposal criterion | Summary; numerical target is partly met |
| Architecture and shared data | What we built; both CPU threads, queue, buffers, GPU, and ownership |
| Design choices and alternatives | What we built; fixed slots, one engine owner, per-GPU preset, paging deferred |
| Correctness and limitations | Correctness; tolerances, BF16 failures, near ties, continuous-run mismatches |
| Tests and sanitizers | Correctness; distinguish CPU CI from separately recorded GPU runs |
| Experiment method | Performance covers model, flags, timers, hardware and runs. CPU reference uses OpenMP placement, while the engine does not pin its two host threads |
| Baselines and scaling | Performance includes one-thread and multithreaded FP32 CPU inference, GPU inference and CPU scaling with an ideal line |
| Problem-size effect | Prompt-length sweep compares CPU with one and 32 threads against the GPU engine |
| CPU/GPU time and bottlenecks | Performance includes the optimized-preset Nsight trace, overlapping waits, CPU perf and Nsight Compute results, and the attention-to-projection bottleneck shift |
| Proposal results and risks | Against the proposal; retain the original risk wording and numerical failure |
| Team work | Team and process; all four names/EIDs, owned work, four-role tables, actual workflow, and retrospective |
| Reproduction and sources | Reproducing; model revision, commands, figure generation, licenses, and attribution |

## Before submission

1. Each member confirms or corrects their role table, especially descriptions of planning and management work
2. Choose the submitted revision or tag. `final-review-20261130` identifies the cache experiment review and is not a submission record
3. Reproduce Section 7 from a fresh Vista checkout at the submitted revision and retain the command log, source/model/binary identity, and pass/skip/fail results
4. Rebuild and inspect every PDF page. Confirm no more than 10 pages including references before appendices, legible figures and tables, and working source links
5. Upload one team PDF to Canvas

## Results to keep distinct

- **1.80x** is continuous versus fixed batching on the November 28 main workload. **39.3x** combines scheduler and kernel improvements over serial GPU inference
- The main ladder uses three-run medians. CPU scaling and prompt-size points use three runs. The full 64-request single-thread CPU point has one run. Slot, context, and load sweeps use one run per point
- **1.14–1.38x** is the cache-fusion component gain. **0.54%** is the fixed-policy full-model gain with cuBLAS fused projections over five pairs
- Continuous fusion comparisons retain token failures with different prefill groups. The cause remains unresolved
- Some steps fail the original fixed BF16 tolerance. The FP32 study was selected afterward and is a separate characterization
- The main Nsight trace measures the optimized preset with graphs enabled. Its CPU synchronization waits overlap GPU activity and must not be added to kernel time. Remaining host wall time is not a measure of exclusive CPU computation
- The optional cache code is on `feature/tu-cache-followup`; its results in the report do not mean the main engine includes it
