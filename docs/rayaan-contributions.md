# Rayaan Hasan: contribution and history recovery record

Recorded November 30, 2026. This is a retrospective record, not a claim that
this documentation or a new pull request existed earlier in November.

## Preserved original commits

The local `feature/basic-gpu-inference` branch retained the following original
commits attributed to Rayaan. Their author timestamps are November 10, 2026
(UTC−06:00). The local reflog also records their creation that day. The branch
`recovery/rayaan-original-november` preserves those original Git objects and
their ancestry without editing authorship, timestamps, or implementation.

Current `main` contains corresponding cherry-picked commits. Those copies
have different author dates, so the current history alone does not reproduce
the original branch's chronology. This record does not infer why that changed.

| Original commit | Copy on main | Work recorded |
| --- | --- | --- |
| `9101003` | `c011009` | Passing Vista GPU kernel validation |
| `0426c14` | `4ec3966` | Vista build and executor-contract evidence |
| `c411fce` | `083898a` | Checkpoint-compatible RoPE correction across loader, CUDA, and reference |
| `c30c02f` | `697b1be` | Full-model generation and validation limits |
| `b6bd7de` | `2cd053c` | Original model-generation artifacts and corrected kernel reports |
| `1b7c5d6` | `dc5ff09` | Full baseline validation, reference/sanitizer evidence, profiling workflow |
| `8f65d4a` | `1b6eee7` | Scheduling figure and longer-prefill diagnostics |
| `a969277` | `bf04b21` | Eight-prompt midpoint text-generation demonstration |

The original author emails are machine-generated local addresses. They are
preserved here as historical metadata; this document does not establish that
GitHub associates those addresses with Rayaan's account. Commit counts alone
also do not capture paired development, GPU execution, or analysis.

## Supporting evidence

- [Build and kernel validation](validation-results/vista-midterm/).
- [Model generation and corrected kernel reports](validation-results/vista-model-20261110/README.md).
- [Full-model reference and sanitizer evidence](validation-results/vista-validation-20261110/README.md).
- [Longer-prefill discrepancy and diagnostics](validation-results/vista-long-prefill-20261110/README.md).
- [Fixed-batch scheduling demonstration](validation-results/vista-fixed-batch-demo-20261110/README.md).
- [Eight-prompt generation transcript](validation-results/vista-midpoint-text-demo-20261110/README.md).

These artifacts retain their original qualifications. Smoke-test generation
does not establish a repeated performance benchmark, and the longer-prefill
logit discrepancy was not a universal numerical pass.

## Collaborative implementation attribution

The proposal and presentation assign Rayaan the projections and output area:
fused QKV/gate-up, cuBLASLt tuning, a custom decode GEMM, GPU token selection,
and reference checks. Rayaan reports working with partners and states that the
team agrees to recognizing the collaborative contributions.

The existing [AI assistance log](../AI_LOG.md) records that the optimized
implementations were generated with Claude Code through Andrew's workflow.
Those implementation commits use Andrew's author identity. This retrospective
record preserves that provenance; the presentation's ownership table by itself
does not identify which implementation lines each collaborator wrote.
Partners can review this record and add specific paired design, implementation,
testing, or analysis contributions supported by their shared records.

## Reproduce the history check

```sh
git log recovery/rayaan-original-november --author='Rayaan Hasan' \
  --format='%h | %aI | %s'
git show --no-patch --format=fuller c411fce
git show --no-patch --format=fuller 083898a
```

No existing commits were redated or reassigned to produce this record.
