# Longer-prompt numerical investigation — open

Rayaan ran three synthetic prompts of 55, 253, and 473 tokens on Vista, checking
eight predictions each against the eager HF/PyTorch BF16 reference. Original
request files and comparison reports copied from Vista are retained here.

- 23 of 24 vocabulary-logit comparisons passed.
- All 24 greedy token choices matched.
- Request 3, step 0 (473-token prefill) failed: 29 of 128,256 logits outside
  `rtol=0.02, atol=0.25`; max absolute error 0.34375.
- The isolated single-request report reproduced those statistics. Local inspection
  of the raw engine files found the isolated and combined logits identical.
- Source hashes recorded in both reports matched local source at inspection time.

The original reports retain Vista output paths. Large raw engine logits remain
in the local ignored results directory and on Vista; they are not duplicated here.
The isolated report uses the same request 3 as `requests.json`.

## Follow-up diagnostic

Rayaan's later terminal output reported these comparisons for the same prompt:

| Actual vs expected | Logits outside tolerance | Maximum absolute error | Same token |
| --- | ---: | ---: | --- |
| Engine full vs HF full | 29 | 0.34375 | yes |
| Engine split vs HF split | 0 | 0.28125 | yes |
| HF full vs HF split | 35 | 0.40625 | yes |
| Engine full vs engine split | 1 | 0.2705078125 | yes |

Full consumes all 473 prompt tokens in prefill. Split consumes 472 in prefill
and then the original final prompt token in decode, giving identical intended
history. All paths selected token 567. The matching split-engine/reference paths
agree within tolerance, and HF itself changes beyond that tolerance across paths.
This suggests execution-path numerical sensitivity contributes, but does not
establish the root cause or prove the engine's long-prefill math correct.

These follow-up numbers are transcribed from supplied terminal output; the raw
HF diagnostic report has not been copied locally. Its remote path was
`results/long-prompts-20261110-174642/prefill-split-20261110-175152/hf-comparison-20261110-175436.json`.

`python/prefill_diagnostic.py` reproduces the four comparisons using the two-case
requests and engine outputs from the split-prefill experiment. It records results
without reporting an overall validation pass. No tolerances or inference math
were modified. Further per-operation/layer investigation remains pending.
