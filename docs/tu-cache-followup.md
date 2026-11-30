# Tu's cache follow-up: run and evaluate

Prepared November 30, 2026 on `feature/tu-cache-followup`. **Model-free checks, model-backed contracts/graph switching and model-backed memcheck pass in the recorded cases.** See the [component evidence](validation-results/vista-cache-fusion-20261130/README.md) and [reviewed model-backed evidence](validation-results/vista-cache-model-20261130/README.md). A five-pair fixed 16-slot control with cuBLAS fused projections gives a small 1.0054x throughput ratio with identical tokens. Continuous-batching comparisons show no consistent benefit and include unresolved token differences with differing prefill groups. Keep fusion opt-in; the optimized preset remains unchanged. Historical preparation/diagnostic notes below describe how these experiments were developed; the evidence READMEs give current results.

## What is implemented

1. `engine_contract --cache-contracts`: fresh-engine reference traces, a released slot containing 513 consumed tokens reused by a four-token request, a live neighbor, permuted decode rows, three subsequent appends, naive/fast attention and serial/batched prefill. Both separate and fused RoPE/cache paths are exercised. The test also captures/replays graphs and switches fusion off/on/off, checking that incompatible graphs are discarded. Whole-model comparisons retain existing tolerances and log accepted near ties.
2. Experimental `--fused-rope-cache`: one launch rotates Q/K and appends rotated K plus V, preserving the in-place Q/K outputs and BF16 rounding. It writes rotated K to the cache from the same computed values, removing the separate store launch and K reload. Cache layout and admission limits are unchanged. With `--op-timing`, combined time is attributed to `rope`; `kv_store` has no separate launch. Compare their sum across variants.
3. `cache_fusion`: model-free byte comparisons of QKV (including stride padding), all 1 GiB of cache including untouched regions, and resulting attention against `rope_qk + store_kv_fast`. Six cases cover 1/4/16 decode rows, positions through 2047, layers 0/7/15, factors 8/32 and packed prefill of 128/512 total tokens. Paired CUDA-event samples alternate AB/BA after three warmups, restoring identical input outside each measured interval. Each case allocates two 1 GiB caches. Timings are component measurements, not end-to-end speedups.
4. `python/cache_experiment.py`: five paired fresh-process runs at 1/4/16 slots, identical seeded 64-request workloads, EOS ignored, same optimized preset and continuous policy. The fusion flag is the only variant difference. Saves raw outputs, summaries, logs, ranges and medians; rejects incomplete results or differing tokens before reporting performance. Warmup is outside request elapsed time.

Paging remains an optional extension. The completed [capacity analysis](cache-capacity.md) quantifies its motivation; this branch does not implement pages or increase the 16-request limit.

## Get the code before allocating

On a Vista login node, use a fresh personal checkout. Sparse cloning omits the large archived GPU results. The shared directory is persistent storage, not an allocated compute node.

```sh
mkdir -p "$WORK"
cd "$WORK"
git clone --depth 1 --filter=blob:none --sparse --branch feature/tu-cache-followup \
  https://github.com/AndrewYin04/llm-inference-engine.git llm-cache-followup
cd llm-cache-followup
git sparse-checkout set engine third_party tests python scripts
```

This sparse checkout excludes `docs` and its archived reports. Read this guide locally or on GitHub. For an existing checkout, preserve local work, fetch and switch to `feature/tu-cache-followup`, then pull with `--ff-only`.

Request a temporary GH200 allocation:

```sh
qlimits
idev -A TRA25006 -p gh-dev -N 1 -n 1 -t 02:00:00
```

The [Vista guide](https://docs.tacc.utexas.edu/hpc/vista/) lists `gh-dev` at two hours; `qlimits` reports the current configuration. Existing allocations can use the checkout without another `idev` request. If GitHub is unreachable from the compute node, clone/update from a second terminal on a login node; `$WORK` is visible from both.

## Start without model weights

Inside the allocation:

```sh
cd "$WORK/llm-cache-followup"
module load gcc/13.2.0 cuda/12.5
nvidia-smi
cmake -S . -B build-cache-followup -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build-cache-followup --target cache_fusion --parallel 4
TEAM_DIR=/work/11856/tud/379k-transformers
RUN_DIR="$TEAM_DIR/results/$USER/cache-fusion-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR"
git rev-parse HEAD > "$RUN_DIR/git-head.txt"
git diff HEAD > "$RUN_DIR/local-changes.patch"
./build-cache-followup/cache_fusion --output "$RUN_DIR/fusion.json" > "$RUN_DIR/fusion.log" 2>&1
FUSION_STATUS=$?
printf 'Fusion exit code: %s\nResults: %s\n' "$FUSION_STATUS" "$RUN_DIR"
tail -n 20 "$RUN_DIR/fusion.log"
```

If CMake is unavailable, `module spider cmake` identifies available versions. A direct build of this target is also supported:

```sh
mkdir -p build-cache-followup
nvcc -std=c++20 -O3 -arch=sm_90 -lineinfo -Iengine -Ithird_party \
  tests/cache_fusion.cu engine/kernels.cu -o build-cache-followup/cache_fusion
```

Exit zero with six passing cases is required. A missing GPU, launch error or mismatch is a failure; no skipped result counts as passing. Send the first compiler error or failure log before interpreting timings.

## Full model-backed run

Locate the authorized checkpoint rather than downloading a second copy unnecessarily:

```sh
printf 'WORK=%s\nSCRATCH=%s\n' "$WORK" "$SCRATCH"
find "$WORK" "$SCRATCH" /work/11856/tud/379k-transformers/models \
  -maxdepth 5 -type f -name model.safetensors 2>/dev/null
```

If no model is found, ask the teammate who ran inference for its readable directory, or follow the root README's pinned checkpoint download instructions using your authorized Hugging Face access. Model-free checks can proceed while locating it.

With `MODEL_DIR` set to the actual directory containing `model.safetensors` and `config.json`:

```sh
module load gcc/13.2.0 cuda/12.5 python3
RUN_DIR="/work/11856/tud/379k-transformers/results/$USER/cache-followup-$(date +%Y%m%d-%H%M%S)"
bash scripts/run_cache_followup.sh --model "$MODEL_DIR" --out "$RUN_DIR"
```

The script uses a separate build directory, CPU checks, the six-case model-free comparison, memcheck/racecheck/synccheck, existing engine contracts, new reuse/graph contracts, model-backed memcheck and paired inference measurements. It stops on failure. `status.json` appears only after all stages pass. No Python ML packages are needed. Sanitizer timings are not performance evidence. Allocation expiry leaves partial logs, not a passing result.

For long queue waits, submit the existing batch wrapper only after adapting it to invoke this follow-up script; `scripts/vista_job.sbatch` currently runs the earlier full suite, which does not exercise this new experiment.

## Decision after the run

Keep a correct but slower fusion disabled. Require byte checks, model contracts, graph switching and sanitizers to pass before considering it. Inspect the 1/4/16-slot end-to-end medians and ranges alongside the microbenchmark; overlapping ranges or inconsistent gains need more repetitions. A kernel launch saved does not guarantee an improvement when graph replay already reduces host launch overhead. Retain the baseline and record regressions as results.

Do not merge or revise the report's performance claims until the new GPU artifacts have been reviewed. Capacity accounting and a documented negative fusion result are still valid outcomes for Tu's caching work.

## Work while checkpoint access is pending

`cache_fusion --reuse-only` needs no weights. It compares a clean cache with a cache filled with finite nonzero stale values. New request prefixes (4, 17, 33 tokens in permuted slots 8, 3, 13) are overwritten, followed by packed causal attention and three reordered decode appends. It checks both original/fast attention and separate/fused RoPE/cache updates (four combinations), independently checks appended K/V at host-computed addresses, and requires byte-identical finite attention outputs. A final negative control verifies an old tail is still distinct, ruling out accidental clearing as the reason outputs agree.

This simulates reuse at the kernel level. It does not exercise `Engine::release`, request-to-slot assignment, model logits or CUDA graphs; those remain model-backed checks.

```sh
./build-cache-followup/cache_fusion --reuse-only --output "$RUN_DIR/stale-tail.json" \
  > "$RUN_DIR/stale-tail.log" 2>&1
```

After it passes, run the same `--reuse-only` command under memcheck, racecheck and synccheck with separate report/log filenames. The original six-case timed experiment is unchanged. Repeat its unsanitized measurements in fresh processes if allocation time permits, retaining every run rather than selecting the best one. These repetitions characterize component timing stability, not full-model performance.

## Diagnosing fresh-process token variation

Tu reported model-backed cache/base contracts and model-backed memcheck passing, including graph capture/replay and fusion option switching (eight logged near ties in batched comparisons; zero memcheck errors). These newer raw model artifacts still need review. The default end-to-end experiment then stopped at slot count 1: the first two fusion pairs and the third separate run matched, but the third fused run differed on 15 requests. This is unexplained run-to-run variation, not evidence that tolerance should be relaxed or that fusion caused the difference.

`cache_experiment.py --gemm fused --slots 1 --repeats 3` runs a controlled comparison using fused projections through cuBLAS GEMM rather than the preset's per-process cuBLASLt autotuning. Both fusion variants retain the same projection backend. This is a diagnostic configuration, not the original optimized-preset experiment or a confirmed fix. If it passes, repeat at 1/4/16 slots with five repeats, labeling the backend. If it still diverges, retain the new report's first-difference details and investigate further. The strict token-equality gate remains in force.

```sh
python3 python/cache_experiment.py --engine build-cache-followup/inference \
  --model "$MODEL_DIR" --output "$MODEL_RUN_DIR/end-to-end-gemm-control" \
  --gemm fused --slots 1 --repeats 3
```

## Admission-shape control

The longer cuBLAS fused-projection control completed all five pairs at 1 and 4 slots with exact token agreement (terminal-reported throughput ratios 1.0048x and 0.9884x). It stopped at 16 slots on request 47, token index 4, in fused repeat 1. Inspection of output admission timestamps showed different prefill groups: request 47 was with request 46 in the reference and alone in the divergent run, with grouping already different at the third prefill call. This establishes a batching-shape confound, not the numerical cause of the mismatch. Changing only the projection backend did not resolve repeatability. No consistent whole-engine benefit is established.

The runner now accepts `--policy fixed` (default remains continuous). With EOS ignored, the same input order, fixed full groups, and `--gemm fused`, this controls admission grouping and removes explicit Lt autotuning. Run the 16-slot comparison into a new directory; keep exact token equality. This measures fixed-batch inference, not continuous batching, and must be labeled as such. If tokens still diverge, inspect logits and execution rather than accepting the speed measurements.

```sh
python3 python/cache_experiment.py --engine build-cache-followup/inference \
  --model "$MODEL_DIR" --output "$MODEL_RUN_DIR/end-to-end-fixed-control" \
  --gemm fused --policy fixed --slots 16 --repeats 5
```
