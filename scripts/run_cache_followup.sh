#!/usr/bin/env bash
# Run inside a GPU allocation from the repository root; no Python packages needed.
set -euo pipefail
MODEL_DIR=
OUT=
while [ "$#" -gt 0 ]; do
    case "$1" in
        --model) MODEL_DIR=${2:?missing model directory}; shift 2 ;;
        --out) OUT=${2:?missing new result directory}; shift 2 ;;
        --help) echo 'bash scripts/run_cache_followup.sh --model DIR --out NEW_DIR'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[ -n "$MODEL_DIR" ] && [ -f "$MODEL_DIR/model.safetensors" ] && [ -n "$OUT" ] || {
    echo 'supply --model DIR containing model.safetensors and --out NEW_DIR' >&2; exit 2;
}
[ ! -e "$OUT" ] || { echo "output exists: $OUT" >&2; exit 2; }
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
MODEL_DIR=$(cd "$MODEL_DIR" && pwd)
# Find the sanitizer even when CUDA's module does not put it on PATH.
SANITIZER=$(command -v compute-sanitizer || true)
if [ -z "$SANITIZER" ]; then
    CUDA_TOOLKIT_DIR=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
    SANITIZER="$CUDA_TOOLKIT_DIR/compute-sanitizer/compute-sanitizer"
fi
[ -x "$SANITIZER" ] || { echo 'compute-sanitizer not found; load CUDA 12.5' >&2; exit 2; }
trap 'code=$?; echo "FAILED exit=$code near line $LINENO; see $OUT" >&2; exit "$code"' ERR
{
    date -u
    hostname
    git rev-parse HEAD
    git status --short
    nvidia-smi
    nvcc --version
    module list 2>&1 || true
} > "$OUT/environment.log"
git diff HEAD > "$OUT/local-changes.patch"
sha256sum engine/*.cu engine/*.h engine/*.cuh tests/cache_fusion.cu tests/engine_contract.cpp > "$OUT/source.sha256"
sha256sum "$MODEL_DIR/model.safetensors" "$MODEL_DIR/config.json" > "$OUT/model.sha256"
cmake -S . -B build-cache-followup -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90 \
    > "$OUT/build.log" 2>&1
cmake --build build-cache-followup --parallel 4 >> "$OUT/build.log" 2>&1
ctest --test-dir build-cache-followup --output-on-failure > "$OUT/cpu-tests.log" 2>&1
sha256sum build-cache-followup/{cache_fusion,engine_contract,inference} > "$OUT/binaries.sha256"
echo 'Running model-free byte checks and paired kernel timings'
./build-cache-followup/cache_fusion --output "$OUT/fusion.json" > "$OUT/fusion.log" 2>&1
for tool in memcheck racecheck synccheck; do
    echo "Running model-free $tool"
    "$SANITIZER" --tool "$tool" --error-exitcode 1 \
        ./build-cache-followup/cache_fusion --iterations 1 --output "$OUT/fusion-$tool.json" \
        > "$OUT/$tool.log" 2>&1
done
echo 'Running model-free stale-tail isolation'
./build-cache-followup/cache_fusion --reuse-only --output "$OUT/stale-tail.json" > "$OUT/stale-tail.log" 2>&1
for tool in memcheck racecheck synccheck; do
    "$SANITIZER" --tool "$tool" --error-exitcode 1 \
        ./build-cache-followup/cache_fusion --reuse-only --output "$OUT/stale-tail-$tool.json" \
        > "$OUT/stale-tail-$tool.log" 2>&1
done
echo 'Running existing contracts and new long-to-short reuse/graph checks'
./build-cache-followup/engine_contract --model "$MODEL_DIR" --contracts --cache-contracts \
    > "$OUT/cache-contracts.log" 2>&1
echo 'Running model-backed cache contracts under memcheck'
"$SANITIZER" --tool memcheck --error-exitcode 1 \
    ./build-cache-followup/engine_contract --model "$MODEL_DIR" --cache-contracts \
    > "$OUT/cache-contracts-memcheck.log" 2>&1
echo 'Running five paired end-to-end repeats at 1, 4 and 16 slots'
python3 python/cache_experiment.py --engine build-cache-followup/inference --model "$MODEL_DIR" \
    --output "$OUT/end-to-end" > "$OUT/end-to-end.log" 2>&1
printf '{"status":"passed","scope":"cache follow-up GPU checks and paired experiment"}\n' > "$OUT/status.json"
echo "Finished: $OUT"
cat "$OUT/end-to-end.log"
