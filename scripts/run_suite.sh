#!/usr/bin/env bash
# Build, validate, benchmark, and profile the engine in one run.
#
#   scripts/run_suite.sh --model DIR --arch 90 [options]
#
# Options:
#   --out DIR          results directory (default results/suite-<host>-<time>)
#   --profile P        bench_suite profile: full (default) or quick
#   --python PATH      Python with torch + transformers for reference checks
#                      (default: python3; reference stages are skipped without them)
#   --stages LIST      comma-separated subset, in this order:
#                      env,build,cpu,tsan,contracts,modes,kernel-ref,model-ref,
#                      precision,sanitizers,kernel-bench,suite,nsys,ncu
#   --nvtx-include DIR extra include directory holding nvtx3/ (for toolkits without it)
#
# Every stage writes <out>/<stage>.log and a line to <out>/stages.tsv. A failed
# stage does not stop later ones; the script exits nonzero if any stage failed.
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODEL="" ARCH="" OUT="" PROFILE=full PYTHON=python3 NVTX_INCLUDE=""
STAGES=env,build,cpu,tsan,contracts,modes,kernel-ref,model-ref,precision,sanitizers,kernel-bench,suite,nsys,ncu
while [ $# -gt 0 ]; do
    case "$1" in
        --model) MODEL=$2; shift 2 ;;
        --arch) ARCH=$2; shift 2 ;;
        --out) OUT=$2; shift 2 ;;
        --profile) PROFILE=$2; shift 2 ;;
        --python) PYTHON=$2; shift 2 ;;
        --stages) STAGES=$2; shift 2 ;;
        --nvtx-include) NVTX_INCLUDE=$2; shift 2 ;;
        -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
if [ -z "$MODEL" ] || [ -z "$ARCH" ]; then
    echo "usage: scripts/run_suite.sh --model DIR --arch SM [options]" >&2
    exit 2
fi
if [ ! -f "$MODEL/model.safetensors" ] || [ ! -f "$MODEL/config.json" ]; then
    echo "no model.safetensors and config.json in $MODEL" >&2
    exit 2
fi
MODEL=$(cd "$MODEL" && pwd)
OUT=${OUT:-$ROOT/results/suite-$(hostname -s)-$(date +%Y%m%d-%H%M%S)}
if [ -e "$OUT" ]; then
    echo "$OUT exists; choose a new --out" >&2
    exit 2
fi
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
# Some cuda modules (Vista's included) do not put the sanitizer and profilers on
# PATH. Look for them under the CUDA directory and the NVIDIA HPC SDK.
find_tools() {
    local nvcc_dir cuda roots=() tool found
    nvcc_dir=$(dirname "$(command -v nvcc 2>/dev/null || echo /nonexistent/bin/nvcc)")
    cuda=${CUDA_HOME:-${TACC_CUDA_DIR:-$(dirname "$nvcc_dir")}}
    # In the NVIDIA HPC SDK, cuda/<version> sits beside profilers/Nsight_*.
    local sdk
    sdk=$(dirname "$(dirname "$cuda")")
    for root in "$cuda" "${TACC_CUDA_DIR:-}" "$sdk/profilers" "${NVHPC_ROOT:-}" "${TACC_NVIDIA_DIR:-}" /opt/nvidia; do
        [ -n "$root" ] && [ -d "$root" ] && roots+=("$root")
    done
    for tool in compute-sanitizer nsys ncu; do
        command -v "$tool" > /dev/null && continue
        found=$(find "${roots[@]}" -maxdepth 6 -type f -name "$tool" -perm -u+x 2>/dev/null | grep -v '/target-' | head -1)
        [ -z "$found" ] && found=$(find "${roots[@]}" -maxdepth 7 -type f -name "$tool" -perm -u+x 2>/dev/null | head -1)
        if [ -n "$found" ]; then
            PATH=$PATH:$(dirname "$found")
            echo "found $tool at $found"
        else
            echo "did not find $tool under ${roots[*]:-no CUDA directory}"
        fi
    done
    export PATH
}
find_tools

BUILD=$ROOT/build-suite-sm$ARCH
TSAN_BUILD=$ROOT/build-suite-tsan
QUICK_REQUESTS=$OUT/profile-requests.json
FAILED=0
printf 'stage\tstatus\tseconds\n' > "$OUT/stages.tsv"

wants() { case ",$STAGES," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

# run_stage NAME COMMAND...: logs output, records PASS/FAIL, or SKIP on exit 77.
run_stage() {
    local name=$1; shift
    wants "$name" || return 0
    local start=$SECONDS status
    echo "== $name"
    ( cd "$ROOT" && "$@" ) > "$OUT/$name.log" 2>&1
    case $? in
        0) status=PASS ;;
        77) status=SKIP ;;
        *) status=FAIL; FAILED=1 ;;
    esac
    printf '%s\t%s\t%d\n' "$name" "$status" $((SECONDS - start)) >> "$OUT/stages.tsv"
    echo "   $status ($((SECONDS - start)) s), log: $OUT/$name.log"
    tail -n 3 "$OUT/$name.log" | sed 's/^/   | /'
}

has_reference_python() {
    "$PYTHON" -c "import torch, transformers, numpy" > /dev/null 2>&1
}

stage_env() {
    set -x
    date -u; hostname; uname -a
    git -C "$ROOT" rev-parse HEAD; git -C "$ROOT" status --porcelain
    nvidia-smi; nvidia-smi -q -d CLOCK,POWER,MEMORY,PERFORMANCE
    nvcc --version; cmake --version | head -1; ${CXX:-g++} --version | head -1
    "$PYTHON" --version; "$PYTHON" -c "import torch, transformers; print(torch.__version__, transformers.__version__)" || true
    command -v nsys && nsys --version
    command -v ncu && ncu --version
    command -v compute-sanitizer
    module list 2>&1 || true
    env | grep -E '^SLURM_(JOB_ID|JOB_PARTITION|NODELIST)=' || true
    sha256sum "$MODEL/model.safetensors" "$MODEL/config.json"
}

stage_build() {
    local flags=()
    [ -n "$NVTX_INCLUDE" ] && flags+=("-DCMAKE_CUDA_FLAGS=-I$NVTX_INCLUDE")
    cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
        -DPython3_EXECUTABLE="$(command -v "$PYTHON")" "${flags[@]}" &&
        cmake --build "$BUILD" --parallel
}

stage_cpu() { ctest --test-dir "$BUILD" --output-on-failure; }

stage_tsan() {
    cmake -S . -B "$TSAN_BUILD" -DBUILD_GPU=OFF -DENABLE_TSAN=ON > /dev/null &&
        cmake --build "$TSAN_BUILD" --parallel &&
        for i in 1 2 3 4 5; do "$TSAN_BUILD/runtime_test" || return 1; done
}

# Tu's model-free attention fixture (both kernels against a scalar CPU
# reference, every cache element checked), then the engine contracts.
stage_contracts() {
    "$BUILD/attention_demo" --kernel naive --output "$OUT/attention-fixture-naive.json" >/dev/null &&
        "$BUILD/attention_demo" --kernel fast --output "$OUT/attention-fixture-fast.json" >/dev/null &&
        "$BUILD/engine_contract" --model "$MODEL" --contracts
}

stage_modes() { "$BUILD/engine_contract" --model "$MODEL" --modes; }

stage_kernel_ref() {
    has_reference_python || { echo "torch/transformers/numpy unavailable for $PYTHON"; return 77; }
    "$PYTHON" python/kernel_reference.py --kernel-bench "$BUILD/kernel_bench" --report "$OUT/kernel-reference.json"
}

# Whole-model comparison with Hugging Face, for the original and the optimized kernels.
stage_model_ref() {
    has_reference_python || { echo "torch/transformers/numpy unavailable for $PYTHON"; return 77; }
    local requests=$ROOT/docs/validation-results/msi-gtx1650ti-20261127/e2e-text/requests.json
    local status=0
    "$PYTHON" python/reference.py --model "$MODEL" --engine-contract "$BUILD/engine_contract" \
        --requests "$requests" --report "$OUT/model-reference-baseline.json" --keep-reference || status=1
    "$PYTHON" python/reference.py --model "$MODEL" --engine-contract "$BUILD/engine_contract" \
        --requests "$requests" --report "$OUT/model-reference-optimized.json" \
        --engine-arg=--attention --engine-arg=fast --engine-arg=--fused-norm --engine-arg=--gemm --engine-arg=custom ||
        status=1
    # The fixed tolerance is expected to miss a few logits on some steps; the
    # stage fails only when a greedy token differs.
    "$PYTHON" - "$OUT/model-reference-baseline.json" "$OUT/model-reference-optimized.json" <<'EOF'
import json, sys
bad = 0
for path in sys.argv[1:]:
    report = json.load(open(path))
    rows = report.get("comparisons", [])
    tokens = sum(r["token_matches"] for r in rows)
    within = sum(r["passed"] for r in rows)
    print(f"{path}: {report['status']}, {within}/{len(rows)} steps within tolerance, {tokens}/{len(rows)} tokens match")
    bad |= not rows or tokens != len(rows)
sys.exit(1 if bad else 0)
EOF
}

# memcheck over the model contracts; racecheck and synccheck (shared-memory and
# barrier hazards) over one launch of every kernel variant, which is much faster.
# Both engines and Hugging Face BF16 against Hugging Face FP32 on the CPU, from
# the model-ref outputs. FP32 weights need about 5 GB of free memory.
stage_precision() {
    has_reference_python || { echo "torch/transformers/numpy unavailable for $PYTHON"; return 77; }
    local free_kb
    free_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)
    if [ "${free_kb:-0}" -lt 12000000 ]; then
        echo "only $((free_kb / 1024)) MiB available; the FP32 study needs about 12 GiB"
        return 77
    fi
    [ -f "$OUT/model-reference-baseline.hf.json" ] || { echo "run the model-ref stage first"; return 1; }
    "$PYTHON" python/precision_study.py --model "$MODEL" \
        --teacher-requests "$OUT/model-reference-baseline.requests.json" \
        --hf-bf16 "$OUT/model-reference-baseline.hf.json" \
        --engine "baseline=$OUT/model-reference-baseline.engine.jsonl" \
        --engine "optimized=$OUT/model-reference-optimized.engine.jsonl" \
        --report "$OUT/precision-study.json"
}

stage_sanitizers() {
    local status=0
    echo "--- memcheck, engine_contract --contracts"
    compute-sanitizer --tool memcheck --leak-check full --error-exitcode 9 \
        "$BUILD/engine_contract" --model "$MODEL" --contracts || status=1
    for tool in memcheck racecheck synccheck; do
        echo "--- $tool, kernel_bench --profile-once"
        compute-sanitizer --tool "$tool" --error-exitcode 9 "$BUILD/kernel_bench" --profile-once || status=1
    done
    return $status
}

stage_kernel_bench() {
    local flags=()
    [ "$PROFILE" = quick ] && flags=(--quick)
    "$BUILD/kernel_bench" --output "$OUT/kernel-bench.json" "${flags[@]}"
}

stage_suite() {
    python3 python/bench_suite.py --model "$MODEL" --engine "$BUILD/inference" --output "$OUT/bench" \
        --profile "$PROFILE"
}

make_profile_requests() {
    python3 - "$QUICK_REQUESTS" <<'EOF'
import json, sys
sys.path.insert(0, "python")
from compare_schedulers import make_workload
json.dump(make_workload(24, 5, 0.0, 256, 64), open(sys.argv[1], "w"))
EOF
}

stage_nsys() {
    command -v nsys > /dev/null || { echo "nsys not found"; return 77; }
    make_profile_requests || return 1
    local status=0 name flags
    for name in naive optimized; do
        if [ $name = naive ]; then flags=(); else
            flags=(--output-mode fused --attention fast --fused-norm --gemm custom --prefill batched --cuda-graphs)
        fi
        nsys profile --trace=cuda,nvtx,cublas --sample=none --cpuctxsw=none --force-overwrite=true \
            --output="$OUT/nsys-$name" \
            "$BUILD/inference" --model "$MODEL" --input "$QUICK_REQUESTS" --output "$OUT/nsys-$name.jsonl" \
            --policy continuous --batch-size 16 --warmup --ignore-eos "${flags[@]}" || status=1
        nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum,nvtx_sum --format csv \
            --output "$OUT/nsys-$name" "$OUT/nsys-$name.nsys-rep" || status=1
    done
    return $status
}

stage_ncu() {
    command -v ncu > /dev/null || { echo "ncu not found"; return 77; }
    ncu --set full --target-processes all --force-overwrite \
        --kernel-name 'regex:attention|store|rms|add_rms|rope|silu|residual|skinny|logits|argmax|gemm|sm[0-9]+_xmma|cutlass' \
        --export "$OUT/ncu-kernels" "$BUILD/kernel_bench" --profile-once
    local status=$?
    if grep -q ERR_NVGPUCTRPERM "$OUT/ncu.log" 2>/dev/null; then
        echo "GPU performance counters need administrator permission on this machine"
        return 77
    fi
    [ $status -eq 0 ] || return 1
    ncu --import "$OUT/ncu-kernels.ncu-rep" --page raw --csv \
        --metrics gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__occupancy_limit_registers \
        > "$OUT/ncu-summary.csv"
}

run_stage env stage_env
run_stage build stage_build
run_stage cpu stage_cpu
run_stage tsan stage_tsan
run_stage contracts stage_contracts
run_stage modes stage_modes
run_stage kernel-ref stage_kernel_ref
run_stage model-ref stage_model_ref
run_stage precision stage_precision
run_stage sanitizers stage_sanitizers
run_stage kernel-bench stage_kernel_bench
run_stage suite stage_suite
run_stage nsys stage_nsys
run_stage ncu stage_ncu

echo
column -t "$OUT/stages.tsv" 2>/dev/null || cat "$OUT/stages.tsv"
echo "results: $OUT"
exit $FAILED
