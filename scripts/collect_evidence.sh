#!/bin/bash
#SBATCH -J report-evidence
#SBATCH -A TRA25006
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -o evidence-%j.out
#SBATCH -e evidence-%j.out
# Collect the measurements the report handout requires and we do not have yet,
# zip them, and push them to a new branch. Submit it from a checkout of this
# repository on a Vista login node (or use bash instead of sbatch inside idev):
#
#   git fetch origin vista-evidence && git show FETCH_HEAD:scripts/collect_evidence.sh > "$SCRATCH/collect_evidence.sh" && sbatch "$SCRATCH/collect_evidence.sh"
#
# Output goes to evidence-<job id>.out in the directory you submit from. The
# script makes its own git worktree and branch, so the checkout you start from
# is not changed. It never touches main. It stops measuring in time to save and
# push before the allocation ends, so do not press Ctrl-C near the end.
#
#   bash collect_evidence.sh                  set up, measure, zip, push
#   bash collect_evidence.sh setup            only set up (works on a login node)
#   bash collect_evidence.sh resume DIR       continue an unfinished run
#   bash collect_evidence.sh upload DIR       only zip and push (works on a login node)
#
# DIR is the worktree path the script prints. Optional settings, set before
# "bash": MODEL_DIR=/path/to/Llama-3.2-1B-Instruct  VENV=/path/to/venv
# MINUTES=N sets the time left yourself, instead of asking Slurm.
#
# PARTS=a:b picks the parts, which always run in this order. The default is
# dtype:nsys:perf:cpu, because the November 30 run already has repeat and ncu.
#   dtype   is BF16 or FP32 faster on this CPU? Every CPU run uses the faster one
#   nsys    Nsight Systems trace of the headline preset, graph nodes included
#   repeat  do output tokens change between identical runs? 4 setups x 10 runs
#   ncu     Nsight Compute memory counters for every kernel
#   perf    CPU counters on 1 thread and on MULTI threads
#   cpu     run time against input size, then thread scaling, then all 64
#           requests on MULTI threads and the GPU, then all 64 on 1 thread
# MULTI is the thread count for the multithreaded CPU runs. The default is 32,
# the fastest in the November 30 scaling run.

set -uo pipefail
export GIT_TERMINAL_PROMPT=0
export GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh -o BatchMode=yes -o ConnectTimeout=20}"

CODE_BRANCH=vista-evidence
MODEL_SHA=1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f
ARCH=${ARCH:-90}
MODE=${1:-all}
TREE=${2:-}
PARTS=${PARTS:-dtype:nsys:perf:cpu}
MULTI=${MULTI:-32}
PY_FLAGS=()
[ -n "${QUICK:-}" ] && PY_FLAGS=(--quick)   # script check only, not for results

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nSTOPPED: %s\n' "$*" >&2; exit 1; }

case $MODE in
    all|setup) ;;
    resume|upload) [ -n "$TREE" ] && [ -d "$TREE" ] || die "give the worktree path: bash $0 $MODE DIR" ;;
    *) die "unknown mode '$MODE'; use setup, resume DIR, upload DIR, or nothing" ;;
esac

# ---------------------------------------------------------------- upload ----
upload() {
    cd "$TREE" || die "cannot open $TREE"
    local id branch dest results
    branch=$(git branch --show-current)
    case $branch in evidence/*) ;; *) die "$TREE is on '$branch', not an evidence branch" ;; esac
    id=${branch#evidence/}
    results=$TREE/results/$id
    dest=docs/validation-results/vista-$id
    [ -d "$results" ] || die "no results in $results"
    say "Zipping results into $dest"
    rm -rf "$dest"
    mkdir -p "$dest/archive"
    tar czf - -C "$TREE/results" --exclude="$id/build" "$id" | split -b 45M - "$dest/archive/$id.tar.gz.part-" \
        || die "could not create the archive; results are still in $results"
    (cd "$dest/archive" && sha256sum "$id".tar.gz.part-* > SHA256SUMS) || die "could not checksum the archive"
    cat "$dest/archive/$id".tar.gz.part-* | tar tzf - > /dev/null || die "the archive does not read back"
    # Plain copies of the small files, so they can be read on GitHub.
    local file
    for file in parts.tsv dtype.json cpu/summary.json cpu/settings.json repeat/report.json ncu-details.txt; do
        [ -f "$results/$file" ] && mkdir -p "$dest/$(dirname "$file")" && cp "$results/$file" "$dest/$file"
    done
    for file in "$results"/env-*.log; do
        [ -f "$file" ] && cp "$file" "$dest/$(basename "${file%.log}").txt"
    done
    for file in "$results"/perf-*.txt; do [ -f "$file" ] && cp "$file" "$dest/"; done
    {
        echo "# Report evidence: $id"
        echo
        echo "Collected with \`scripts/collect_evidence.sh\` by $(git config user.name)."
        echo "Code: \`$(cat "$results/code-commit.txt")\`. Status of each part (part, status, job):"
        echo
        echo '```'
        cat "$results/parts.tsv"
        echo '```'
        echo
        echo "PARTIAL means time ran out; finished runs are saved. Restore everything with:"
        echo
        echo '```sh'
        echo "cd $dest/archive && sha256sum -c SHA256SUMS && mkdir -p ../../../../results && cat $id.tar.gz.part-* | tar xzf - -C ../../../../results"
        echo '```'
    } > "$dest/README.md"
    # -f: .gitignore covers some of these file types.
    git add -f "$dest" || die "git add failed"
    if ! git diff --cached --quiet; then
        git commit -q -m "Add Vista report evidence $id" -- "$dest" || die "git commit failed; results are still in $results"
    fi
    say "Pushing to branch $branch"
    if git push origin "HEAD:refs/heads/$branch"; then
        say "DONE. Pushed to branch: $branch"
        echo "Send the team that branch name."
        return 0
    fi
    say "SAVED BUT NOT PUSHED. This node could not push to GitHub."
    echo "Nothing is lost: everything is committed in $TREE."
    echo "On a Vista LOGIN node, run this one command:"
    echo
    echo "  env GIT_TERMINAL_PROMPT=1 GIT_SSH_COMMAND=ssh bash $TREE/scripts/collect_evidence.sh upload $TREE"
    return 1
}
if [ "$MODE" = upload ]; then upload; exit $?; fi

# ----------------------------------------------------------------- checks ----
ON_GPU=0
nvidia-smi -L > /dev/null 2>&1 && ON_GPU=1
[ "$MODE" = setup ] || [ $ON_GPU = 1 ] || die "no GPU here. Run this inside idev, or use: bash $0 setup"

if type module > /dev/null 2>&1; then
    module load gcc/13.2.0 cuda/12.5 python3 || die "could not load gcc/13.2.0, cuda/12.5, and python3"
fi
for tool in git cmake g++ nvcc python3 sha256sum; do
    command -v "$tool" > /dev/null || die "$tool not found"
done

say "Checking the model"
if [ -z "${MODEL_DIR:-}" ]; then
    for dir in "${SCRATCH:-/nonexistent}/models/Llama-3.2-1B-Instruct" "${WORK:-/nonexistent}/models/Llama-3.2-1B-Instruct" \
               "${WORK:-/nonexistent}/vista/models/Llama-3.2-1B-Instruct" \
               /work/11856/tud/379k-transformers/models/Llama-3.2-1B-Instruct \
               /work/11856/tud/vista/models/Llama-3.2-1B-Instruct; do
        if [ -r "$dir/model.safetensors" ] && [ -r "$dir/config.json" ]; then MODEL_DIR=$dir; break; fi
    done
fi
[ -n "${MODEL_DIR:-}" ] && [ -r "$MODEL_DIR/model.safetensors" ] && [ -r "$MODEL_DIR/config.json" ] ||
    die "model not found. Rerun with: MODEL_DIR=/path/to/Llama-3.2-1B-Instruct bash $0"
MODEL_DIR=$(cd "$MODEL_DIR" && pwd)
[ "$(sha256sum < "$MODEL_DIR/model.safetensors" | cut -d' ' -f1)" = "$MODEL_SHA" ] ||
    die "$MODEL_DIR/model.safetensors is not the version we used for the report"
echo "model: $MODEL_DIR (checksum matches)"

# --------------------------------------------------------------- worktree ----
if [ "$MODE" != resume ]; then
    REPO=$(git rev-parse --show-toplevel 2>/dev/null) || die "run this from inside a checkout of llm-inference-engine"
    [ -n "$(git -C "$REPO" config user.name)" ] && [ -n "$(git -C "$REPO" config user.email)" ] ||
        die "git does not know who you are. Run: git config --global user.name 'Your Name'; git config --global user.email you@example.com"
    say "Getting the code"
    git -C "$REPO" fetch -q origin "$CODE_BRANCH:refs/remotes/origin/$CODE_BRANCH" ||
        echo "GitHub is not reachable from here; using the copy fetched earlier"
    git -C "$REPO" rev-parse -q --verify "origin/$CODE_BRANCH" > /dev/null ||
        die "no copy of $CODE_BRANCH. On a login node run: cd $REPO && git fetch origin $CODE_BRANCH:refs/remotes/origin/$CODE_BRANCH"
    ID=evidence-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-nojob}
    TREE=${SCRATCH:-$(dirname "$REPO")}/llm-$ID
    git -C "$REPO" worktree add -q --no-track -b "evidence/$ID" "$TREE" "origin/$CODE_BRANCH" || die "could not create the worktree $TREE"
fi
TREE=$(cd "$TREE" && pwd)
cd "$TREE" || exit 1
BRANCH=$(git branch --show-current)
case $BRANCH in evidence/*) ;; *) die "$TREE is on '$BRANCH', not an evidence branch" ;; esac
ID=${BRANCH#evidence/}
OUT=$TREE/results/$ID
mkdir -p "$OUT"
[ -f "$OUT/code-commit.txt" ] || git rev-parse HEAD > "$OUT/code-commit.txt"
echo "worktree: $TREE"
echo "branch:   $BRANCH"
if git push -q --dry-run origin "HEAD:refs/heads/$BRANCH" > /dev/null 2>&1; then
    echo "push check: OK"
else
    echo "push check: cannot push from here. Results will be saved, and you will get one upload command at the end."
fi

# ----------------------------------------------------------------- python ----
# After a resume, find the main checkout again: its virtual environment may be there.
REPO=${REPO:-$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")}
say "Checking Python packages"
has_torch() { "$1" -c 'import torch, transformers, safetensors' > /dev/null 2>&1; }
PYTHON=
for dir in "${VENV:-/nonexistent}" "${REPO:-/nonexistent}/.venv-vista" "${REPO:-/nonexistent}/.venv" \
           "${SCRATCH:-/nonexistent}/llm-evidence-venv" "$TREE/.venv-vista"; do
    if [ -x "$dir/bin/python" ] && has_torch "$dir/bin/python"; then PYTHON=$dir/bin/python; break; fi
done
if [ -z "$PYTHON" ]; then
    dir=${SCRATCH:-$TREE}/llm-evidence-venv
    echo "installing PyTorch and Transformers in $dir (a few minutes)"
    if ! { python3 -m venv "$dir" && "$dir/bin/pip" install -q -r python/requirements.txt; } || ! has_torch "$dir/bin/python"; then
        die "could not install the Python packages here. On a LOGIN node run:
  cd ${REPO:-$TREE} && bash $TREE/scripts/collect_evidence.sh setup
then, in idev, run:
  bash $TREE/scripts/collect_evidence.sh resume $TREE"
    fi
    PYTHON=$dir/bin/python
fi
"$PYTHON" -c 'import torch, transformers; print("PyTorch", torch.__version__, "Transformers", transformers.__version__)'

if [ "$MODE" = setup ]; then
    say "Setup finished. In idev, run:"
    echo "  env MODEL_DIR=$MODEL_DIR VENV=$(dirname "$(dirname "$PYTHON")") bash $TREE/scripts/collect_evidence.sh resume $TREE"
    exit 0
fi

# ------------------------------------------------------------------- time ----
END=
if [ -n "${MINUTES:-}" ]; then
    END=$(($(date +%s) + MINUTES * 60))
    echo "using MINUTES=$MINUTES as the time left"
elif [ -n "${SLURM_JOB_ID:-}" ] && command -v scontrol > /dev/null; then
    end_text=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -o 'EndTime=[^ ]*' | head -1 | cut -d= -f2)
    # date reads an empty string as midnight today, so only pass it a real time.
    case $end_text in
        [0-9][0-9][0-9][0-9]-*T*) END=$(date -d "$end_text" +%s 2>/dev/null) ;;
    esac
fi
if [ -z "$END" ]; then
    END=$(($(date +%s) + 60 * 60))
    echo "could not read the allocation's end time; assuming 60 minutes are left (set MINUTES=N to change)"
fi
STOP=$((END - 10 * 60))       # keep 10 minutes to zip and push
left() { echo $((STOP - $(date +%s))); }
[ "$(left)" -gt 600 ] || die "less than 20 minutes are left. Start a new idev session, then: bash $TREE/scripts/collect_evidence.sh resume $TREE"
echo "measuring until $(date -d "@$STOP" +%H:%M); the allocation ends at $(date -d "@$END" +%H:%M)"

# ---------------------------------------------------------------- measure ----
JOB=${SLURM_JOB_ID:-nojob}
record() { printf '%s\t%s\t%s\n' "$1" "$2" "$JOB" | tee -a "$OUT/parts.tsv"; }
finished() { grep -q "^$1"$'\t'"PASS" "$OUT/parts.tsv" 2>/dev/null; }
# part NAME MAX_SECONDS COMMAND...: exit 0 is PASS, 3 or a timeout is PARTIAL, 77 is SKIP.
part() {
    local name=$1 limit=$2 status; shift 2
    case ":$PARTS:" in *":$name:"*) ;; *) return ;; esac
    finished "$name" && { echo "$name already finished"; return; }
    [ "$(left)" -lt "$limit" ] && limit=$(left)
    if [ "$limit" -lt 60 ]; then record "$name" PARTIAL; return; fi
    say "$name (up to $((limit / 60)) minutes)"
    timeout --kill-after=20 "$limit" "$@"
    status=$?
    case $status in
        0) record "$name" PASS ;;
        3|124|137) record "$name" PARTIAL ;;
        77) record "$name" SKIP ;;
        *) record "$name" FAIL ;;
    esac
}

# The cuda module does not put the profilers on PATH; they sit in the HPC SDK.
nvcc_path=$(readlink -f "$(command -v nvcc)")
sdk=$(dirname "$(dirname "$(dirname "$(dirname "$nvcc_path")")")")
for tool in nsys ncu; do
    command -v $tool > /dev/null && continue
    # On Vista, nsys exists only in a target-* folder, so fall back to those.
    all=$(find "$sdk/profilers" "$(dirname "$(dirname "$nvcc_path")")" -maxdepth 6 -type f -name $tool -perm -u+x 2>/dev/null)
    found=$(grep -v /target- <<< "$all" | head -1)
    [ -n "$found" ] || found=$(head -1 <<< "$all")
    [ -n "$found" ] && PATH=$PATH:$(dirname "$found")
done

{
    date; hostname; cat "$OUT/code-commit.txt"; git status --short
    lscpu; numactl --hardware 2>/dev/null
    nvidia-smi; g++ --version | head -1; nvcc --version | tail -2; cmake --version | head -1
    "$PYTHON" -c 'import os, torch; print(len(os.sched_getaffinity(0)), "CPUs allowed"); print(torch.__config__.show())'
    for tool in nsys ncu perf; do echo "$tool: $(command -v $tool || echo not found)"; done
} > "$OUT/env-$JOB.log" 2>&1
echo "CPUs this session may use: $("$PYTHON" -c 'import os; print(len(os.sched_getaffinity(0)))') (a full Grace CPU has 72)"

say "Building (a few minutes)"
BUILD=$OUT/build
if ! { cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$ARCH" &&
       cmake --build "$BUILD" --parallel 8 --target inference kernel_bench; } > "$OUT/build-$JOB.log" 2>&1; then
    tail -20 "$OUT/build-$JOB.log"
    record build FAIL
    die "the build failed; the log is $OUT/build-$JOB.log"
fi
record build PASS

run_nsys() {
    command -v nsys > /dev/null || return 77
    nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --sample=none --force-overwrite=true \
        --output="$OUT/nsys-headline" \
        "$BUILD/inference" --model "$MODEL_DIR" --input "$OUT/headline.json" --output "$OUT/nsys-headline.jsonl" \
        --policy continuous --batch-size 16 --warmup --ignore-eos --preset optimized > "$OUT/nsys.log" 2>&1 &&
        nsys export --type sqlite --force-overwrite=true --output "$OUT/nsys-headline.sqlite" \
            "$OUT/nsys-headline.nsys-rep" >> "$OUT/nsys.log" 2>&1
}
run_ncu() {
    command -v ncu > /dev/null || return 77
    ncu --query-metrics --chips gh100 > "$OUT/ncu-available-metrics.txt" 2>&1
    ncu --section SpeedOfLight --section MemoryWorkloadAnalysis --section MemoryWorkloadAnalysis_Tables \
        --section Occupancy --section LaunchStats --force-overwrite \
        --export "$OUT/ncu-memory" "$BUILD/kernel_bench" --profile-once > "$OUT/ncu.log" 2>&1 || return 1
    ncu --import "$OUT/ncu-memory.ncu-rep" --page details > "$OUT/ncu-details.txt" 2>&1
    ncu --import "$OUT/ncu-memory.ncu-rep" --page raw --csv > "$OUT/ncu-raw.csv" 2> "$OUT/ncu-raw.err"
}
run_perf() {
    command -v perf > /dev/null && perf stat -e cycles true > /dev/null 2>&1 || {
        echo "perf counters are not available here; the memory-read test in the CPU parts covers this"
        return 77
    }
    local threads status=0
    for threads in 1 "$MULTI"; do
        OMP_NUM_THREADS=$threads OMP_PLACES=cores OMP_PROC_BIND=close CUDA_VISIBLE_DEVICES='' \
            perf stat -e cycles,instructions,cache-references,cache-misses,stalled-cycles-backend,context-switches \
            -o "$OUT/perf-$threads.txt" "$PYTHON" python/cpu_baseline.py --model "$MODEL_DIR" \
            --dtype "$DTYPE" --child "$threads" --requests "$OUT/perf-input.json" --result "$OUT/perf-run-$threads.json" || status=1
    done
    return $status
}
"$PYTHON" - "$OUT" <<'EOF' || die "could not write the input files"
import json, sys
sys.path.insert(0, "python")
from compare_schedulers import make_workload
out = sys.argv[1]
json.dump(make_workload(64, 37, 0.0, 384, 256), open(out + "/headline.json", "w"))
json.dump([{"id": 0, "prompt_tokens": [128000] + list(range(1000, 1063)), "max_new_tokens": 32}],
          open(out + "/perf-input.json", "w"))
EOF
export OUT BUILD MODEL_DIR PYTHON MULTI
export -f run_nsys run_ncu run_perf

# Choose the CPU number format once. Saved CPU runs keep the format they used.
if [ ! -f "$OUT/cpu/settings.json" ]; then
    part dtype 900 "$PYTHON" python/cpu_baseline.py --model "$MODEL_DIR" --multi "$MULTI" \
        --choose-dtype "$OUT/dtype.json" --dtypes "${DTYPES:-bfloat16,float32}"
    DTYPE=$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["chosen"])' "$OUT/dtype.json" 2>/dev/null)
    [ -n "$DTYPE" ] || { DTYPE=bfloat16; echo "no finished number format check; using BF16"; }
else
    DTYPE=$("$PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["dtype"])' "$OUT/cpu/settings.json")
fi
[ -n "$DTYPE" ] || die "could not read the number format in $OUT/cpu/settings.json"
export DTYPE
echo "CPU number format: $DTYPE"

part nsys 300 bash -c run_nsys
# A repeat run that was cut off starts over; it cannot continue part-way.
case ":$PARTS:" in *:repeat:*) finished repeat || rm -rf "$OUT/repeat" ;; esac
part repeat 900 "$PYTHON" python/repeat_outputs.py --engine "$BUILD/inference" --model "$MODEL_DIR" \
    --output "$OUT/repeat" --runs "$([ -n "${QUICK:-}" ] && echo 1 || echo 10)"
part ncu 900 bash -c run_ncu
part perf 300 bash -c run_perf
# The Python script stops itself 60 seconds before the outer limit, so it can save.
part cpu "$(left)" "$PYTHON" python/cpu_baseline.py --model "$MODEL_DIR" --engine "$BUILD/inference" \
    --output "$OUT/cpu" --phases size,scaling,full,full1 --multi "$MULTI" --dtype "$DTYPE" \
    --time-limit "$(($(left) - 60))" "${PY_FLAGS[@]}"

say "Results"
cat "$OUT/parts.tsv"
upload
status=$?
if awk -F'\t' '{last[$1] = $2} END {for (p in last) if (last[p] == "PARTIAL") found = 1; exit !found}' "$OUT/parts.tsv"; then
    say "Some parts ran out of time. To finish them, submit this from a login node:"
    echo "  env MODEL_DIR=$MODEL_DIR VENV=$(dirname "$(dirname "$PYTHON")") PARTS=$PARTS MULTI=$MULTI sbatch $TREE/scripts/collect_evidence.sh resume $TREE"
fi
exit $status
