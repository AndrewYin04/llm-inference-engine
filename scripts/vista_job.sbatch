#!/bin/bash
# Unattended Vista run of scripts/run_suite.sh. Submit from the repository root
# on a login node:
#
#   sbatch scripts/vista_job.sbatch
#
# Optional overrides at submit time, e.g.:
#   sbatch --export=ALL,MODEL_DIR=/path/to/model,VENV=/path/to/venv scripts/vista_job.sbatch
#   sbatch -t 00:30:00 --export=ALL,STAGES=env:build:contracts:modes scripts/vista_job.sbatch
#
# Separate STAGES with colons: --export itself splits its value at commas.
#
# Watch it with `squeue -u $USER`; output goes to results/vista-<jobid>.out and
# results/vista-<jobid>/.
#SBATCH -J llm-suite
#SBATCH -A TRA25006
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -o results/vista-%j.out
#SBATCH -e results/vista-%j.out

set -u
cd "$SLURM_SUBMIT_DIR"
module load gcc/13.2.0 cuda/12.5 python3
MODEL_DIR=${MODEL_DIR:-$SCRATCH/models/Llama-3.2-1B-Instruct}
VENV=${VENV:-$SLURM_SUBMIT_DIR/.venv-vista}
if [ -f "$VENV/bin/activate" ]; then
    source "$VENV/bin/activate"
else
    echo "no virtual environment at $VENV; reference stages will report SKIP"
fi
STAGE_ARGS=()
[ -n "${STAGES:-}" ] && STAGE_ARGS=(--stages "${STAGES//:/,}")

echo "job $SLURM_JOB_ID on $(hostname), started $(date)"
command -v nsys ncu compute-sanitizer
scripts/run_suite.sh --model "$MODEL_DIR" --arch 90 --python "$(command -v python3)" \
    --out "results/vista-$SLURM_JOB_ID" "${STAGE_ARGS[@]}"
status=$?
echo "finished $(date) with status $status"
exit $status
