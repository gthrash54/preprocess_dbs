#!/bin/bash
# runs `erna run` as a slurm job array on cheaha: each array task runs CHUNK rows of the manifest
#
# submit from the preprocess_dbs folder (the one with pyproject.toml), like:
#   mkdir -p logs
#   sbatch --array=0-21 scripts/erna_slurm.sh <manifest.csv> <out folder> <case-table folder> 10
# anything after the chunk size goes to `erna run`, e.g. --force, or --crop-ms 45 for her June window
# the manifest is a csv with a "path" column of cleaned clean_dbs version 7 files; rows = tasks x chunk
# the #SBATCH lines below are defaults, anything given to sbatch on the command line wins

#SBATCH --job-name=erna
# a uh3021 increment block took about 2 min on a laptop; 10 per task fits express's 2 hours
#SBATCH --partition=express
#SBATCH --time=02:00:00
# a block loads one stim-contact segment of the lead stream at a time (about 1 GB for a 3-minute segment); 8G leaves room
#SBATCH --mem=8G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
# %x = job name, %A = array job id, %a = task number; the logs folder has to exist before you submit
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

MANIFEST="$1"
OUT="$2"
CASES="$3"
CHUNK="${4:-1}" # rows per task, 1 if left out
EXTRA=("${@:5}") # anything after the chunk goes to erna run as is

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate

# the case tables decide which blocks run; stop here rather than refusing every block in python
if [ ! -f "$CASES/blocks.csv" ] || [ ! -f "$CASES/cases.csv" ]; then
    echo "no blocks.csv and cases.csv in $CASES: copy the clean_dbs case tables there first" >&2
    exit 1
fi

echo "task $SLURM_ARRAY_TASK_ID of job $SLURM_ARRAY_JOB_ID on $(hostname), started $(date)"

# erna run reads SLURM_ARRAY_TASK_ID itself to pick its rows; it refuses a checkout with uncommitted changes unless
# --allow-dirty is passed. ${EXTRA[@]+...}: cheaha's bash 4.2 calls an empty array unbound under set -u
erna run --manifest "$MANIFEST" --chunk "$CHUNK" --out "$OUT" --cases "$CASES" ${EXTRA[@]+"${EXTRA[@]}"}

echo "finished $(date)"
