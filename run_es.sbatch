#!/bin/bash
#SBATCH --account=student
#SBATCH --partition=dgxa100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=11:30:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

ARCH="${1:?Usage: run_es.sbatch <mlp|cnn|lstm> <difficulty>}"
DIFF="${2:?Usage: run_es.sbatch <mlp|cnn|lstm> <difficulty>}"
PROJ_DIR="$HOME/projects/genetic_racing"
SIF="$HOME/images/pytorch.sif"
DEPS_DIR="$PROJ_DIR/.deps"

JOB_TMP="${SLURM_TMPDIR:-/tmp}/job-${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_TMP/xdg" "$JOB_TMP/mpl" "$DEPS_DIR"
trap 'rm -rf "$JOB_TMP"' EXIT

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | Method: openai_es | Arch: $ARCH | Diff: $DIFF ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

cd "$PROJ_DIR"
apptainer exec --nv \
  --bind "$HOME:$HOME" \
  --bind "$JOB_TMP:$JOB_TMP" \
  --env "PYTHONPATH=$DEPS_DIR:$PROJ_DIR" \
  --env "TMPDIR=$JOB_TMP" \
  --env "XDG_CACHE_HOME=$JOB_TMP/xdg" \
  --env "MPLCONFIGDIR=$JOB_TMP/mpl" \
  --env "SDL_VIDEODRIVER=dummy" \
  --env "MPLBACKEND=Agg" \
  --env "CUBLAS_WORKSPACE_CONFIG=:4096:8" \
  "$SIF" python3 "$PROJ_DIR/run_openai_es.py" \
    --arch "$ARCH" \
    --difficulties "$DIFF" \
    --samples 100 \
    --iterations 50 \
    --lr 0.03 \
    --std 0.05 \
    --output-dir "$PROJ_DIR/results_openai_es" \
    --require-cuda
