#!/bin/bash
# common.sh: shared environment for every launcher in launch/ (sourced, not run).
# Resolves the repository root, activates the Python environment, and sets cache / tokenizer variables.
#
# Variables read (all optional):
#   LEGIVAL_VENV   path to a virtualenv to activate (default: $REPO/.venv if it exists)
#   HF_HOME / HF_HUB_CACHE / HF_DATASETS_CACHE   Hugging Face caches (standard meaning)
#   HF_TOKEN       needed for gated models / GPQA; read from the environment only
set -euo pipefail
if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "$SLURM_SUBMIT_DIR/launch/common.sh" ]; then
    REPO=$SLURM_SUBMIT_DIR
else
    REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
fi
cd "$REPO"
VENV=${LEGIVAL_VENV:-$REPO/.venv}
if [ -f "$VENV/bin/activate" ]; then source "$VENV/bin/activate"; fi
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${TMPDIR:-/tmp}/vllm_cache_${SLURM_JOB_ID:-local}}"
mkdir -p logs
log() { echo "[$(date '+%F %T')] $*"; }
log "repo=$REPO host=$(hostname) job=${SLURM_JOB_ID:-none} gpus=${CUDA_VISIBLE_DEVICES:-none}"
