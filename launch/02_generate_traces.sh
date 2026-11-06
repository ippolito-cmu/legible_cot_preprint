#!/bin/bash
#SBATCH --job-name=legival_traces
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# 02_generate_traces.sh: teacher reasoning traces with vLLM for one (teacher, dataset) pair.
# Writes outputs/traces/<dataset>/traces_<org>_<model>.pkl. Default sampling = src/scripts/trace_config_paper/<org>--<model>.yaml
# (the per-dataset values recorded for the paper traces; src/scripts/trace_config/ holds the later model-card defaults).
#
# Usage (from the repository root; add --partition/--account/--qos for your cluster):
#   MODEL=Qwen/QwQ-32B DATASET=math sbatch launch/02_generate_traces.sh
#   MODEL=Qwen/Qwen3-8B DATASET=gpqa LIMIT=20 VLLM_OVERRIDE="tensor_parallel_size=1 pipeline_parallel_size=1" \
#       sbatch --gres=gpu:1 launch/02_generate_traces.sh
# Variables: MODEL, DATASET (math|gpqa|lsat) required; LIMIT (first N problems), OUT_DIR (default outputs/traces),
#   CONFIG_DIR (default src/scripts/trace_config_paper), VLLM_OVERRIDE (space-separated KEY=VALUE for vllm_kwargs).
# API-served teachers (Kimi-K2-Thinking, DeepSeek-R1-0528, ...) are generated with src/api_generation/ instead.
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}/launch/common.sh"
: "${MODEL:?set MODEL}" "${DATASET:?set DATASET}"
ARGS=(--model_name "$MODEL" --dataset_name "$DATASET" --output_dir "${OUT_DIR:-outputs/traces}"
      --config "${CONFIG_DIR:-src/scripts/trace_config_paper}" --verbose)
[ -n "${LIMIT:-}" ] && ARGS+=(--limit "$LIMIT")
[ -n "${VLLM_OVERRIDE:-}" ] && ARGS+=(--vllm_override $VLLM_OVERRIDE)
log "generate_traces ${ARGS[*]}"
python -u -m src.scripts.generate_traces "${ARGS[@]}"
log "done"
