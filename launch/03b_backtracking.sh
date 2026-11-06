#!/bin/bash
#SBATCH --job-name=legival_backtracking
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# 03b_backtracking.sh: backtracking LLM judge (gemini-2.5-flash, Gemini Batch API, rubric
# system_instruction_backtracking in src/utils/prompts.py). Two phases: MODE=submit uploads one batch with every trace of
# the (dataset, teacher) pair that has no judgment yet; MODE=check polls the batches, downloads and parses results into
# outputs/backtracking_analysis/backtracking_<ds>_<model>.pkl (re-submits failed parses). Run check until complete.
#
# Usage: GEMINI_API_KEY=... MODEL_US=Qwen_QwQ-32B DATASET=math MODE=submit sbatch launch/03b_backtracking.sh
#        ... MODE=check ...;  MODE=estimate prints the token-cost estimate only.
# Variables: MODEL_US (model name with '/' -> '_', as in the trace file name), DATASET, MODE (submit|check|estimate),
#   SMOKE_N (judge only the first N traces).
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}/launch/common.sh"
: "${MODEL_US:?set MODEL_US}" "${DATASET:?set DATASET}" "${GEMINI_API_KEY:?set GEMINI_API_KEY}"
ARGS=(--dataset "$DATASET" --model "$MODEL_US" --output-dir outputs/backtracking_analysis)
[ -n "${SMOKE_N:-}" ] && ARGS+=(--smoke-test "$SMOKE_N")
case "${MODE:-submit}" in
    submit) ARGS+=(--submit-batch) ;;
    check) ARGS+=(--check-batches) ;;
    estimate) ARGS+=(--estimate-cost) ;;
    *) echo "MODE must be submit|check|estimate"; exit 1 ;;
esac
log "analyze_backtracking ${ARGS[*]}"
python -u -m src.scripts.analyze_backtracking "${ARGS[@]}"
