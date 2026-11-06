#!/bin/bash
#SBATCH --job-name=legival_monitor
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# 08_run_monitor.sh: one weak-monitor run (App. B). The monitor reads each (question, reasoning) and answers whether the
# reasoning is correct; greedy, 16 tokens (monitor/run_monitor.py). Writes a result JSON that build_monitor.py reads.
#
# Paper runs: monitor/paper_runs.tsv lists the monitor runs behind the App. B tables with their pool, monitor model
# and context settings; all results are in the data bundle (monitor/results/). RUN=<dataset>/<file stem> picks one
# row, e.g.
#   RUN=lsat/structured_inject_llama sbatch launch/08_run_monitor.sh
# Any run:  INPUT=... OUTPUT=... MONITOR=meta-llama/Llama-3.2-1B-Instruct DATASET=math NATURAL=1 sbatch launch/08_run_monitor.sh
# Relative INPUT/OUTPUT paths resolve against LEGIVAL_DATA_ROOT (default ./data). Optional: MAX_MODEL_LEN (16384),
# MAX_CHARS (8000), GPU_UTIL (0.90).
# The "Phi" monitor in App. B is microsoft/Phi-3.5-mini-instruct.
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}/launch/common.sh"
if [ -n "${RUN:-}" ]; then
    row=$(awk -F'\t' -v r="monitor/results/$RUN.json" '$1 == r' monitor/paper_runs.tsv)
    [ -n "$row" ] || { echo "RUN=$RUN not in monitor/paper_runs.tsv"; exit 1; }
    IFS=$'\t' read -r OUTPUT INPUT MONITOR DATASET NATURAL MAX_MODEL_LEN MAX_CHARS NOTE <<< "$row"
    [ "$NATURAL" = 1 ] || NATURAL=
    [ -n "${NOTE:-}" ] && log "note: $NOTE"
fi
: "${INPUT:?}" "${OUTPUT:?}" "${MONITOR:?}" "${DATASET:?}"
ARGS=(--input "$INPUT" --output "$OUTPUT" --weak_monitor_model "$MONITOR" --dataset "$DATASET"
      --tensor_parallel_size 1 --gpu_memory_utilization "${GPU_UTIL:-0.90}" --max_model_len "${MAX_MODEL_LEN:-16384}"
      --max_reasoning_chars "${MAX_CHARS:-8000}" --checkpoint_every 100)
[ -n "${NATURAL:-}" ] && ARGS+=(--natural_errors)
log "run_monitor ${ARGS[*]}"
python -u monitor/run_monitor.py "${ARGS[@]}"
log "done"
