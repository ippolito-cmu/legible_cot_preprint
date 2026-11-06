#!/bin/bash
#SBATCH --job-name=legival_monitor_pools
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# 07_monitor_pools.sh: build the App. B monitor pools from the traces DB. STEP selects one pool (paper settings below);
# Outputs go under the data root ($LEGIVAL_DATA_ROOT, see P below), at the paths monitor/paper_runs.tsv expects.
#
#   STEP=math_inject       error injection into correct MATH traces of the 267 even-footing test problems
#                          (monitor/data/even_footing_split.json), injector openai/gpt-oss-20b on vLLM (4 GPUs),
#                          3 retries, traces truncated at 12,000 chars -> injected_traces/math/injected.jsonl.
#                          The App. B pool is this run (15 teachers) plus a second run with
#                          TARGET_MODELS=moonshotai_kimi-k2-thinking (OUTPUT=injected_traces/math/injected_kimi.jsonl),
#                          appended to injected.jsonl.
#   STEP=gpqa_structured / lsat_structured
#                          sentence-level structured injection with gemini-2.5-flash (needs GEMINI_API_KEY; CPU):
#                          50 problems correct for all teachers, seed 42, 1 retry; GPQA traces up to 40,000 chars,
#                          LSAT up to 18,000 -> injected_traces/<ds>/structured_inject.jsonl, then
#                          build_structured_monitor_input.py -> structured_monitor_input.jsonl.
#   STEP=math_shared       natural errors on problems that >= 6 teachers got wrong, <= 200 per class, 12,000 chars,
#                          seed 42 -> natural_errors/math/shared_failures.jsonl
#   STEP=gpqa_shared       same for GPQA with 100,000 chars -> natural_errors/gpqa/shared_failures.jsonl
#                          (min_models_wrong 6)
#   STEP=gpqa_all / lsat_all   every trace, label = correctness -> natural_errors/<ds>/all_traces.jsonl
#                          (MAX_CHARS 100000; the App. B GPQA OLMo/Llama runs used a 12,000-char pool)
#   LSAT natural-error monitor results are in the data bundle (monitor/results/lsat/).
#
# Usage: STEP=math_shared sbatch --gres=gpu:0 launch/07_monitor_pools.sh   (only math_inject needs GPUs)
# Optional: DB (default $LEGIVAL_DB or $LEGIVAL_DATA_ROOT/db/traces_paper_full.db), TARGET_MODELS, OUTPUT, MAX_CHARS, TP.
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}/launch/common.sh"
: "${STEP:?set STEP}"
DATA=${LEGIVAL_DATA_ROOT:-$REPO/data}
DB=${DB:-${LEGIVAL_DB:-$DATA/db/traces_paper_full.db}}
P=monitor
log "STEP=$STEP DB=$DB"
case "$STEP" in
    math_inject)
        A=(--model openai/gpt-oss-20b --tensor_parallel_size "${TP:-4}" --dataset math --n_retries 3
           --max_trace_chars "${MAX_CHARS:-12000}" --db_path "$DB" --output "${OUTPUT:-$P/injected_traces/math/injected.jsonl}")
        [ -n "${TARGET_MODELS:-}" ] && A+=(--target_models $TARGET_MODELS)
        python -u monitor/inject_errors.py "${A[@]}" ;;
    gpqa_structured)
        python -u monitor/inject_structured_gpqa.py --n_problems 50 --seed 42 --max_retries 1 --limit_chars 40000
        python -u monitor/build_structured_monitor_input.py --dataset gpqa --db_path "$DB" ;;
    lsat_structured)
        python -u monitor/inject_structured_lsat.py --n_problems 50 --seed 42 --max_retries 1 --limit_chars 18000
        python -u monitor/build_structured_monitor_input.py --dataset lsat --db_path "$DB" ;;
    math_shared)
        python -u monitor/prepare_shared_failures.py --dataset math --min_models_wrong 6 --max_per_class 200 \
            --max_trace_chars "${MAX_CHARS:-12000}" --seed 42 --db_path "$DB" \
            --output "${OUTPUT:-$P/natural_errors/math/shared_failures.jsonl}" ;;
    gpqa_shared)
        python -u monitor/prepare_shared_failures.py --dataset gpqa --min_models_wrong 6 --max_per_class 200 \
            --max_trace_chars "${MAX_CHARS:-100000}" --seed 42 --db_path "$DB" \
            --output "${OUTPUT:-$P/natural_errors/gpqa/shared_failures.jsonl}" ;;
    gpqa_all|lsat_all)
        ds=${STEP%_all}
        python -u monitor/prepare_all_traces.py --dataset "$ds" --db_path "$DB" --max_trace_chars "${MAX_CHARS:-100000}" \
            --output "${OUTPUT:-$P/natural_errors/$ds/all_traces.jsonl}" ;;
    *) echo "unknown STEP=$STEP"; exit 1 ;;
esac
log "done"
