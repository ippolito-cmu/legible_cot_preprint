#!/bin/bash
#SBATCH --job-name=legival_appendix
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# 09_appendix.sh: the appendix runs (App. A / D) that are not part of the main pipeline. TASK selects one:
#
# TASK=recipient RUN=<run> TEACHER=<HF id>   stronger / reasoning recipients and token prefixes (App. D), one teacher;
#   writes $LEGIVAL_DATA_ROOT/appendix/recipients/<dir>/<ds>/<teacher_us>/pu_<student_us>.pkl
#   (token-prefix runs: $LEGIVAL_DATA_ROOT/appendix/token_prefix/<ds>/...)
#   (use NUM_SHARDS/SHARD_ID for sharding and merge with src.scripts.merge_pu_shards as in 04_transfer_utility.sh).
#     14b_math | 14b_gpqa | 14b_lsat   Qwen/Qwen2.5-14B-Instruct, appendix/pu_config_14b
#                                      (MATH: 150-problem subsample, LSAT: 300; GPQA: all 448)
#     70b_math | 70b_gpqa              meta-llama/Llama-3.3-70B-Instruct (4 GPUs), pu_config_70b (MATH: 301-problem set)
#     r4b_think | r4b_response         Qwen/Qwen3-4B, prefix inside <think> (--think_prefill) or in the response channel,
#                                      pu_config_r4b, MATH 150-problem subsample
#     tokens_gpqa_phi | tokens_gpqa_llama   token-length prefixes (25 points) with the paper recipients, GPQA
# TASK=bt_panel STEP=<step>  three-judge backtracking panel (App. A; GEMINI_API_KEY; CPU):
#     judges504 -> subsample_submit -> subsample_collect -> plan -> run -> merge
#     (judges504 needs $LEGIVAL_DATA_ROOT/appendix/judge_panel/rubric_redundancy/rubric_judgments.csv, the 504-trace
#     sample definition; merge writes appendix/judge_panel/judgments.csv)
# TASK=detector   gemma-4-12b-it answer-commitment detector for GPQA/LSAT (App. D); separate environment
#   (requirements-detector.txt, LEGIVAL_VENV=<that venv>): candidates -> judge (2 shards) -> positions.
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}/launch/common.sh"
: "${TASK:?set TASK}"
DATA=${LEGIVAL_DATA_ROOT:-$REPO/data}
R=$DATA/appendix/recipients
SUB=appendix/subsamples
case "$TASK" in
recipient)
    : "${RUN:?}" "${TEACHER:?}"
    X=()
    case "$RUN" in
        14b_math)  S=Qwen/Qwen2.5-14B-Instruct; DS=math; C=appendix/pu_config_14b; O=$R/midsize_14b; X=(--sample_indices_file $SUB/math_subsample_150.json) ;;
        14b_gpqa)  S=Qwen/Qwen2.5-14B-Instruct; DS=gpqa; C=appendix/pu_config_14b; O=$R/midsize_14b ;;
        14b_lsat)  S=Qwen/Qwen2.5-14B-Instruct; DS=lsat; C=appendix/pu_config_14b; O=$R/midsize_14b; X=(--sample_indices_file $SUB/lsat_subsample_300.json) ;;
        70b_math)  S=meta-llama/Llama-3.3-70B-Instruct; DS=math; C=appendix/pu_config_70b; O=$R/big_70b; X=(--sample_indices_file $SUB/math_subsample_70b_301.json) ;;
        70b_gpqa)  S=meta-llama/Llama-3.3-70B-Instruct; DS=gpqa; C=appendix/pu_config_70b; O=$R/big_70b ;;
        r4b_think) S=Qwen/Qwen3-4B; DS=math; C=appendix/pu_config_r4b; O=$R/reasoning_student/think; X=(--sample_indices_file $SUB/math_subsample_150.json --think_prefill) ;;
        r4b_response) S=Qwen/Qwen3-4B; DS=math; C=appendix/pu_config_r4b; O=$R/reasoning_student/response; X=(--sample_indices_file $SUB/math_subsample_150.json) ;;
        tokens_gpqa_phi)   S=microsoft/Phi-3-mini-128k-instruct; DS=gpqa; C=src/scripts/pu_config; O=$DATA/appendix/token_prefix; X=(--prefix_mode tokens --n_prefix_points 25) ;;
        tokens_gpqa_llama) S=meta-llama/Llama-3.2-1B-Instruct; DS=gpqa; C=src/scripts/pu_config; O=$DATA/appendix/token_prefix; X=(--prefix_mode tokens --n_prefix_points 25) ;;
        *) echo "unknown RUN=$RUN"; exit 1 ;;
    esac
    A=(--student_model "$S" --teacher_model "$TEACHER" --dataset_name "$DS" --base_dir outputs --output_dir "$O"
       --log_path logs --config_dir "$C" "${X[@]}")
    [ -n "${NUM_SHARDS:-}" ] && A+=(--num_shards "$NUM_SHARDS" --shard_id "${SHARD_ID:?}")
    log "pedagogical_utility_recipients ${A[*]}"
    python -u appendix/pedagogical_utility_recipients.py "${A[@]}" ;;
bt_panel)
    : "${STEP:?}" "${GEMINI_API_KEY:?}"
    case "$STEP" in
        judges504) python -u appendix/multi_judge_backtracking.py --judges gemini-2.5-pro gemini-3.1-pro-preview ;;
        subsample_submit) python -u appendix/backtracking_batch_subsample.py submit --per_cell 20 --seed 1026 ;;
        subsample_collect) python -u appendix/backtracking_batch_subsample.py collect ;;
        plan|run|merge) python -u appendix/backtracking_batch_full.py "$STEP" --seed 1030 ;;
        *) echo "unknown STEP=$STEP"; exit 1 ;;
    esac ;;
detector)
    B=analysis/scripts
    python -u $B/llm_detector_prep.py
    OUT=${LEGIVAL_OUT_ROOT:-$REPO/regenerated}/cache
    for s in 0 1; do
        python -u $B/llm_detector_infer.py --prompt commit4 --model google/gemma-4-12b-it \
            --input "$OUT/mc_candidates.jsonl" --output "$OUT/mc_judged_commit4_s${s}of2.jsonl" --shard "$s/2"
    done
    python -u $B/llm_detector_post.py --argmax --threshold 0.5 --judged 'mc_judged_commit4_s*of2.jsonl' \
        --out answer_positions_llm_commit4.parquet --label llm_gemma4_12b_commit4_argmax ;;
*) echo "unknown TASK=$TASK"; exit 1 ;;
esac
log "done"
