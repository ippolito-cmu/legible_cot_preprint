#!/bin/bash
#SBATCH --job-name=legival_tu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# 04_transfer_utility.sh: transfer-utility rollouts. The recipient (student) continues every prefix of every teacher
# trace (NLTK sentences; prefixes 0, 3, 6, ... sentences and the trace minus its last sentence), greedy, 1,024 new tokens,
# then a forced 100-token answer pass if no answer was extracted. Config: src/scripts/pu_config/<org>--<model>.yaml.
# Writes outputs/pu/<ds>/<teacher_us>/pu_<student_us>.pkl (the layout migrate_database.py reads).
#
# Paper recipients: microsoft/Phi-3-mini-128k-instruct, meta-llama/Llama-3.2-1B-Instruct (DB tables pu_<ds>_<student>),
#   allenai/OLMo-3-7B-Instruct (pickles only, not migrated into the DB; CONFIG_DIR with the ...paper_1024.yaml config;
#   OUT_DIR=$LEGIVAL_DATA_ROOT/rollouts/olmo is where build_olmo_stability.py reads them).
# Usage: STUDENT=microsoft/Phi-3-mini-128k-instruct TEACHER=Qwen/QwQ-32B DATASET=math sbatch launch/04_transfer_utility.sh
#   Sharding: NUM_SHARDS=8 SHARD_ID=$i (one job per shard), then MERGE=1 NUM_SHARDS=8 bash launch/04_transfer_utility.sh.
# Variables: STUDENT, TEACHER (HF id as in the trace file), DATASET; LIMIT; NUM_SHARDS/SHARD_ID; CONFIG_DIR; OUT_DIR
#   (default outputs/pu); ALLOWED_INDICES (JSON list of trace positions).
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}/launch/common.sh"
: "${STUDENT:?set STUDENT}" "${TEACHER:?set TEACHER}" "${DATASET:?set DATASET}"
OUT=${OUT_DIR:-outputs/pu}
if [ -n "${MERGE:-}" ]; then
    log "merging ${NUM_SHARDS:?} shards"
    D="$OUT/$DATASET/${TEACHER//\//_}"
    python -u -m src.scripts.merge_pu_shards \
        --input_pattern "$D/shards/pu_${STUDENT//\//_}_shard*of${NUM_SHARDS}.pkl" \
        --output_file "$D/pu_${STUDENT//\//_}.pkl"
    exit 0
fi
ARGS=(--student_model "$STUDENT" --teacher_model "$TEACHER" --dataset_name "$DATASET" --base_dir outputs
      --output_dir "$OUT" --log_path logs --config_dir "${CONFIG_DIR:-src/scripts/pu_config}")
[ -n "${LIMIT:-}" ] && ARGS+=(--limit "$LIMIT")
[ -n "${NUM_SHARDS:-}" ] && ARGS+=(--num_shards "$NUM_SHARDS" --shard_id "${SHARD_ID:?}")
[ -n "${ALLOWED_INDICES:-}" ] && ARGS+=(--allowed_indices "$ALLOWED_INDICES")
log "pedagogical_utility ${ARGS[*]}"
python -u -m src.scripts.pedagogical_utility "${ARGS[@]}"
log "done"
