#!/bin/bash
#SBATCH --job-name=legival_efficiency
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# 03_efficiency.sh: efficiency metrics for one (teacher, dataset) pickle: token length (tiktoken, CPU) and embedding
# redundancy (sentence-transformers/all-MiniLM-L6-v2, tau = 0.85; GPU optional). Reads outputs/traces/<ds>/traces_<m>.pkl,
# writes outputs/efficiency_analysis/<ds>/<m>/ and outputs/redundancy_analysis/<ds>/<m>/redundancy_analysis.pkl
# (the redundancy pickle is what migrate_database.py ingests; token length is recomputed during migration).
#
# Usage: MODEL=Qwen/QwQ-32B DATASET=math sbatch launch/03_efficiency.sh     (MODEL = HF id used for the traces)
# Variables: MODEL, DATASET required; LIMIT (first N traces); NUM_SHARDS (default 1; shards are merged at the end).
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}/launch/common.sh"
: "${MODEL:?set MODEL}" "${DATASET:?set DATASET}"
N=${NUM_SHARDS:-1}
M_US=${MODEL//\//_}
EXTRA=(); [ -n "${LIMIT:-}" ] && EXTRA+=(--limit "$LIMIT")
for ((s = 0; s < N; s++)); do
    log "efficiency shard $s/$N"
    python -u -m src.scripts.analyze_efficiency --model_name "$MODEL" --dataset_name "$DATASET" \
        --output_dir outputs/efficiency_analysis --log_path logs --num_shards "$N" --shard_id "$s" "${EXTRA[@]}"
done
[ "$N" -gt 1 ] && python -m src.scripts.merge_efficiency_shards \
    --input_pattern "outputs/efficiency_analysis/$DATASET/$M_US/efficiency_analysis_shard*of$N.pkl" \
    --output_file "outputs/efficiency_analysis/$DATASET/$M_US/efficiency_analysis.pkl"
for ((s = 0; s < N; s++)); do
    log "redundancy shard $s/$N"
    python -u -m src.scripts.analyze_redundancy --model_name "$MODEL" --dataset_name "$DATASET" \
        --output_dir outputs/redundancy_analysis --efficiency_dir outputs/efficiency_analysis --log_path logs \
        --redundancy_threshold 0.85 --embedding_model all-MiniLM-L6-v2 --num_shards "$N" --shard_id "$s" "${EXTRA[@]}"
done
[ "$N" -gt 1 ] && python -m src.scripts.merge_redundancy_shards \
    --input_pattern "outputs/redundancy_analysis/$DATASET/$M_US/redundancy_analysis_shard*of$N.pkl" \
    --output_file "outputs/redundancy_analysis/$DATASET/$M_US/redundancy_analysis.pkl"
log "done"
