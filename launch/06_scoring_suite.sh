#!/bin/bash
#SBATCH --job-name=legival_scoring
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# 06_scoring_suite.sh: per-(dataset, teacher) metric tables (accuracy, length, redundancy, backtracking, FOTU, SOTU,
# reward-model means), cross-dataset / cross-student stability and the paper tables. Reads the DB (and
# outputs/reward_model_analysis/ unless NO_RM=1); writes $OUT_DIR/tables/*.csv etc.
# The paper used two runs (data bundle scores/main and scores/recomputed_cache); launch/06b_scoring_suite_paper_runs.sh
# reproduces both from the data bundle.
#
# Usage: sbatch launch/06_scoring_suite.sh
# Variables: DB_PATH (default outputs/traces.db), OUT_DIR (default outputs/scores), NO_RM=1,
#   CMD (default all; ranking|pareto|scatter|stability|paper_tables).
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}/launch/common.sh"
ARGS=(--db_path "${DB_PATH:-outputs/traces.db}" --outputs_dir outputs --out_dir "${OUT_DIR:-outputs/scores}")
[ -n "${NO_RM:-}" ] && ARGS+=(--no_reward_model)
log "scoring_suite_unified ${ARGS[*]} ${CMD:-all}"
python -u -m src.scripts.scoring_suite_unified "${ARGS[@]}" "${CMD:-all}"
log "done"
