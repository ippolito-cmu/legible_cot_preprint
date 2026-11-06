#!/bin/bash
#SBATCH --job-name=legival_migrate
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# 05_migrate_db.sh: build the SQLite database from the pipeline pickles: traces (+ token length, redundancy), backtracking
# judgments, transfer-utility rollouts split per (dataset, recipient) into pu_<ds>_<student>, and the FOTU/SOTU cache
# tables (pu_percentage_bins, pu_trace_metrics, ...). Reads outputs/{traces,redundancy_analysis,backtracking_analysis,pu}/,
# writes outputs/traces.db (or DB_PATH). The full paper DB needs ~150 GB RAM during the cache rebuild.
#
# Usage: sbatch launch/05_migrate_db.sh            (everything)
#        DATASET=math sbatch launch/05_migrate_db.sh (one dataset)
# Variables: DATASET (optional), DB_PATH (optional), FORCE=1 (delete + re-migrate).
source "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}/launch/common.sh"
ARGS=(--all)
[ -n "${DATASET:-}" ] && ARGS+=(--dataset "$DATASET")
[ -n "${DB_PATH:-}" ] && ARGS+=(--db_path "$DB_PATH")
[ -n "${FORCE:-}" ] && ARGS+=(--force)
log "migrate_database ${ARGS[*]}"
python -u migrate_database.py "${ARGS[@]}"
log "done"
