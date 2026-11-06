#!/bin/bash
# reproduce_paper_tables.sh: Regenerate the paper's tables and figures from the released data bundle (CPU only).
# Runs the analysis/scripts builders in dependency order; outputs go to $LEGIVAL_OUT_ROOT/{tex,results,cache,logs}.
#
# Usage:
#   export LEGIVAL_DATA_ROOT=/path/to/bundle/data    # layout in README.md, "Data"
#   export LEGIVAL_DB=/path/to/traces_paper_full.db  # default $LEGIVAL_DATA_ROOT/db/traces_paper_full.db
#   export LEGIVAL_OUT_ROOT=/path/to/regenerated     # default ./regenerated
#   export LEGIVAL_PAPER_TEX=/path/to/paper_tex      # optional: copy captions, compare monitor tables
#   bash analysis/reproduce_paper_tables.sh [WORKERS]
#
# Step 0 copies in the inputs that are not recomputed on CPU: the GPU outputs of the gemma-4-12b-it answer-commitment
# detector (rerun with analysis/scripts/llm_detector_infer.py) and the human labels used to validate the detector.
set -euo pipefail
cd "$(dirname "$0")/.."
W=${1:-16}
: "${LEGIVAL_DATA_ROOT:?set LEGIVAL_DATA_ROOT to the data bundle root}"
OUT=${LEGIVAL_OUT_ROOT:-$PWD/regenerated}
export LEGIVAL_OUT_ROOT=$OUT
B=analysis/scripts
run() { echo "[$(date '+%F %T')] $*"; "$@"; }

echo "[$(date '+%F %T')] step 0: seed GPU / human-label inputs into $OUT"
mkdir -p "$OUT/cache" "$OUT/results/detector"
D="$LEGIVAL_DATA_ROOT/detector"
cp "$D"/judgments/mc_judged_commit4_s{0,1}of2.jsonl "$OUT/cache/"
cp -r "$D/labels/human_labels" "$D/validation/commit4_v1" "$D/labels/math_label" "$OUT/results/detector/"
cp "$D"/validation/{val_input.jsonl,audit2_input.jsonl,validation_set.json,audit2_items.json} "$D/labels/math_audit_labels.csv" \
   "$OUT/results/detector/"

echo "== answer leakage (App. D tab:robust_leak_*, tab:math_leak_regex, tab:robust_leak_validation)"
run python -u $B/llm_detector_prep.py                                   # cache/mc_candidates.jsonl (MC candidate sentences)
run python -u $B/build_leakage.py --workers "$W"                        # regex positions -> cache/answer_positions.parquet, results/leakage
run python -u $B/build_leak_bins.py
run python -u $B/llm_detector_post.py --argmax --threshold 0.5 --judged 'mc_judged_commit4_s*of2.jsonl' \
    --out answer_positions_llm_commit4.parquet --label llm_gemma4_12b_commit4_argmax
run python -u $B/build_leakage.py --workers "$W" --positions "$OUT/cache/answer_positions_llm_commit4.parquet" \
    --out_dir "$OUT/results/leakage_commit4"
LEAK_POSITIONS="$OUT/cache/answer_positions_llm_commit4.parquet" LEAK_OUT="$OUT/results/leakage_commit4" \
    run python -u $B/build_leak_bins.py
# MATH rule set: P1 boxed, P2 "answer is", P3 "therefore" + fallback (P4 "= GT" and P5 "so GT" excluded)
run python -u $B/leak_math_variants.py noP4P5
run python -u $B/leak_math_variants.py detections noP4P5
LEAK_POSITIONS="$OUT/cache/answer_positions_commit4_mathnoP4P5.parquet" LEAK_OUT="$OUT/results/leakage_commit4_mathnoP4P5" \
    run python -u $B/build_leak_bins.py
# position-independent outputs are shared with the commit4 run
cp "$OUT/results/leakage_commit4/early_prefix.csv" "$OUT/results/leakage_commit4/wrong_recovery.csv" \
   "$OUT/results/leakage_commit4_mathnoP4P5/"
run python -u $B/math_detector_audit.py                                 # results/detector/math_detections.parquet (audit table)
run python -u $B/build_detector_validation.py

echo "== wrong traces, curves, length, recipients (App. D)"
run python -u $B/build_wrong_battery.py
run python -u $B/build_wrong_curves.py
run python -u $B/build_teacher_curves.py
run python -u $B/build_length.py
run python -u $B/build_recipient.py
run python -u $B/build_robustness_tables.py

echo "== Table 1, SOTU, stability (main text, App. D/E)"
run python -u $B/build_ranktable.py
run python -u $B/build_sotu.py
run python -u $B/build_headline_ci.py                                  # tab:headline_ci (from build_sotu outputs)
run python -u $B/build_stability_stats.py
run python -u $B/build_olmo_stability.py

echo "== App. A tables"
run python -u $B/build_extraction.py
run python -u $B/build_backtracking_panel.py

echo "== monitor (App. B)"
run python -u $B/build_monitor.py
run python -u $B/build_monitor_floor.py

echo "== Figure 1 (needs cairosvg + fonts; optional)"
python -u $B/build_fig1_pipeline.py || echo "build_fig1_pipeline failed (optional figure step)"
echo "[$(date '+%F %T')] done -> $OUT"
