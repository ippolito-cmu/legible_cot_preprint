#!/bin/bash
# 06b_scoring_suite_paper_runs.sh: the two scoring-suite runs whose tables feed Table 1, App. D cross-dataset stability
# and App. E full results (data bundle: scores/main and scores/recomputed_cache). "main": the DB as built.
# "recomputed_cache": a copy of the DB with all Phi-3.5-mini recipient rows removed (they affect only the
# MATH / Qwen3-4B cell; every other cell is identical). The released DB contains no Phi-3.5-mini rows.
#
# Usage: LEGIVAL_DATA_ROOT=/path/to/data bash launch/06b_scoring_suite_paper_runs.sh [main|recomputed_cache|both]
# Optional: LEGIVAL_DB (default $LEGIVAL_DATA_ROOT/db/traces_paper_full.db), OUTPUTS_DIR (reward-model pickles,
# default outputs), LEGIVAL_OUT_ROOT.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LEGIVAL_DATA_ROOT:?set LEGIVAL_DATA_ROOT}"
WHAT=${1:-both}
SRC=${LEGIVAL_DB:-$LEGIVAL_DATA_ROOT/db/traces_paper_full.db}
OUT=${LEGIVAL_OUT_ROOT:-$PWD/regenerated}/scores
mkdir -p "$OUT"

if [ "$WHAT" = main ] || [ "$WHAT" = both ]; then
  echo "[$(date)] main scoring suite -> $OUT/main"
  python -u -m src.scripts.scoring_suite_unified --db_path "$SRC" --outputs_dir "${OUTPUTS_DIR:-outputs}" \
      --out_dir "$OUT/main" all
fi

if [ "$WHAT" = recomputed_cache ] || [ "$WHAT" = both ]; then
  DST=$OUT/traces_recomputed_cache.db
  echo "[$(date)] DB copy without Phi-3.5-mini recipient rows -> $DST"
  [ -f "$DST" ] || { cp "$SRC" "$DST.partial" && mv "$DST.partial" "$DST"; }
  python -I - "$DST" <<'EOF'
import sqlite3, sys
c = sqlite3.connect(sys.argv[1])
for (t,) in c.execute("select name from sqlite_master where type='table'").fetchall():
    if 'student_model' not in [r[1] for r in c.execute(f"pragma table_info({t})")]:
        continue
    n = c.execute(f"select count(*) from {t} where student_model like '%phi_3_5%'").fetchone()[0]
    if n:
        c.execute(f"delete from {t} where student_model like '%phi_3_5%'")
        print(f"{t}: deleted {n} Phi-3.5-mini rows")
c.commit()
left = c.execute("select count(*) from pu_percentage_bins where student_model like '%phi_3_5%'").fetchone()[0]
multi = c.execute("select count(*) from (select dataset, teacher_model, count(distinct student_model) n "
                  "from pu_percentage_bins group by dataset, teacher_model having n>2)").fetchone()[0]
print(f"remaining Phi-3.5-mini rows: {left}; cells with >2 recipients: {multi}")
assert left == 0 and multi == 0
EOF
  python -u -m src.scripts.scoring_suite_unified --db_path "$DST" --outputs_dir "${OUTPUTS_DIR:-outputs}" \
      --out_dir "$OUT/recomputed_cache" all
fi
echo "[$(date)] done"
