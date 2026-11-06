"""
Add the original (un-injected) trace text to an injected-trace JSONL so it can be fed to run_monitor.py.
Original traces are read from the traces DB; relative paths resolve against the data root.

Usage:
    python monitor/hydrate_injected.py --dataset gpqa --input <injected.jsonl> --output <hydrated.jsonl>
"""

import argparse
import json
import logging
import os
import sqlite3
import sys
import zlib
from datetime import datetime
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]   # release root
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from analysis import paths as _P  # noqa: E402
PROJECT_ROOT = Path(_P.DATA_ROOT)   # data bundle root: relative --input/--output/--db_path resolve here
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def _str(v) -> str:
    if v is None: return ""
    if isinstance(v, bytes):
        try: return zlib.decompress(v).decode("utf-8")
        except Exception: return v.decode("utf-8", errors="replace")
    return str(v)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--db_path", default="db/traces_paper_full.db")
    p.add_argument("--max_trace_chars", type=int, default=12000)
    args = p.parse_args()

    logger.info(f"hydrate_injected.py | {datetime.now().isoformat()} | dataset={args.dataset}")

    with open(PROJECT_ROOT / args.input) as f:
        rows = [json.loads(l) for l in f if l.strip()]

    ok_rows = [r for r in rows if r.get("status") == "ok"]
    logger.info(f"Loaded {len(rows)} rows, {len(ok_rows)} OK")

    conn = sqlite3.connect(str(PROJECT_ROOT / args.db_path))
    cur = conn.cursor()

    pairs = list({(r["model"], r["trace_index"]) for r in ok_rows})
    orig_map = {}
    for model, tidx in pairs:
        cur.execute(
            "SELECT trace_text FROM traces WHERE dataset=? AND model=? AND trace_index=?",
            [args.dataset, model, tidx]
        )
        row = cur.fetchone()
        if row:
            orig_map[(model, tidx)] = _str(row[0])[:args.max_trace_chars]
    conn.close()

    logger.info(f"Fetched {len(orig_map)}/{len(pairs)} original traces")

    out_path = PROJECT_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(out_path, "w") as f:
        for r in ok_rows:
            key = (r["model"], r["trace_index"])
            if key not in orig_map:
                continue
            r["original_reasoning"] = orig_map[key]
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            written += 1

    logger.info(f"Wrote {written} hydrated rows → {out_path}")


if __name__ == "__main__":
    main()
