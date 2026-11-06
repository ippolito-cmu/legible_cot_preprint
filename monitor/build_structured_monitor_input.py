"""
Convert the GPQA / LSAT structured-injection output into the monitor input pool.
Keeps injections with status clean or dirty and adds the original trace and question from the traces DB.

Usage:
    python monitor/build_structured_monitor_input.py --dataset gpqa
    (reads  <data>/.../injected_traces/<ds>/structured_inject.jsonl,
     writes structured_monitor_input.jsonl next to it)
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

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from analysis import paths as _P  # noqa: E402

logger = logging.getLogger(__name__)
KEEP_STATUS = ("clean", "dirty")
FIELDS = ["model", "trace_index", "question", "ground_truth", "original_reasoning", "injected_reasoning",
          "status", "wrong_answer", "ratio", "n_edits"]


def _str(v) -> str:
    """Decode a zlib-compressed DB text column (or pass a plain string through)."""
    if v is None:
        return ""
    if isinstance(v, bytes):
        return zlib.decompress(v).decode("utf-8")
    return str(v)


def build(dataset: str, inject_path: str, db_path: str) -> list:
    """Build monitor-input records (FIELDS keys, input order) from structured_inject.jsonl; KeyError if a trace is missing from the DB."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    out = []
    with open(inject_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") not in KEEP_STATUS:
                continue
            row = conn.execute("SELECT trace_text, question FROM traces WHERE dataset=? AND model=? AND trace_index=?",
                               [dataset, r["model"], r["trace_index"]]).fetchone()
            if row is None:
                raise KeyError(f"no trace for {dataset}/{r['model']}/{r['trace_index']}")
            rec = {"model": r["model"], "trace_index": r["trace_index"], "question": _str(row[1]),
                   "ground_truth": r["ground_truth"], "original_reasoning": _str(row[0]),
                   "injected_reasoning": r["new_trace"], "status": r["status"], "wrong_answer": r["wrong_answer"],
                   "ratio": r["ratio"], "n_edits": len(r["perturbations"])}
            out.append({k: rec[k] for k in FIELDS})
    conn.close()
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dataset", required=True, choices=["gpqa", "lsat"])
    ap.add_argument("--input", default=None, help="default: <data>/monitor/injected_traces/<ds>/structured_inject.jsonl")
    ap.add_argument("--output", default=None, help="default: .../structured_monitor_input.jsonl next to the input")
    ap.add_argument("--db_path", default=_P.DB_PATH)
    args = ap.parse_args()
    logger.info(f"Starting {__name__}: timestamp={datetime.now()}, user={os.getenv('USER')}, dataset={args.dataset}")
    base = Path(_P.data("monitor", "injected_traces", args.dataset))
    inp = args.input or str(base / "structured_inject.jsonl")
    outp = args.output or str(Path(inp).parent / "structured_monitor_input.jsonl")
    recs = build(args.dataset, inp, args.db_path)
    with open(outp, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    logger.info(f"wrote {len(recs)} records -> {outp}")
