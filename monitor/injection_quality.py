"""
Per-teacher length faithfulness of the injected traces (App. B, injection-quality table).
Ratio = len(injected_reasoning) / len(original_reasoning) in characters; reports n, median ratio and % in [0.85, 1.15].

Usage:
    python monitor/injection_quality.py [--out_csv results/monitor/inject_quality.csv]
"""

import argparse
import json
import logging
import os
import statistics
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from analysis import paths as _P  # noqa: E402

logger = logging.getLogger(__name__)
LO, HI = 0.85, 1.15
POOLS = {
    "math": "monitor/injected_traces/math/injected.jsonl",
    "gpqa": "monitor/injected_traces/gpqa/injected.jsonl",
    "lsat": "monitor/injected_traces/lsat/structured_monitor_input.jsonl",
}


def quality(pool_path: str) -> pd.DataFrame:
    """Per-teacher n, median length ratio and in-window share for one injection pool (JSONL)."""
    ratios = {}
    with open(pool_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            orig, inj = r.get("original_reasoning") or "", r.get("injected_reasoning")
            if not orig or inj is None:
                continue
            ratios.setdefault(r["model"], []).append(len(inj) / len(orig))
    rows = [{"teacher": m, "n": len(v), "median_ratio": statistics.median(v),
             "pct_in_window": 100.0 * sum(LO <= x <= HI for x in v) / len(v)} for m, v in ratios.items()]
    return pd.DataFrame(rows).sort_values("median_ratio").reset_index(drop=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Injection length-ratio validation (tab:inject_quality)")
    for ds, p in POOLS.items():
        ap.add_argument(f"--{ds}", default=p, help=f"{ds} pool (relative to LEGIVAL_DATA_ROOT); default {p}")
    ap.add_argument("--out_csv", default=os.path.join(_P.RESULTS, "monitor", "inject_quality.csv"))
    args = ap.parse_args()
    logger.info(f"Starting {__name__}: timestamp={datetime.now()}, user={os.getenv('USER')}")
    frames = []
    for ds in POOLS:
        p = getattr(args, ds)
        p = p if os.path.isabs(p) else _P.data(p)
        if not os.path.exists(p):
            logger.warning(f"{ds}: pool not found ({_P.rel(p)}), skipped")
            continue
        df = quality(p)
        df.insert(0, "dataset", ds)
        frames.append(df)
        for _, r in df.iterrows():
            logger.info(f"{ds:5s} {r.teacher:45s} n={r.n:4d} median={r.median_ratio:.3f} in-window={r.pct_in_window:.0f}%")
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    pd.concat(frames).to_csv(args.out_csv, index=False)
    logger.info(f"wrote {args.out_csv}")
