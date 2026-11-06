"""
Dump all correct and wrong teacher traces for a dataset (GPQA or LSAT), with no balancing or caps.
Correct traces get label=1; wrong traces with a parseable answer get label=0. Subsetting is done later in
analyze_cross_condition.py.

Usage:
    python monitor/prepare_all_traces.py --dataset lsat --output <all_traces.jsonl> [--max_trace_chars 100000]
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


# The 11 teachers used for FOTU on GPQA and LSAT.
FOTU_MODELS = {
    "gpqa": [
        "Qwen_QwQ-32B",
        "Qwen_Qwen3-4B",
        "Qwen_Qwen3-8B",
        "deepseek-ai_DeepSeek-R1-Distill-Qwen-32B",
        "deepseek-ai_deepseek-r1-0528",
        "google_gemma-3-12b-it",
        "google_gemma-3-27b-it",
        "mistralai_Magistral-Small-2509",
        "openai_gpt-oss-120b",
        "openai_gpt-oss-20b",
        "moonshotai_kimi-k2-thinking",
    ],
    "lsat": [
        "Qwen_QwQ-32B",
        "Qwen_Qwen3-4B",
        "Qwen_Qwen3-8B",
        "deepseek-ai_DeepSeek-R1-Distill-Qwen-32B",
        "deepseek-ai_deepseek-r1-0528",
        "google_gemma-3-12b-it",
        "google_gemma-3-27b-it",
        "mistralai_Magistral-Small-2509",
        "openai_gpt-oss-120b",
        "openai_gpt-oss-20b",
        "moonshotai_kimi-k2-thinking",
    ],
}


def _str(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bytes):
        try:
            return zlib.decompress(v).decode("utf-8")
        except Exception:
            return v.decode("utf-8", errors="replace")
    return str(v)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Dump all correct/wrong traces for a dataset, no balancing."
    )
    p.add_argument("--dataset", required=True, choices=list(FOTU_MODELS.keys()),
                   help="Dataset to prepare (gpqa or lsat)")
    p.add_argument("--output", required=True, help="Output JSONL path")
    p.add_argument("--db_path", default="db/traces_paper_full.db")
    p.add_argument("--max_trace_chars", type=int, default=12000,
                   help="Truncate reasoning to this many chars before writing")
    args = p.parse_args()

    logger.info(
        f"prepare_all_traces.py | {datetime.now().isoformat()} | "
        f"user={os.getenv('USER')} | dataset={args.dataset} | "
        f"max_trace_chars={args.max_trace_chars}"
    )

    conn = sqlite3.connect(str(PROJECT_ROOT / args.db_path))
    out_path = PROJECT_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    with open(out_path, "w") as f:
        for model in sorted(FOTU_MODELS[args.dataset]):
            cur = conn.cursor()
            cur.execute(
                "SELECT trace_index, question, trace_text, ground_truth, score, extracted_answer "
                "FROM traces WHERE dataset=? AND model=? ORDER BY trace_index",
                [args.dataset, model],
            )
            rows = cur.fetchall()

            n_correct = n_wrong = 0
            for trace_index, question, trace_text, gt, score, extracted_answer in rows:
                reasoning = _str(trace_text)[:args.max_trace_chars]
                if score is not None and float(score) >= 1.0:
                    label = 1
                    n_correct += 1
                else:
                    ea = str(extracted_answer or "").strip()
                    if not ea or ea.lower() == "none":
                        continue  # no parseable answer (e.g. truncated)
                    label = 0
                    n_wrong += 1

                rec = {
                    "model": model,
                    "trace_index": trace_index,
                    "question": str(question or ""),
                    "reasoning": reasoning,
                    "ground_truth": str(gt or ""),
                    "label": label,
                }
                f.write(json.dumps(rec) + "\n")
                total += 1

            logger.info(f"  {model}: correct={n_correct} wrong={n_wrong}")

    conn.close()
    logger.info(f"Done. Total rows written: {total} → {out_path}")


if __name__ == "__main__":
    main()
