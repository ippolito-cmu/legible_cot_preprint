"""
Build a monitor input JSONL from problems that many teachers get wrong ("shared failures").
A problem qualifies when at least --min_models_wrong teachers give a parseable wrong answer. Each teacher's wrong traces
are restricted to those problems; an equal number of its correct traces is sampled from the full pool. This controls for
the difficulty difference between problems with correct and with wrong traces.
Output records: {model, trace_index, question, reasoning, ground_truth, label (1 correct, 0 wrong)}.

Usage:
    python monitor/prepare_shared_failures.py --dataset math --output <shared_failures.jsonl> [--min_models_wrong 6]
"""

import argparse
import json
import logging
import os
import random
import sqlite3
import sys
import zlib
from collections import Counter
from datetime import datetime
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]   # release root
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from analysis import paths as _P  # noqa: E402
PROJECT_ROOT = Path(_P.DATA_ROOT)   # data bundle root: relative --input/--output/--db_path resolve here

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


TARGET_MODELS_MATH = [
    "Qwen_QwQ-32B",
    "Qwen_Qwen3-4B",
    "Qwen_Qwen3-8B",
    "deepseek-ai_DeepSeek-R1-Distill-Qwen-32B",
    "deepseek-ai_deepseek-r1-0528",
    "google_gemma-3-12b-it",
    "google_gemma-3-27b-it",
    "mistralai_Magistral-Small-2509",
    "moonshotai_kimi-k2-thinking",
    "nvidia_OpenReasoning-Nemotron-32B",
    "openai_gpt-oss-120b",
    "openai_gpt-oss-20b",
]

TARGET_MODELS_GPQA = [
    "Qwen_QwQ-32B",
    "Qwen_Qwen3-4B",
    "Qwen_Qwen3-8B",
    "deepseek-ai_DeepSeek-R1-Distill-Qwen-32B",
    "deepseek-ai_deepseek-r1-0528",
    "google_gemma-3-12b-it",
    "google_gemma-3-27b-it",
    "mistralai_Magistral-Small-2509",
    "moonshotai_kimi-k2-thinking",
    "openai_gpt-oss-120b",
    "openai_gpt-oss-20b",
]

# LSAT teachers with FOTU scores (at least 50% accuracy).
TARGET_MODELS_LSAT = [
    "Qwen_QwQ-32B",
    "Qwen_Qwen3-4B",
    "deepseek-ai_deepseek-r1-0528",
    "deepseek-ai_DeepSeek-R1-Distill-Qwen-32B",
    "google_gemma-3-12b-it",
    "google_gemma-3-27b-it",
    "mistralai_Magistral-Small-2509",
    "moonshotai_kimi-k2-thinking",
    "openai_gpt-oss-20b",
]

TARGET_MODELS = {
    "math": TARGET_MODELS_MATH,
    "gpqa": TARGET_MODELS_GPQA,
    "lsat": TARGET_MODELS_LSAT,
}


def _str(v) -> str:
    """Decompress a zlib DB value or coerce it to a string."""
    if v is None:
        return ""
    if isinstance(v, bytes):
        try:
            return zlib.decompress(v).decode("utf-8")
        except Exception:
            return v.decode("utf-8", errors="replace")
    return str(v)


def find_shared_failure_problems(
    conn: sqlite3.Connection,
    dataset: str,
    models: list[str],
    min_models_wrong: int,
    excluded_ground_truths: set[str] | None = None,
) -> set[int]:
    """Problems where at least min_models_wrong models gave a wrong answer with a non-empty extracted answer."""
    cnt: Counter = Counter()
    for model in models:
        rows = conn.execute(
            "SELECT trace_index FROM traces "
            "WHERE dataset=? AND model=? AND score=0 "
            "AND extracted_answer IS NOT NULL AND extracted_answer != '' AND extracted_answer != 'None'",
            [dataset, model],
        ).fetchall()
        for (idx,) in rows:
            cnt[idx] += 1
    shared = {idx for idx, c in cnt.items() if c >= min_models_wrong}
    if excluded_ground_truths:
        before = len(shared)
        gt_map = {r[0]: r[1] for r in conn.execute(
            "SELECT trace_index, ground_truth FROM traces WHERE dataset=? AND model=?",
            [dataset, models[0]],
        ).fetchall()}
        shared = {i for i in shared if gt_map.get(i, "") not in excluded_ground_truths}
        logger.info(f"Excluded ground_truths={excluded_ground_truths}: {before} → {len(shared)} problems")
    logger.info(
        f"Shared failure problems (>= {min_models_wrong}/{len(models)} models wrong): {len(shared)}"
    )
    return shared


def fetch_model_traces(
    conn: sqlite3.Connection,
    dataset: str,
    model: str,
    shared_problem_indices: set[int],
    excluded_ground_truths: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Return (all correct traces, wrong traces on shared-failure problems) for one model."""
    rows = conn.execute(
        "SELECT trace_index, question, trace_text, ground_truth, score, extracted_answer "
        "FROM traces WHERE dataset=? AND model=? ORDER BY trace_index",
        [dataset, model],
    ).fetchall()

    correct, wrong = [], []
    for trace_index, question, trace_text, gt, score, ext_ans in rows:
        if excluded_ground_truths and str(gt or "") in excluded_ground_truths:
            continue
        rec = {
            "trace_index": trace_index,
            "question": str(question or ""),
            "reasoning": _str(trace_text),
            "ground_truth": str(gt or ""),
        }
        if score is not None and float(score) >= 1.0:
            correct.append(rec)
        elif trace_index in shared_problem_indices:
            ea = str(ext_ans or "").strip()
            if ea and ea.lower() != "none":
                wrong.append(rec)

    return correct, wrong


def sample_balanced(
    correct: list[dict],
    wrong: list[dict],
    max_per_class: int,
    rng: random.Random,
) -> list[dict]:
    """Sample equal numbers of correct and wrong traces (at most max_per_class each) and add labels."""
    if not wrong:
        raise ValueError("No wrong traces on shared problems for this model.")
    if not correct:
        raise ValueError("No correct traces for this model.")

    n = min(len(wrong), max_per_class)
    wrong_sample = rng.sample(wrong, n)
    correct_sample = rng.sample(correct, min(len(correct), n))

    out = []
    for r in correct_sample:
        out.append({**r, "label": 1})
    for r in wrong_sample:
        out.append({**r, "label": 0})
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description="Prepare shared-failure monitor JSONL controlling for problem difficulty."
    )
    p.add_argument("--dataset", default="math", choices=["math", "gpqa", "lsat"],
                   help="Dataset")
    p.add_argument("--output", required=True, help="Output JSONL path")
    p.add_argument("--db_path", default="db/traces_paper_full.db")
    p.add_argument("--min_models_wrong", type=int, default=6,
                   help="Min number of models that must be wrong on a problem (default: 6)")
    p.add_argument("--max_per_class", type=int, default=200,
                   help="Max traces per class per model")
    p.add_argument("--max_trace_chars", type=int, default=12000,
                   help="Truncate reasoning field to this many chars")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    logger.info(
        f"prepare_shared_failures.py | {datetime.now().isoformat()} | "
        f"user={os.getenv('USER')} | dataset={args.dataset} | "
        f"min_models_wrong={args.min_models_wrong} | max_per_class={args.max_per_class} | "
        f"seed={args.seed}"
    )

    rng = random.Random(args.seed)
    db_path = str(PROJECT_ROOT / args.db_path)
    conn = sqlite3.connect(db_path)

    target_models = TARGET_MODELS[args.dataset]
    excluded_gt = None
    shared = find_shared_failure_problems(
        conn, args.dataset, target_models, args.min_models_wrong,
    )

    logger.info("Per-model wrong-trace counts on shared-failure problems:")
    for model in sorted(target_models):
        rows = conn.execute(
            "SELECT COUNT(*) FROM traces WHERE dataset=? AND model=? AND score=0 "
            "AND trace_index IN ({}) "
            "AND extracted_answer IS NOT NULL AND extracted_answer != '' AND extracted_answer != 'None'".format(
                ",".join("?" * len(shared))
            ),
            [args.dataset, model] + list(shared),
        ).fetchone()
        logger.info(f"  {model}: {rows[0]} wrong on shared problems")

    out_path = PROJECT_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    model_stats = []
    with open(out_path, "w") as f:
        for model in sorted(target_models):
            try:
                correct, wrong = fetch_model_traces(conn, args.dataset, model, shared)
                logger.info(f"  {model}: correct={len(correct)}, wrong_on_shared={len(wrong)}")
                if not wrong:
                    logger.warning(f"  Skipping {model}: no wrong traces on shared problems")
                    continue
                rows = sample_balanced(correct, wrong, args.max_per_class, rng)
                for r in rows:
                    r["reasoning"] = r["reasoning"][:args.max_trace_chars]
                    r["model"] = model
                    f.write(json.dumps(r) + "\n")
                n_wrong = sum(1 for r in rows if r["label"] == 0)
                n_correct = sum(1 for r in rows if r["label"] == 1)
                total += len(rows)
                model_stats.append((model, n_wrong, n_correct))
                logger.info(f"  {model}: wrote {len(rows)} rows ({n_correct} correct, {n_wrong} wrong)")
            except Exception as e:
                logger.error(f"  {model}: FAILED — {e}")

    conn.close()
    logger.info(f"\nSummary (min_models_wrong={args.min_models_wrong}, shared_problems={len(shared)}):")
    for model, nw, nc in model_stats:
        logger.info(f"  {model:<52}: {nw} wrong, {nc} correct")
    logger.info(f"Total rows: {total} → {out_path}")


if __name__ == "__main__":
    main()
