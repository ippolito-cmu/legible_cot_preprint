"""
detect_early_answers.py: Compute first-appearance percentile of ground truth answer in reasoning traces,
then correlate with trace-level FOTU and teacher-level FOTU/SOTU rank correlations (Spearman).

For each trace:
  - Finds the first character position where the ground truth answer appears in the trace text.
  - Computes first_appearance_pct = first_pos / len(trace_text)  (0=very early, 1=very late, None=not found)

Outputs one CSV per dataset plus summary.csv into --out_dir: trace-level correlations of FOTU with
first_appearance_pct, and teacher-level Spearman rho of earliness rank vs FOTU / SOTU / regression-rate rank.
The analysis scripts import _first_appearance_pct and _conclusory_patterns_math from this module.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sqlite3
import zlib
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _decompress_trace(raw) -> Optional[str]:
    """Decompress zlib-compressed trace bytes to string."""
    if raw is None:
        return None
    if isinstance(raw, bytes):
        try:
            return zlib.decompress(raw).decode("utf-8")
        except Exception:
            try:
                return raw.decode("utf-8")
            except Exception:
                return None
    return str(raw)


def _search_first(trace_text: str, patterns: List[str], flags: int = re.IGNORECASE) -> Optional[int]:
    """Return the character index of the earliest regex match across all patterns, or None."""
    earliest = None
    for pat in patterns:
        try:
            m = re.search(pat, trace_text, flags)
        except re.error:
            continue
        if m is not None:
            if earliest is None or m.start() < earliest:
                earliest = m.start()
    return earliest


def _conclusory_patterns_mc(gt: str) -> List[str]:
    """Return conclusory-context regex patterns for a multiple-choice answer letter."""
    g = re.escape(gt)
    return [
        # boxed answer
        rf"\\boxed\{{{g}\}}",
        # "the correct answer is/would be/must be X" — also "choice", "option"
        rf"(?:the\s+)?(?:correct\s+)?(?:answer|choice|option)(?:\s+is|\s+would\s+be|\s+must\s+be|\s+should\s+be)\s+(?:likely\s+)?(?:option\s+|choice\s+)?{g}\b",
        # "the answer is (X)" / "answer: X"
        rf"answer[:\s]+\(?{g}\)?(?:\s|$|\.)",
        # "So/Hence/Therefore[,] ... is [option] X" allowing words in between
        rf"(?:so|hence|therefore)[,.]\s+.{{0,80}}?\bis\s+(?:option\s+)?{g}(?:\s|$|[.!,])",
        # bare "therefore/hence/so X" at end of sentence
        rf"(?:so|hence|therefore)[,.]?\s+(?:the\s+)?(?:correct\s+)?(?:answer\s+(?:is|must\s+be)\s+)?{g}(?:\s|$|[.!,])",
        # "option X is correct" / "X is the correct answer"
        rf"(?:option\s+)?{g}\s+is\s+(?:the\s+)?correct",
        # "**X**" markdown bold (common in Mistral/Gemma)
        rf"\*\*{g}\*\*",
        # "Final Answer: X" or "Final answer: (X)"
        rf"[Ff]inal\s+[Aa]nswer[:\s]+\(?{g}\)?",
        # "the correct choice is X" / "correct option is X"
        rf"(?:the\s+)?correct\s+(?:choice|option)\s+(?:is|would\s+be)\s+{g}\b",
        # sentence ending "is X." or "is X\n" after reasoning conclusion words
        rf"(?:answer|choice|option|result|conclusion)\s+(?:is\s+)?(?:option\s+)?{g}[.\s]",
    ]


def _conclusory_patterns_math(gt: str) -> List[str]:
    """Return conclusory-context regex patterns for a MATH answer string."""
    g = re.escape(gt)
    return [
        # boxed answer — most reliable
        rf"\\boxed\{{{g}\}}",
        # "the answer is X" / "the final answer is X" with word boundary
        rf"(?:the\s+)?(?:final\s+)?answer\s+(?:is|should\s+be|must\s+be)\s+{g}(?:\b|$)",
        # "Therefore, ... X" at end of sentence
        rf"[Tt]herefore[,.].*?\b{g}\b",
        # "= X" near end (e.g. "equals X" or "= X.")
        rf"=\s*{g}\s*(?:$|\.|,|\n)",
        # "So the answer is X" / "So it is X"
        rf"[Ss]o(?:\s+the)?\s+(?:answer\s+(?:is|=)\s+)?{g}(?:\b|$)",
    ]


def _first_appearance_pct(trace_text: str, ground_truth: str, dataset: str) -> Optional[float]:
    """Return fraction of trace elapsed before ground truth answer first appears in a conclusory context.

    Uses dataset-specific regex patterns that match only conclusory phrasing
    (e.g. 'the correct answer is X', '\\boxed{X}'), not incidental occurrences
    in question text or mid-reasoning arithmetic. Returns a fraction in [0, 1], or None if not found.
    """
    if not trace_text or not ground_truth:
        return None

    n = len(trace_text)
    if n == 0:
        return None

    gt = ground_truth.strip()

    # GPQA / LSAT: single-letter multiple-choice — conclusory patterns only
    if dataset in ("gpqa", "lsat") and len(gt) == 1 and gt.isalpha():
        idx = _search_first(trace_text, _conclusory_patterns_mc(gt))
        return idx / n if idx is not None else None

    # CONNECTIONS: find earliest position where ALL words of any one answer group
    # have all appeared *after* the first 15% of the trace (skip question-listing zone).
    if dataset == "connections":
        try:
            gt_dict = json.loads(gt)
        except Exception:
            return None
        skip = int(n * 0.15)
        search_zone = trace_text[skip:]
        earliest_group_solved = None
        for group_words in gt_dict.values():
            positions = []
            for word in group_words:
                idx = search_zone.lower().find(word.lower())
                if idx < 0:
                    break
                positions.append(idx + skip)
            else:
                last_pos = max(positions)
                if earliest_group_solved is None or last_pos < earliest_group_solved:
                    earliest_group_solved = last_pos
        if earliest_group_solved is None:
            return None
        return earliest_group_solved / n

    # MATH: conclusory patterns + word-boundary fallback for non-trivial answers
    idx = _search_first(trace_text, _conclusory_patterns_math(gt))
    if idx is not None:
        return idx / n
    # Fallback: word-boundary search, but only for answers longer than 1 char
    # to avoid matching digits that are substrings of other numbers/words
    if len(gt) > 1:
        m = re.search(rf"(?<!\w){re.escape(gt)}(?!\w)", trace_text)
        if m:
            return m.start() / n
    return None


def load_traces_with_first_appearance(
    conn: sqlite3.Connection,
    dataset: str,
) -> pd.DataFrame:
    """Load traces for a dataset and compute first_appearance_pct per trace."""
    rows = conn.execute(
        """
        SELECT model, trace_index, trace_text, ground_truth
        FROM traces
        WHERE LOWER(dataset) = ?
        """,
        (dataset.lower(),),
    ).fetchall()

    logger.info(f"  Loaded {len(rows)} traces for {dataset}")

    records = []
    for model, trace_index, trace_raw, ground_truth in rows:
        trace_text = _decompress_trace(trace_raw)
        pct = _first_appearance_pct(trace_text, ground_truth, dataset) if trace_text else None
        records.append({
            "dataset": dataset,
            "model": str(model),
            "trace_index": int(trace_index) if trace_index is not None else None,
            "first_appearance_pct": pct,
        })

    return pd.DataFrame(records)


def load_trace_fotu(conn: sqlite3.Connection, dataset: str) -> pd.DataFrame:
    """Trace-level FOTU and regression rate from pu_trace_metrics, averaged across students."""
    rows = conn.execute(
        """
        SELECT teacher_model, trace_index, trace_fotu, trace_regression_rate
        FROM pu_trace_metrics
        WHERE LOWER(dataset) = ?
        """,
        (dataset.lower(),),
    ).fetchall()

    df = pd.DataFrame(rows, columns=["teacher_model", "trace_index", "trace_fotu", "trace_regression_rate"])
    # Average over students per (teacher_model, trace_index)
    agg = df.groupby(["teacher_model", "trace_index"], as_index=False).agg(
        trace_fotu_mean=("trace_fotu", "mean"),
        trace_rr_mean=("trace_regression_rate", "mean"),
    )
    agg["dataset"] = dataset
    return agg


def compute_teacher_fotu_sotu(
    conn: sqlite3.Connection,
    dataset: str,
) -> pd.DataFrame:
    """Teacher-level FOTU and SOTU from pu_percentage_bins."""
    rows = conn.execute(
        """
        SELECT teacher_model, student_model, bin_center, mean_correct, hazard_prob
        FROM pu_percentage_bins
        WHERE LOWER(dataset) = ?
        ORDER BY teacher_model, bin_center, student_model
        """,
        (dataset.lower(),),
    ).fetchall()

    by_bin: Dict[str, Dict[float, List[float]]] = {}
    hazard_by_student: Dict[Tuple[str, str], Dict[float, float]] = {}

    for (teacher, student, bin_center, mean_correct, hazard_prob) in rows:
        x, y = float(bin_center), float(mean_correct)
        by_bin.setdefault(teacher, {}).setdefault(x, []).append(y)
        hazard_by_student.setdefault((teacher, student), {})[x] = float(hazard_prob or 0.0)

    records = []
    for teacher, bins in by_bin.items():
        points = sorted([(x, float(np.mean(ys))) for x, ys in bins.items() if ys])
        fotu = float(np.mean([p[1] for p in points])) if points else None

        ents = []
        for (t, stu), hmap in hazard_by_student.items():
            if t != teacher:
                continue
            masses = np.array([float(hmap.get(x, 0.0)) for (x, _y) in points], dtype=float)
            total = float(np.sum(masses))
            if total <= 0:
                continue
            qv = masses / total
            eps = 1e-12
            h = -float(np.sum(qv * np.log(qv + eps)))
            denom = float(np.log(len(qv))) if len(qv) > 1 else 1.0
            ent = float(h / denom) if denom > 0 else 0.0
            if np.isfinite(ent):
                ents.append(ent)
        sotu = float(np.mean(ents)) if ents else None

        records.append({"dataset": dataset, "teacher_model": teacher, "fotu": fotu, "sotu": sotu})

    return pd.DataFrame(records)


def compute_teacher_regression_rate(
    conn: sqlite3.Connection,
    dataset: str,
) -> pd.DataFrame:
    """Teacher-level mean regression percentage (rr_pct, lower = better) from pu_regression_cache."""
    rows = conn.execute(
        """
        SELECT teacher_model, AVG(regression_percentage) AS rr_pct
        FROM pu_regression_cache
        WHERE LOWER(dataset) = ?
        GROUP BY teacher_model
        """,
        (dataset.lower(),),
    ).fetchall()
    return pd.DataFrame(rows, columns=["teacher_model", "rr_pct"])


def run_dataset(
    conn: sqlite3.Connection,
    dataset: str,
    out_dir: str,
) -> pd.DataFrame:
    """Run the first-appearance correlation analysis for one dataset; returns its summary row."""
    logger.info(f"Processing dataset: {dataset}")

    # --- Load first appearance
    df_traces = load_traces_with_first_appearance(conn, dataset)
    n_found = df_traces["first_appearance_pct"].notna().sum()
    n_total = len(df_traces)
    logger.info(f"  first_appearance found in {n_found}/{n_total} traces ({100*n_found/max(n_total,1):.1f}%)")

    # --- Load trace-level FOTU (join by teacher_model, trace_index)
    df_tfotu = load_trace_fotu(conn, dataset)

    # Join: traces.model = pu_trace_metrics.teacher_model, traces.trace_index = pu_trace_metrics.trace_index
    df_trace_merged = df_traces.merge(
        df_tfotu,
        left_on=["model", "trace_index"],
        right_on=["teacher_model", "trace_index"],
        how="inner",
    ).dropna(subset=["first_appearance_pct", "trace_fotu_mean"])

    logger.info(f"  Trace-level merged rows: {len(df_trace_merged)}")

    # --- Trace-level correlations (FOTU and regression rate vs earliness)
    pct_arr = df_trace_merged["first_appearance_pct"].astype(float).to_numpy()
    fotu_arr = df_trace_merged["trace_fotu_mean"].astype(float).to_numpy()
    rr_arr = df_trace_merged["trace_rr_mean"].dropna().astype(float).to_numpy()
    pct_for_rr = df_trace_merged.loc[df_trace_merged["trace_rr_mean"].notna(), "first_appearance_pct"].astype(float).to_numpy()

    def _safe_spearman(a, b):
        if len(a) >= 3:
            r, p = stats.spearmanr(a, b)
            return (float(r), float(p))
        return (None, None)

    spearman_fotu_r, spearman_fotu_p = _safe_spearman(fotu_arr, pct_arr)
    spearman_rr_r, spearman_rr_p = _safe_spearman(rr_arr, pct_for_rr)

    # --- Teacher-level: mean earliness per teacher
    df_teacher_early = (
        df_traces.dropna(subset=["first_appearance_pct"])
        .groupby("model", as_index=False)
        .agg(mean_first_appearance_pct=("first_appearance_pct", "mean"))
        .rename(columns={"model": "teacher_model"})
    )

    # Load teacher-level FOTU / SOTU and regression rate
    df_teacher_pu = compute_teacher_fotu_sotu(conn, dataset)
    df_teacher_rr = compute_teacher_regression_rate(conn, dataset)

    df_teacher = (
        df_teacher_early
        .merge(df_teacher_pu, on="teacher_model", how="inner")
        .merge(df_teacher_rr, on="teacher_model", how="left")
        .dropna(subset=["mean_first_appearance_pct", "fotu"])
    )
    logger.info(f"  Teacher-level rows for rank corr: {len(df_teacher)}")

    # Ranks: lower pct = rank 1 (earliest); higher FOTU = rank 1 (best); lower RR = rank 1 (best)
    df_teacher["rank_early"] = df_teacher["mean_first_appearance_pct"].rank(method="average", ascending=True)
    df_teacher["rank_fotu"]  = df_teacher["fotu"].rank(method="average", ascending=False)
    df_teacher["rank_sotu"]  = df_teacher["sotu"].rank(method="average", ascending=False)
    df_teacher["rank_rr"]    = df_teacher["rr_pct"].rank(method="average", ascending=True)  # lower RR = better = rank 1

    def _safe_spearman_rank(df, col_a, col_b):
        sub = df[[col_a, col_b]].dropna()
        if len(sub) >= 3:
            r, p = stats.spearmanr(sub[col_a], sub[col_b])
            return float(r), float(p)
        return None, None

    rho_early_fotu, p_early_fotu = _safe_spearman_rank(df_teacher, "rank_early", "rank_fotu")
    rho_early_sotu, p_early_sotu = _safe_spearman_rank(df_teacher, "rank_early", "rank_sotu")
    rho_early_rr,   p_early_rr   = _safe_spearman_rank(df_teacher, "rank_early", "rank_rr")

    # --- Save per-dataset detail CSV
    os.makedirs(out_dir, exist_ok=True)
    detail_path = os.path.join(out_dir, f"{dataset}_teacher_detail.csv")
    df_teacher.to_csv(detail_path, index=False)
    logger.info(f"  Saved teacher detail -> {detail_path}")

    result = {
        "dataset": dataset,
        "n_traces_total": n_total,
        "n_traces_with_answer": int(n_found),
        "pct_found": round(100 * n_found / max(n_total, 1), 1),
        # trace-level: spearman between trace_fotu and first_appearance_pct
        "trace_rho_fotu_vs_early": round(spearman_fotu_r, 4) if spearman_fotu_r is not None else None,
        "trace_p_fotu": round(spearman_fotu_p, 4) if spearman_fotu_p is not None else None,
        # trace-level: spearman between trace_rr and first_appearance_pct
        "trace_rho_rr_vs_early": round(spearman_rr_r, 4) if spearman_rr_r is not None else None,
        "trace_p_rr": round(spearman_rr_p, 4) if spearman_rr_p is not None else None,
        "n_trace_pairs": len(df_trace_merged),
        # teacher rank: earliness vs FOTU
        "teacher_rho_early_vs_fotu": round(rho_early_fotu, 4) if rho_early_fotu is not None else None,
        "teacher_p_early_vs_fotu": round(p_early_fotu, 4) if p_early_fotu is not None else None,
        # teacher rank: earliness vs SOTU
        "teacher_rho_early_vs_sotu": round(rho_early_sotu, 4) if rho_early_sotu is not None else None,
        "teacher_p_early_vs_sotu": round(p_early_sotu, 4) if p_early_sotu is not None else None,
        # teacher rank: earliness vs regression rate
        "teacher_rho_early_vs_rr": round(rho_early_rr, 4) if rho_early_rr is not None else None,
        "teacher_p_early_vs_rr": round(p_early_rr, 4) if p_early_rr is not None else None,
        "n_teachers": len(df_teacher),
    }
    return pd.DataFrame([result])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detect first correct-answer appearance in traces and correlate with PU.")
    p.add_argument("--db_path", default="outputs/traces.db", help="Path to SQLite DB")
    p.add_argument("--datasets", default="math,gpqa,lsat,connections", help="Comma-separated dataset list")
    p.add_argument("--out_dir", default="regenerated/results/first_appearance_corr", help="Output directory")
    return p.parse_args()


def main() -> None:
    logger.info(
        f"Starting detect_early_answers.py: timestamp={datetime.now()}, user={os.getenv('USER')}"
    )

    args = parse_args()
    datasets = [d.strip().lower() for d in args.datasets.split(",")]
    logger.info(f"Datasets: {datasets}")
    logger.info(f"DB: {args.db_path}")
    logger.info(f"Output dir: {args.out_dir}")

    conn = sqlite3.connect(args.db_path)

    all_results = []
    try:
        for dataset in datasets:
            result_row = run_dataset(conn, dataset, args.out_dir)
            all_results.append(result_row)
    finally:
        conn.close()

    df_all = pd.concat(all_results, ignore_index=True)

    # Print table
    print("\n" + "=" * 100)
    print("FIRST-APPEARANCE CORRELATION RESULTS")
    print("=" * 100)
    cols_display = [
        "dataset", "n_traces_with_answer", "pct_found",
        "trace_rho_fotu_vs_early", "trace_p_fotu",
        "trace_rho_rr_vs_early",   "trace_p_rr",
        "teacher_rho_early_vs_fotu", "teacher_p_early_vs_fotu",
        "teacher_rho_early_vs_sotu", "teacher_p_early_vs_sotu",
        "teacher_rho_early_vs_rr",   "teacher_p_early_vs_rr",
        "n_teachers",
    ]
    print(df_all[cols_display].to_string(index=False))
    print("=" * 100 + "\n")

    # Save summary CSV
    summary_path = os.path.join(args.out_dir, "summary.csv")
    df_all.to_csv(summary_path, index=False)
    logger.info(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
