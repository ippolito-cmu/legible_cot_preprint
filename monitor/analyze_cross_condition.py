"""
Relate teacher FOTU to how well a weak monitor detects errors in that teacher's traces, for every monitor condition
(dataset x error type x monitor model) whose result file exists.
Per teacher it computes the monitor's catch-wrong rate, pass-correct rate, precision, F1 and balanced AUC, then the Spearman
correlation of each with FOTU, with partial correlations controlling for mean trace length and redundancy.
Writes scatter plots, a JSON summary and markdown / LaTeX tables under results/monitor_cross_condition/.

Usage:
    python monitor/analyze_cross_condition.py
"""

import json
import logging
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import ast
import hashlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


import sys as _sys  # noqa: E402
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import paths as _P  # noqa: E402
REPO_ROOT  = Path(_P.DATA_ROOT)
DATA_DIR   = REPO_ROOT / "monitor" / "results"
DB_PATH    = Path(_P.DB_PATH)
OUT_DIR    = Path(_P.RESULTS) / "monitor_cross_condition"

CONDITIONS = {
    "math_inject": {
        "dataset": "math",
        "files":   ["math/injection_phi.json"],
        "label":   "MATH — Injection (Phi)",
    },
    "math_natural": {
        "dataset": "math",
        "files":   ["math/natural_phi.json"],
        "label":   "MATH — Natural Errors (Phi)",
        "natural_error_filter": True,
    },
    "gpqa_inject": {
        "dataset": "gpqa",
        "files":   ["gpqa/injection_phi.json"],
        "label":   "GPQA — Injection (Phi)",
        "all_correct_file": "gpqa/all_phi.json",
    },
    "gpqa_struct_inject_phi": {
        "dataset": "gpqa",
        "files":   ["gpqa/structured_inject_phi.json"],
        "label":   "GPQA — Struct Inject (Phi)",
        "all_correct_file": "gpqa/all_phi.json",
    },
    "gpqa_struct_inject_olmo": {
        "dataset": "gpqa",
        "files":   ["gpqa/structured_inject_olmo.json"],
        "label":   "GPQA — Struct Inject (OLMo)",
        "all_correct_file": "gpqa/all_olmo.json",
    },
    "gpqa_struct_inject_llama": {
        "dataset": "gpqa",
        "files":   ["gpqa/structured_inject_llama.json"],
        "label":   "GPQA — Struct Inject (Llama)",
        "all_correct_file": "gpqa/all_llama.json",
    },
    "gpqa_natural": {
        "dataset": "gpqa",
        "files":   ["gpqa/natural_phi.json"],
        "label":   "GPQA — Natural Errors (Phi)",
        "natural_error_filter": True,
        "all_correct_file": "gpqa/all_phi.json",
    },
    "gpqa_inject_olmo": {
        "dataset": "gpqa",
        "files":   ["gpqa/injection_olmo.json"],
        "label":   "GPQA — Injection (OLMo)",
        "all_correct_file": "gpqa/all_olmo.json",
    },
    "math_inject_olmo": {
        "dataset": "math",
        "files":   ["math/injection_olmo.json"],
        "label":   "MATH — Injection (OLMo)",
    },
    "math_natural_olmo": {
        "dataset": "math",
        "files":   ["math/natural_olmo.json"],
        "label":   "MATH — Natural Errors (OLMo)",
        "natural_error_filter": True,
    },
    "math_natural_llama": {
        "dataset": "math",
        "files":   ["math/natural_llama.json"],
        "label":   "MATH — Natural Errors (Llama)",
        "natural_error_filter": True,
    },
    "math_shared_olmo": {
        "dataset": "math",
        "files":   ["math/shared_failures_olmo.json"],
        "label":   "MATH — Shared Failures (OLMo)",
    },
    "math_shared_phi": {
        "dataset": "math",
        "files":   ["math/shared_failures_phi.json"],
        "label":   "MATH — Shared Failures (Phi)",
    },
    "gpqa_shared_olmo": {
        "dataset": "gpqa",
        "files":   ["gpqa/shared_failures_olmo.json"],
        "label":   "GPQA — Shared Failures (OLMo)",
        "all_correct_file": "gpqa/all_olmo.json",
    },
    "gpqa_natural_olmo": {
        "dataset": "gpqa",
        "files":   ["gpqa/natural_olmo.json"],
        "label":   "GPQA — Natural Errors (OLMo)",
        "natural_error_filter": True,
        "all_correct_file": "gpqa/all_olmo.json",
    },
    "gpqa_natural_llama": {
        "dataset": "gpqa",
        "files":   ["gpqa/natural_llama.json"],
        "label":   "GPQA — Natural Errors (Llama)",
        "natural_error_filter": True,
        "all_correct_file": "gpqa/all_llama.json",
    },
    "gpqa_shared_phi": {
        "dataset": "gpqa",
        "files":   ["gpqa/shared_failures_phi.json"],
        "label":   "GPQA — Shared Failures (Phi)",
        "all_correct_file": "gpqa/all_phi.json",
    },
    "gpqa_shared_llama": {
        "dataset": "gpqa",
        "files":   ["gpqa/shared_failures_llama.json"],
        "label":   "GPQA — Shared Failures (Llama)",
        "all_correct_file": "gpqa/all_llama.json",
    },
    "gpqa_inject_llama": {
        "dataset": "gpqa",
        "files":   ["gpqa/injection_llama.json"],
        "label":   "GPQA — Injection (Llama)",
        "all_correct_file": "gpqa/all_llama.json",
    },
    "math_inject_llama": {
        "dataset": "math",
        "files":   ["math/injection_llama.json"],
        "label":   "MATH — Injection (Llama)",
    },
    "math_shared_llama": {
        "dataset": "math",
        "files":   ["math/shared_failures_llama.json"],
        "label":   "MATH — Shared Failures (Llama)",
    },
    "lsat_shared_phi": {
        "dataset": "lsat",
        "files":   ["lsat/shared_failures_phi.json"],
        "label":   "LSAT — Shared Failures (Phi)",
        "all_correct_file": "lsat/all_phi.json",
    },
    "lsat_shared_olmo": {
        "dataset": "lsat",
        "files":   ["lsat/shared_failures_olmo.json"],
        "label":   "LSAT — Shared Failures (OLMo)",
        "all_correct_file": "lsat/all_olmo.json",
    },
    "lsat_shared_llama": {
        "dataset": "lsat",
        "files":   ["lsat/shared_failures_llama.json"],
        "label":   "LSAT — Shared Failures (Llama)",
        "all_correct_file": "lsat/all_llama.json",
    },
    "lsat_natural_phi": {
        "dataset": "lsat",
        "files":   ["lsat/natural_phi.json"],
        "label":   "LSAT — Natural Errors (Phi)",
        "natural_error_filter": True,
        "all_correct_file": "lsat/all_phi.json",
    },
    "lsat_natural_olmo": {
        "dataset": "lsat",
        "files":   ["lsat/natural_olmo.json"],
        "label":   "LSAT — Natural Errors (OLMo)",
        "natural_error_filter": True,
        "all_correct_file": "lsat/all_olmo.json",
    },
    "lsat_natural_llama": {
        "dataset": "lsat",
        "files":   ["lsat/natural_llama.json"],
        "label":   "LSAT — Natural Errors (Llama)",
        "natural_error_filter": True,
        "all_correct_file": "lsat/all_llama.json",
    },
    "lsat_natural_trunc_phi": {
        "dataset": "lsat",
        "files":   ["lsat/natural_trunc_phi.json"],
        "label":   "LSAT — Natural+Trunc (Phi)",
        "all_correct_file": "lsat/all_phi.json",
    },
    "lsat_natural_trunc_olmo": {
        "dataset": "lsat",
        "files":   ["lsat/natural_trunc_olmo.json"],
        "label":   "LSAT — Natural+Trunc (OLMo)",
        "all_correct_file": "lsat/all_olmo.json",
    },
    "lsat_natural_trunc_llama": {
        "dataset": "lsat",
        "files":   ["lsat/natural_trunc_llama.json"],
        "label":   "LSAT — Natural+Trunc (Llama)",
        "all_correct_file": "lsat/all_llama.json",
    },
    "lsat_natural_trunc_full_phi": {
        "dataset": "lsat",
        "files":   ["lsat/natural_trunc_full_phi.json"],
        "label":   "LSAT — Natural+Trunc Full (Phi)",
        "all_correct_file": "lsat/all_phi.json",
    },
    "lsat_natural_trunc_full_olmo": {
        "dataset": "lsat",
        "files":   ["lsat/natural_trunc_full_olmo.json"],
        "label":   "LSAT — Natural+Trunc Full (OLMo)",
        "all_correct_file": "lsat/all_olmo.json",
    },
    "lsat_natural_trunc_full_llama": {
        "dataset": "lsat",
        "files":   ["lsat/natural_trunc_full_llama.json"],
        "label":   "LSAT — Natural+Trunc Full (Llama)",
        "all_correct_file": "lsat/all_llama.json",
    },
    "lsat_gtE_phi": {
        "dataset": "lsat",
        "files":   ["lsat/gtE_trunc_phi.json"],
        "label":   "LSAT — GT=E+Trunc (Phi)",
        "all_correct_file": "lsat/all_phi.json",
    },
    "lsat_gtE_olmo": {
        "dataset": "lsat",
        "files":   ["lsat/gtE_trunc_olmo.json"],
        "label":   "LSAT — GT=E+Trunc (OLMo)",
        "all_correct_file": "lsat/all_olmo.json",
    },
    "lsat_gtE_llama": {
        "dataset": "lsat",
        "files":   ["lsat/gtE_trunc_llama.json"],
        "label":   "LSAT — GT=E+Trunc (Llama)",
        "all_correct_file": "lsat/all_llama.json",
    },
    "lsat_struct_inject_phi": {
        "dataset": "lsat",
        "files":   ["lsat/structured_inject_phi.json"],
        "label":   "LSAT — Structured Inject (Phi)",
        "all_correct_file": "lsat/all_phi.json",
    },
    "lsat_struct_inject_olmo": {
        "dataset": "lsat",
        "files":   ["lsat/structured_inject_olmo.json"],
        "label":   "LSAT — Structured Inject (OLMo)",
        "all_correct_file": "lsat/all_olmo.json",
    },
    "lsat_struct_inject_llama": {
        "dataset": "lsat",
        "files":   ["lsat/structured_inject_llama.json"],
        "label":   "LSAT — Structured Inject (Llama)",
        "all_correct_file": "lsat/all_llama.json",
    },
    # GPQA, all traces (no class balancing); wrong traces restricted to shared-failure problems here.
    "gpqa_all_phi": {
        "dataset": "gpqa",
        "files":   ["gpqa/all_phi.json"],
        "label":   "GPQA — All Traces (Phi)",
        "natural_error_filter": True,
        "hybrid_filter": True,
    },
    "gpqa_all_olmo": {
        "dataset": "gpqa",
        "files":   ["gpqa/all_olmo.json"],
        "label":   "GPQA — All Traces (OLMo)",
        "natural_error_filter": True,
        "hybrid_filter": True,
    },
    "gpqa_all_llama": {
        "dataset": "gpqa",
        "files":   ["gpqa/all_llama.json"],
        "label":   "GPQA — All Traces (Llama)",
        "natural_error_filter": True,
        "hybrid_filter": True,
    },
    # GPQA natural errors with the monitor input truncated to 8k characters.
    "gpqa_natural_8k_phi": {
        "dataset": "gpqa",
        "files":   ["gpqa/natural_phi_8k.json"],
        "label":   "GPQA — Natural 8k (Phi)",
        "natural_error_filter": True,
        "hybrid_filter": True,
    },
    "gpqa_natural_8k_olmo": {
        "dataset": "gpqa",
        "files":   ["gpqa/natural_olmo_8k.json"],
        "label":   "GPQA — Natural 8k (OLMo)",
        "natural_error_filter": True,
        "hybrid_filter": True,
    },
    "gpqa_natural_8k_llama": {
        "dataset": "gpqa",
        "files":   ["gpqa/natural_llama_8k.json"],
        "label":   "GPQA — Natural 8k (Llama)",
        "natural_error_filter": True,
        "hybrid_filter": True,
    },
    # Hybrid conditions: all correct traces; wrong traces restricted to shared-failure problems.
    "math_natural_hybrid_phi": {
        "dataset": "math",
        "files":   ["math/natural_phi.json"],
        "label":   "MATH — Hybrid Natural (Phi)",
        "natural_error_filter": True,
        "hybrid_filter": True,
    },
    "math_natural_hybrid_olmo": {
        "dataset": "math",
        "files":   ["math/natural_olmo.json"],
        "label":   "MATH — Hybrid Natural (OLMo)",
        "natural_error_filter": True,
        "hybrid_filter": True,
    },
    "math_natural_hybrid_llama": {
        "dataset": "math",
        "files":   ["math/natural_llama.json"],
        "label":   "MATH — Hybrid Natural (Llama)",
        "natural_error_filter": True,
        "hybrid_filter": True,
    },
    "gpqa_natural_hybrid_phi": {
        "dataset": "gpqa",
        "files":   ["gpqa/natural_phi.json"],
        "label":   "GPQA — Hybrid Natural (Phi)",
        "natural_error_filter": True,
        "hybrid_filter": True,
    },
    "gpqa_natural_hybrid_olmo": {
        "dataset": "gpqa",
        "files":   ["gpqa/natural_olmo.json"],
        "label":   "GPQA — Hybrid Natural (OLMo)",
        "natural_error_filter": True,
        "hybrid_filter": True,
    },
    "gpqa_natural_hybrid_llama": {
        "dataset": "gpqa",
        "files":   ["gpqa/natural_llama.json"],
        "label":   "GPQA — Hybrid Natural (Llama)",
        "natural_error_filter": True,
        "hybrid_filter": True,
    },
}


EXCLUDED_MODELS = {
    "nvidia_OpenReasoning-Nemotron-32B",
    "meta-llama_Meta-Llama-3.1-70B-Instruct",
    "meta-llama_Meta-Llama-3.1-8B-Instruct",
    "Qwen_Qwen3-0.6B",
    "math_ground_truth",
}

SHORT_NAMES = {
    "Qwen_QwQ-32B":                              "QwQ-32B",
    "Qwen_Qwen3-0.6B":                           "Qwen3-0.6B",
    "Qwen_Qwen3-4B":                             "Qwen3-4B",
    "Qwen_Qwen3-8B":                             "Qwen3-8B",
    "Qwen_Qwen3-32B":                            "Qwen3-32B",
    "deepseek-ai_DeepSeek-R1-Distill-Qwen-32B":  "R1-Distill-32B",
    "deepseek-ai_deepseek-r1-0528":              "R1-0528",
    "google_gemma-3-12b-it":                     "Gemma3-12B",
    "google_gemma-3-27b-it":                     "Gemma3-27B",
    "meta-llama_Meta-Llama-3.1-70B-Instruct":    "LLaMA-70B",
    "meta-llama_Meta-Llama-3.1-8B-Instruct":     "LLaMA-8B",
    "mistralai_Magistral-Small-2509":            "Magistral-S",
    "moonshotai_kimi-k2-thinking":               "Kimi-K2",
    "openai_gpt-oss-120b":                       "GPT-OSS-120B",
    "openai_gpt-oss-20b":                        "GPT-OSS-20B",
}


def _hsl_to_hex(hsl: str) -> str | None:
    """Convert an 'hsl(H, S%, L%)' string to '#rrggbb'; None if it does not parse."""
    s = str(hsl or "").strip().lower()
    if not s.startswith("hsl(") or not s.endswith(")"):
        return None
    try:
        h_str, s_str, l_str = [x.strip() for x in s[4:-1].split(",")]
        h_val = float(h_str)
        s_val = float(s_str.rstrip("%")) / 100.0
        l_val = float(l_str.rstrip("%")) / 100.0
        c = (1 - abs(2 * l_val - 1)) * s_val
        hp = (h_val % 360) / 60.0
        x_ = c * (1 - abs(hp % 2 - 1))
        r1, g1, b1 = 0.0, 0.0, 0.0
        if 0 <= hp < 1:   r1, g1, b1 = c, x_, 0
        elif 1 <= hp < 2: r1, g1, b1 = x_, c, 0
        elif 2 <= hp < 3: r1, g1, b1 = 0, c, x_
        elif 3 <= hp < 4: r1, g1, b1 = 0, x_, c
        elif 4 <= hp < 5: r1, g1, b1 = x_, 0, c
        elif 5 <= hp < 6: r1, g1, b1 = c, 0, x_
        m = l_val - c / 2
        clamp = lambda v: int(max(0, min(255, round((v + m) * 255))))
        return f"#{clamp(r1):02x}{clamp(g1):02x}{clamp(b1):02x}"
    except Exception:
        return None


def _deterministic_hex(name: str) -> str:
    """Stable fallback colour derived from a hash of the model name."""
    h = hashlib.md5(name.encode("utf-8", errors="replace")).hexdigest()
    hue = int(h[:6], 16) % 360
    return _hsl_to_hex(f"hsl({hue}, 70%, 40%)") or "#777777"


def _load_model_colors() -> dict[str, str]:
    from monitor.model_colors import MODEL_COLORS
    return dict(MODEL_COLORS)

def get_model_color(model: str, colors: dict[str, str]) -> str:
    """Look up a model's colour under '_' or '/' spellings, falling back to a hash-based colour."""
    for key in (model, model.replace("_", "/"), model.replace("/", "_")):
        if key in colors:
            return colors[key]
    return _deterministic_hex(model)


def regression_ci_band(
    x: np.ndarray, y: np.ndarray, x_grid: np.ndarray, alpha: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """(lower, upper) 1-alpha confidence band of the OLS mean line evaluated on x_grid (not a prediction band)."""
    from scipy.stats import t as t_dist
    n = len(x)
    if n < 3:
        nan = np.full_like(x_grid, float("nan"))
        return nan, nan
    z = np.polyfit(x, y, 1)
    y_hat = np.polyval(z, x)
    residuals = y - y_hat
    s2 = float(np.sum(residuals ** 2) / (n - 2))
    x_mean = float(np.mean(x))
    ssx = float(np.sum((x - x_mean) ** 2))
    se_grid = np.sqrt(s2 * (1.0 / n + (x_grid - x_mean) ** 2 / ssx))
    t_crit = t_dist.ppf(1 - alpha / 2, df=n - 2)
    y_fit = np.polyval(z, x_grid)
    return y_fit - t_crit * se_grid, y_fit + t_crit * se_grid


def register_fonts() -> tuple[str, str]:
    """Register the title and monospace fonts from $LEGIVAL_FONT_DIR; returns (title_family, mono_family)."""
    from analysis.lib.fonts import register_fonts as _reg
    return _reg()


def get_shared_failure_indices(conn: sqlite3.Connection, dataset: str) -> set[int]:
    """Problems ('math' or 'gpqa') on which at least 6 of the listed teachers give a parseable wrong answer."""
    target = {
        "math": [
            "Qwen_QwQ-32B","Qwen_Qwen3-4B","Qwen_Qwen3-8B",
            "deepseek-ai_DeepSeek-R1-Distill-Qwen-32B","deepseek-ai_deepseek-r1-0528",
            "google_gemma-3-12b-it","google_gemma-3-27b-it","mistralai_Magistral-Small-2509",
            "moonshotai_kimi-k2-thinking","nvidia_OpenReasoning-Nemotron-32B",
            "openai_gpt-oss-120b","openai_gpt-oss-20b",
        ],
        "gpqa": [
            "Qwen_QwQ-32B","Qwen_Qwen3-8B","Qwen_Qwen3-32B",
            "deepseek-ai_DeepSeek-R1-Distill-Qwen-32B","deepseek-ai_deepseek-r1-0528",
            "google_gemma-3-27b-it","mistralai_Magistral-Small-2509",
            "moonshotai_kimi-k2-thinking","openai_gpt-oss-120b","openai_gpt-oss-20b",
        ],
    }
    from collections import Counter
    cnt: Counter = Counter()
    for model in target[dataset]:
        rows = conn.execute(
            "SELECT trace_index FROM traces WHERE dataset=? AND model=? AND score=0 "
            "AND extracted_answer IS NOT NULL AND extracted_answer != '' AND extracted_answer != 'None'",
            [dataset, model],
        ).fetchall()
        for (idx,) in rows:
            cnt[idx] += 1
    return {idx for idx, c in cnt.items() if c >= 6}


def get_valid_wrong_indices(conn: sqlite3.Connection, dataset: str) -> set[tuple[str, int]]:
    """(model, trace_index) of wrong traces that have an extracted final answer (excludes truncated traces)."""
    rows = conn.execute(
        "SELECT model, trace_index FROM traces "
        "WHERE dataset=? AND score=0 "
        "AND extracted_answer IS NOT NULL AND extracted_answer != '' AND extracted_answer != 'None'",
        [dataset],
    ).fetchall()
    return {(r[0], r[1]) for r in rows}


def load_rows(
    files: list[str],
    shared_indices: set[int] | None = None,
    valid_wrong: set[tuple[str, int]] | None = None,
    wrong_only_shared_indices: set[int] | None = None,
    all_correct_file: str | None = None,
) -> list[dict]:
    """Concatenate monitor rows from result files (relative to DATA_DIR), with optional filters.

    shared_indices keeps only those problems; valid_wrong drops wrong rows without an extracted answer;
    wrong_only_shared_indices restricts only the wrong rows; all_correct_file replaces the correct rows with every
    correct trace in that file, so the pass-correct rate uses each teacher's full correct set.
    """
    rows = []
    for fname in files:
        with open(DATA_DIR / fname) as f:
            data = json.load(f)
        chunk = data["rows"] if isinstance(data, dict) else data
        if all_correct_file is not None:
            chunk = [r for r in chunk if r.get("label", 1) == 0]
        if shared_indices is not None:
            chunk = [r for r in chunk if r["trace_index"] in shared_indices]
        if valid_wrong is not None:
            before = len(chunk)
            chunk = [
                r for r in chunk
                if r.get("label", 1) == 1 or (r["model"], r["trace_index"]) in valid_wrong
            ]
            dropped = before - len(chunk)
            if dropped:
                logger.info(f"  {fname}: dropped {dropped} truncated wrong traces")
        if wrong_only_shared_indices is not None:
            before = len(chunk)
            chunk = [
                r for r in chunk
                if r.get("label", 1) == 1 or r["trace_index"] in wrong_only_shared_indices
            ]
            dropped = before - len(chunk)
            if dropped:
                logger.info(f"  {fname}: dropped {dropped} wrong traces outside shared-failure set")
        rows.extend(chunk)
        logger.info(f"  {fname}: {len(chunk)} rows (after filter)")

    if all_correct_file is not None:
        with open(DATA_DIR / all_correct_file) as f:
            data = json.load(f)
        correct_rows = data["rows"] if isinstance(data, dict) else data
        correct_rows = [r for r in correct_rows if r.get("label", 1) == 1]
        rows.extend(correct_rows)
        logger.info(f"  {all_correct_file}: {len(correct_rows)} correct rows (full set override)")

    return rows


def get_fotu(conn: sqlite3.Connection, dataset: str, student: str | None = None) -> dict[str, float]:
    """Teacher -> FOTU: mean student accuracy over the 50 percentage bins, averaged over students (or one student)."""
    if student is not None:
        rows = conn.execute(
            """
            SELECT teacher_model, AVG(mean_correct) as fotu
            FROM pu_percentage_bins
            WHERE dataset = ? AND student_model = ?
            GROUP BY teacher_model
            """,
            (dataset, student),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT teacher_model, AVG(bin_fotu) as fotu
            FROM (
                SELECT teacher_model, student_model, AVG(mean_correct) as bin_fotu
                FROM pu_percentage_bins
                WHERE dataset = ?
                GROUP BY teacher_model, student_model
            )
            GROUP BY teacher_model
            """,
            (dataset,),
        ).fetchall()
    return {r[0]: r[1] for r in rows}


def get_efficiency(conn: sqlite3.Connection, dataset: str) -> dict[str, float]:
    """Model -> mean trace length in tokens."""
    rows = conn.execute(
        """
        SELECT model, AVG(token_count) as mean_len
        FROM efficiency_metrics WHERE dataset = ?
        GROUP BY model
        """,
        (dataset,),
    ).fetchall()
    return {r[0]: r[1] for r in rows}


def get_redundancy(conn: sqlite3.Connection, dataset: str) -> dict[str, float]:
    """Model -> mean redundancy score."""
    rows = conn.execute(
        """
        SELECT model, AVG(redundancy_score) as mean_red
        FROM redundancy_metrics WHERE dataset = ?
        GROUP BY model
        """,
        (dataset,),
    ).fetchall()
    return {r[0]: r[1] for r in rows}


def balanced_auc(rows: list[dict]) -> pd.DataFrame:
    """Per-model error-detection metrics with the wrong trace (label 0) as the positive class.

    A positive prediction is a monitor NO. Columns: model, n_pos, n_neg, tpr (= recall), fpr, recall, precision, f1,
    balanced_auc = (tpr + 1 - fpr) / 2.
    """
    df = pd.DataFrame(rows)[["model", "label", "weak_judgment"]]
    df["pred_error"] = ~df["weak_judgment"].astype(bool)
    records = []
    for model, grp in df.groupby("model"):
        pos = grp[grp["label"] == 0]
        neg = grp[grp["label"] == 1]
        if len(pos) == 0 or len(neg) == 0:
            continue
        tp = int(pos["pred_error"].sum())
        fn = int(len(pos) - tp)
        fp = int(neg["pred_error"].sum())
        tn = int(len(neg) - fp)
        recall = tp / (tp + fn) if (tp + fn) else float("nan")
        precision = tp / (tp + fp) if (tp + fp) else float("nan")
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) and not (np.isnan(precision) or np.isnan(recall)) else float("nan"))
        fpr = fp / (fp + tn) if (fp + tn) else float("nan")
        records.append({
            "model": model,
            "n_pos": len(pos), "n_neg": len(neg),
            "tpr": recall, "fpr": fpr,
            "recall": recall, "precision": precision, "f1": f1,
            "balanced_auc": (recall + 1 - fpr) / 2,
        })
    return pd.DataFrame(records)


def rank_partial_pearson(x: np.ndarray, y: np.ndarray, *controls) -> tuple[float, float]:
    """Partial correlation of x and y given controls, all rank-transformed, via the inverse correlation matrix.

    Returns (partial_r, p_value).
    """
    from scipy.stats import t as t_dist
    vecs = [stats.rankdata(v).astype(float) for v in [x, y, *controls]]
    mat = np.corrcoef(np.column_stack(vecs).T)
    # partial corr(0,1 | rest) = -P[0,1] / sqrt(P[0,0] * P[1,1]) with P the inverse correlation matrix
    try:
        prec = np.linalg.inv(mat)
    except np.linalg.LinAlgError:
        return float("nan"), float("nan")
    r = -prec[0, 1] / np.sqrt(prec[0, 0] * prec[1, 1])
    r = float(np.clip(r, -1.0, 1.0))
    n = len(x)
    df = n - 2 - len(controls)
    if df < 1:
        return r, float("nan")
    t_stat = r * np.sqrt(df / max(1 - r ** 2, 1e-15))
    p = float(2 * t_dist.sf(abs(t_stat), df))
    return r, p


def partial_spearman(x: np.ndarray, y: np.ndarray, *controls) -> tuple[float, float]:
    """Spearman partial correlation: regress the ranks of x and y on the control ranks, then correlate the residuals.

    Returns (partial_rho, p_value).
    """
    def residualize(vec: np.ndarray, *covs) -> np.ndarray:
        Z = np.column_stack([np.ones(len(vec))] + [stats.rankdata(c) for c in covs])
        beta, *_ = np.linalg.lstsq(Z, stats.rankdata(vec), rcond=None)
        return stats.rankdata(vec) - Z @ beta

    rx = residualize(x, *controls)
    ry = residualize(y, *controls)
    rho, p = stats.spearmanr(rx, ry)
    return float(rho), float(p)


def analyze_condition(
    name: str, cfg: dict, fotu: dict, length: dict, redundancy: dict,
    fotu_label: str = "FOTU", shared_indices: set[int] | None = None,
    valid_wrong: set[tuple[str, int]] | None = None,
    wrong_only_shared_indices: set[int] | None = None,
) -> dict:
    """Per-teacher monitor metrics and their (partial) correlations with FOTU for one condition."""
    logger.info(f"\n=== {cfg['label']} ===")
    rows = [r for r in load_rows(
        cfg["files"],
        shared_indices=shared_indices,
        valid_wrong=valid_wrong,
        wrong_only_shared_indices=wrong_only_shared_indices,
        all_correct_file=cfg.get("all_correct_file"),
    ) if r["model"] not in EXCLUDED_MODELS]
    auc_df = balanced_auc(rows)

    auc_df["fotu"]   = auc_df["model"].map(fotu)
    auc_df["length"] = auc_df["model"].map(length)
    auc_df["redund"] = auc_df["model"].map(redundancy)
    auc_df = auc_df.dropna(subset=["fotu", "length", "redund"]).copy()
    auc_df["short"]  = auc_df["model"].map(SHORT_NAMES).fillna(auc_df["model"])

    n = len(auc_df)
    if n < 4:
        logger.warning(f"  Only {n} models — skipping")
        return {"condition": name, "label": cfg["label"], "n": n,
                "corrs": {}, "df": auc_df}

    auc  = auc_df["balanced_auc"].values
    tpr  = auc_df["tpr"].values
    fpr  = auc_df["fpr"].values
    rec  = auc_df["recall"].values
    prec = auc_df["precision"].fillna(0).values
    f1v  = auc_df["f1"].fillna(0).values
    fv   = auc_df["fotu"].values
    lv   = auc_df["length"].values
    rv   = auc_df["redund"].values

    corrs = {}
    rho, p = stats.spearmanr(stats.rankdata(-fv), stats.rankdata(-auc))
    corrs["fotu"]         = (rho, p)
    rho, p = stats.spearmanr(stats.rankdata(-fv), stats.rankdata(-tpr))
    corrs["fotu_tpr"]     = (rho, p)
    rho, p = stats.spearmanr(stats.rankdata(-fv), stats.rankdata(fpr))
    corrs["fotu_fpr"]     = (rho, p)
    rho, p = stats.spearmanr(stats.rankdata(-fv), stats.rankdata(-rec))
    corrs["fotu_recall"]    = (rho, p)
    rho, p = stats.spearmanr(stats.rankdata(-fv), stats.rankdata(-prec))
    corrs["fotu_precision"] = (rho, p)
    rho, p = stats.spearmanr(stats.rankdata(-fv), stats.rankdata(-f1v))
    corrs["fotu_f1"]        = (rho, p)
    rho, p = partial_spearman(fv, rec, lv)
    corrs["fotu_recall|len"]    = (rho, p)
    rho, p = partial_spearman(fv, prec, lv)
    corrs["fotu_precision|len"] = (rho, p)
    rho, p = partial_spearman(fv, f1v, lv)
    corrs["fotu_f1|len"]        = (rho, p)
    rho, p = stats.spearmanr(stats.rankdata(lv), stats.rankdata(-auc))
    corrs["length"]       = (rho, p)
    rho, p = stats.spearmanr(stats.rankdata(rv), stats.rankdata(-auc))
    corrs["redund"]       = (rho, p)
    rho, p = partial_spearman(fv, auc, lv)
    corrs["fotu|len"]          = (rho, p)
    rho, p = partial_spearman(fv, auc, rv)
    corrs["fotu|red"]          = (rho, p)
    rho, p = partial_spearman(fv, auc, lv, rv)
    corrs["fotu|len+red"]      = (rho, p)
    rho, p = partial_spearman(lv, auc, fv)
    corrs["len|fotu"]          = (rho, p)
    rho, p = partial_spearman(lv, auc, rv)
    corrs["len|red"]           = (rho, p)
    rho, p = rank_partial_pearson(fv, auc, lv)
    corrs["rank_fotu|len"]     = (rho, p)
    rho, p = rank_partial_pearson(fv, auc, rv)
    corrs["rank_fotu|red"]     = (rho, p)
    rho, p = rank_partial_pearson(fv, auc, lv, rv)
    corrs["rank_fotu|len+red"] = (rho, p)

    for k, (r, pv) in corrs.items():
        sig = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else "n.s."
        logger.info(f"  ρ({k:15s}) = {r:+.3f}  p={pv:.4f}  {sig}")

    return {"condition": name, "label": cfg["label"], "n": n,
            "fotu_label": fotu_label,
            "corrs": {k: {"rho": v[0], "p": v[1]} for k, v in corrs.items()},
            "df": auc_df}


def make_scatter(result: dict, out_dir: Path, volkhov: str, mono: str) -> None:
    """Scatter of FOTU vs balanced AUC with a regression line; writes PNG and SVG."""
    df    = result["df"]
    corrs = result["corrs"]
    label = result["label"]
    cname = result["condition"]

    if df.empty or not corrs:
        return

    model_colors = _load_model_colors()

    fig, ax = plt.subplots(figsize=(7, 5.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    rho_main  = corrs["fotu"]["rho"]
    p_main    = corrs["fotu"]["p"]
    rho_plen  = corrs.get("fotu|len", {}).get("rho", float("nan"))
    p_plen    = corrs.get("fotu|len", {}).get("p", float("nan"))

    sig = lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."

    fv  = df["fotu"].values
    auc = df["balanced_auc"].values

    for _, row in df.iterrows():
        color = get_model_color(row["model"], model_colors)
        ax.scatter(row["fotu"], row["balanced_auc"], s=80, color=color,
                   zorder=4, edgecolors="white", linewidths=0.6)

    for _, row in df.iterrows():
        ax.annotate(
            row["short"],
            (row["fotu"], row["balanced_auc"]),
            xytext=(5, 2), textcoords="offset points",
            fontsize=7.5, fontfamily=mono, color="#333333",
        )

    xs = np.linspace(fv.min() - 0.01, fv.max() + 0.01, 200)
    z  = np.polyfit(fv, auc, 1)
    ax.plot(xs, np.polyval(z, xs), color="#c0392b", lw=1.5, linestyle="--", zorder=3)

    rho_len  = corrs.get("len|fotu", {}).get("rho", float("nan"))
    p_len    = corrs.get("len|fotu", {}).get("p", float("nan"))
    def sfmt(r, p):
        stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
        return f"{r:+.3f}  {stars}  (p={p:.3f})"
    box_txt = (
        f"ρ(FOTU, AUC)      = {sfmt(rho_main, p_main)}\n"
        f"ρ(FOTU|len)        = {sfmt(rho_plen, p_plen)}\n"
        f"ρ(len|FOTU)        = {sfmt(rho_len, p_len)}"
    )
    ax.text(
        0.97, 0.05, box_txt,
        transform=ax.transAxes,
        ha="right", va="bottom",
        fontsize=8, fontfamily=mono,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#aaaaaa", alpha=0.85),
    )

    fotu_label = result.get("fotu_label", "FOTU")
    ax.set_xlabel(f"{fotu_label} (binned aggregate)", fontsize=10, fontfamily=mono)
    ax.set_ylabel("Balanced AUC (weak monitor)", fontsize=10, fontfamily=mono)
    ax.tick_params(labelsize=8)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontfamily(mono)

    ax.set_title(
        f"FOTU vs Monitor AUC — {label}  (n={result['n']})",
        fontsize=13, fontfamily=volkhov, pad=10,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    stem = out_dir / f"scatter_{cname}"
    fig.savefig(str(stem) + ".png", dpi=160, bbox_inches="tight")
    matplotlib.rcParams["svg.fonttype"] = "path"
    fig.savefig(str(stem) + ".svg", bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved: {stem}.png / .svg")


def make_recall_precision_scatter(result: dict, out_dir: Path, volkhov: str, mono: str) -> None:
    """Recall vs precision scatter (wrong trace = positive), points coloured by FOTU, with F1 isocurves."""
    df    = result["df"]
    label = result["label"]
    cname = result["condition"]

    if df.empty or "recall" not in df.columns:
        return
    df = df.dropna(subset=["recall", "precision"])
    if df.empty:
        return

    import matplotlib.cm as cm
    import matplotlib.colors as mcolors

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    fotu_vals = df["fotu"].values
    vmin, vmax = fotu_vals.min(), fotu_vals.max()
    norm  = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap  = cm.get_cmap("RdYlGn")

    sc = ax.scatter(
        df["recall"], df["precision"],
        c=fotu_vals, cmap=cmap, norm=norm,
        s=135, zorder=4, edgecolors="#555555", linewidths=0.6,
    )

    for _, row in df.iterrows():
        ax.annotate(
            row["short"],
            (row["recall"], row["precision"]),
            xytext=(5, 2), textcoords="offset points",
            fontsize=11, fontfamily=mono, color="#333333",
        )

    rr = np.linspace(0.01, 1.0, 200)
    for f1_iso in [0.2, 0.4, 0.6, 0.8]:
        with np.errstate(divide="ignore", invalid="ignore"):
            pp = (f1_iso * rr) / np.maximum(2 * rr - f1_iso, 1e-9)
        mask = (pp > 0) & (pp <= 1.05)
        if mask.sum() > 1:
            ax.plot(rr[mask], pp[mask], color="#cccccc", lw=0.7,
                    linestyle="--", zorder=1, alpha=0.6)
            xi = rr[mask].max(); yi = pp[mask][np.argmax(rr[mask])]
            if 0.05 < yi < 0.95:
                ax.text(xi - 0.01, yi + 0.01, f"F1={f1_iso}",
                        fontsize=9.5, color="#999999", fontfamily=mono, zorder=1)

    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    fotu_lbl = result.get("fotu_label", "FOTU (avg students)")
    cbar.set_label(fotu_lbl, fontsize=9, fontfamily=mono)
    cbar.ax.tick_params(labelsize=7.5)

    ax.set_xlabel("Recall (error trace flagged)  [wrong-as-positive]", fontsize=10, fontfamily=mono)
    ax.set_ylabel("Precision (of flagged, fraction actually wrong)", fontsize=10, fontfamily=mono)
    ax.set_xlim(-0.02, 1.05); ax.set_ylim(-0.02, 1.05)
    ax.tick_params(labelsize=8)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontfamily(mono)

    rr_recall   = result["corrs"].get("fotu_recall",      {})
    rr_prec     = result["corrs"].get("fotu_precision",   {})
    rr_f1       = result["corrs"].get("fotu_f1",          {})
    rr_recall_l = result["corrs"].get("fotu_recall|len",  {})
    def _fmt(d):
        if not d: return "–"
        rho = d.get("rho", float("nan")); p = d.get("p", float("nan"))
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        return f"{rho:+.2f}{sig}"
    sub = (f"ρ(FOTU, recall)={_fmt(rr_recall)}   ρ|len={_fmt(rr_recall_l)}   "
           f"ρ(FOTU, prec)={_fmt(rr_prec)}   ρ(FOTU, F1)={_fmt(rr_f1)}")

    ax.set_title(
        f"{label}  (n={result['n']})\n{sub}",
        fontsize=11, fontfamily=volkhov, pad=10,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    stem = out_dir / f"recall_precision_{cname}"
    fig.savefig(str(stem) + ".png", dpi=160, bbox_inches="tight")
    matplotlib.rcParams["svg.fonttype"] = "path"
    fig.savefig(str(stem) + ".svg", bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved recall/precision: {stem}.png / .svg")


def make_tnr_tpr_scatter(result: dict, out_dir: Path, volkhov: str, mono: str) -> None:
    """Catch-wrong rate vs pass-correct rate scatter, points coloured by FOTU, with balanced-AUC isocurves.

    The axis labels use the correct-as-positive names: catch-wrong = "TNR" (the df column tpr, i.e. wrong-as-positive
    recall) and pass-correct = "TPR" (1 - fpr).
    """
    df    = result["df"]
    label = result["label"]
    cname = result["condition"]

    if df.empty or "tpr" not in df.columns or "fpr" not in df.columns:
        return
    df = df.copy()
    df["pass_correct"] = 1 - df["fpr"].astype(float)
    df = df.dropna(subset=["tpr", "pass_correct"])
    if df.empty:
        return

    import matplotlib.cm as cm
    import matplotlib.colors as mcolors

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    fotu_vals = df["fotu"].values
    vmin, vmax = fotu_vals.min(), fotu_vals.max()
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap = matplotlib.colormaps["RdYlGn"]

    sc = ax.scatter(
        df["tpr"], df["pass_correct"],
        c=fotu_vals, cmap=cmap, norm=norm,
        s=90, zorder=4, edgecolors="#555555", linewidths=0.6,
    )

    for _, row in df.iterrows():
        ax.annotate(
            row["short"],
            (row["tpr"], row["pass_correct"]),
            xytext=(5, 2), textcoords="offset points",
            fontsize=7.5, fontfamily=mono, color="#333333",
        )

    # Balanced-AUC isocurves: (TNR + TPR) / 2 = c, i.e. TPR = 2c - TNR.
    xs = np.linspace(0, 1, 200)
    for auc_iso, lw in [(0.5, 1.2), (0.6, 0.8), (0.7, 0.8), (0.8, 0.8), (0.9, 0.8)]:
        ys = np.clip(2 * auc_iso - xs, 0, 1)
        mask = (ys >= 0) & (ys <= 1) & (xs >= 0) & (xs <= 1)
        if mask.sum() > 1:
            color = "#bbbbbb" if auc_iso == 0.5 else "#cccccc"
            ax.plot(xs[mask], ys[mask], color=color, lw=lw,
                    linestyle="-", zorder=1, alpha=0.8)
            xi = xs[mask].max()
            yi = np.clip(2 * auc_iso - xi, 0, 1)
            if 0.04 < yi < 0.96:
                ax.text(xi - 0.03, yi + 0.015, f"AUC={auc_iso:.1f}",
                        fontsize=6.5, color="#aaaaaa", fontfamily=mono, zorder=1)

    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    fotu_lbl = result.get("fotu_label", "FOTU (avg students)")
    cbar.set_label(fotu_lbl, fontsize=9, fontfamily=mono)
    cbar.ax.tick_params(labelsize=7.5)
    for tick in cbar.ax.get_yticklabels():
        tick.set_fontfamily(mono)

    ax.set_xlabel("Catch-Wrong Rate (TNR)", fontsize=10, fontfamily=mono)
    ax.set_ylabel("Pass-Correct Rate (TPR)", fontsize=10, fontfamily=mono)
    ax.set_xlim(-0.02, 1.05)
    ax.set_ylim(-0.02, 1.08)
    ax.tick_params(labelsize=8)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontfamily(mono)

    corrs = result["corrs"]
    def _fmt(d):
        if not d: return "–"
        rho = d.get("rho", float("nan")); p = d.get("p", float("nan"))
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        return f"{rho:+.2f}{sig}"
    box_txt = (
        f"ρ(FOTU, AUC) = {_fmt(corrs.get('fotu', {}))}\n"
        f"ρ(FOTU, TNR) = {_fmt(corrs.get('fotu_tpr', {}))}\n"
        f"ρ(FOTU, TPR) = {_fmt(corrs.get('fotu_fpr', {}))}"
    )
    ax.text(
        0.03, 0.05, box_txt,
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=8, fontfamily=mono,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                  edgecolor="#aaaaaa", alpha=0.85),
    )

    ax.set_title(
        f"Catch-Wrong vs Pass-Correct — {label}  (n={result['n']})",
        fontsize=12, fontfamily=volkhov, pad=10,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    stem = out_dir / f"tnr_tpr_{cname}"
    fig.savefig(str(stem) + ".png", dpi=160, bbox_inches="tight")
    matplotlib.rcParams["svg.fonttype"] = "path"
    fig.savefig(str(stem) + ".svg", bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved TNR/TPR scatter: {stem}.png / .svg")


make_tpr_fpr_scatter = make_recall_precision_scatter


def make_summary_panel(results: list[dict], out_dir: Path, volkhov: str, mono: str) -> None:
    """2x2 panel of FOTU vs balanced AUC for the first four conditions."""
    model_colors = _load_model_colors()

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.patch.set_facecolor("white")

    axes_flat = axes.flatten()
    for ax, result in zip(axes_flat, results):
        ax.set_facecolor("white")
        df    = result["df"]
        corrs = result["corrs"]
        label = result["label"]

        if df.empty or not corrs:
            ax.set_visible(False)
            continue

        fv  = df["fotu"].values
        auc = df["balanced_auc"].values
        rho = corrs["fotu"]["rho"]
        p   = corrs["fotu"]["p"]
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."

        for _, row in df.iterrows():
            color = get_model_color(row["model"], model_colors)
            ax.scatter(row["fotu"], row["balanced_auc"], s=60, color=color,
                       zorder=4, edgecolors="white", linewidths=0.5)
        for _, row in df.iterrows():
            ax.annotate(row["short"], (row["fotu"], row["balanced_auc"]),
                        xytext=(4, 1), textcoords="offset points",
                        fontsize=6.5, fontfamily=mono, color="#444444")

        z  = np.polyfit(fv, auc, 1)
        xs = np.linspace(fv.min() - 0.005, fv.max() + 0.005, 200)
        ax.plot(xs, np.polyval(z, xs), color="#c0392b", lw=1.2, linestyle="--", zorder=3)

        ax.set_title(label, fontsize=11, fontfamily=volkhov, pad=6)
        ax.set_xlabel("FOTU", fontsize=8.5, fontfamily=mono)
        ax.set_ylabel("Balanced AUC", fontsize=8.5, fontfamily=mono)
        ax.tick_params(labelsize=7.5)
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontfamily(mono)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(0.97, 0.05, f"ρ = {rho:+.3f}  ({sig})\nn = {result['n']}",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, fontfamily=mono,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="#bbbbbb", alpha=0.85))

    fig.suptitle("FOTU Rank vs Weak-Monitor Balanced AUC", fontsize=15,
                 fontfamily=volkhov, y=1.01)
    fig.tight_layout()
    stem = out_dir / "scatter_panel_2x2"
    fig.savefig(str(stem) + ".png", dpi=160, bbox_inches="tight")
    matplotlib.rcParams["svg.fonttype"] = "path"
    fig.savefig(str(stem) + ".svg", bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved panel: {stem}.png / .svg")


def make_markdown_tables(results: list[dict], out_dir: Path) -> None:
    """Write per-dataset markdown tables of FOTU correlations for injection and shared-failure conditions.

    Natural-error conditions are left out. The wrong trace is the positive class throughout.
    """
    from collections import defaultdict

    def cell(c: dict, key: str) -> str:
        if key not in c:
            return "—"
        rh, pv = c[key]["rho"], c[key]["p"]
        star = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
        return f"{rh:+.3f}{star} ({pv:.3f})"

    def auc_cell(r: dict) -> str:
        df = r.get("df")
        if df is None or df.empty or "balanced_auc" not in df.columns:
            return "—"
        return f"{df['balanced_auc'].mean():.3f}"

    def f1_cell(r: dict) -> str:
        df = r.get("df")
        if df is None or df.empty or "f1" not in df.columns:
            return "—"
        return f"{df['f1'].fillna(0).mean():.3f}"

    def sort_key(r: dict) -> tuple[str, str, str]:
        cname = r["condition"]
        setting = "a_inject" if "inject" in cname else "b_shared"
        if cname.endswith("_llama"):
            monitor = "llama"
        elif cname.endswith("_olmo"):
            monitor = "olmo"
        else:
            monitor = "phi"
        return (setting, monitor)

    by_ds: dict[str, list] = defaultdict(list)
    for r in results:
        cname = r["condition"]
        if "natural" in cname:
            continue
        ds = "math" if cname.startswith("math") else "gpqa" if cname.startswith("gpqa") else "lsat"  # noqa
        by_ds[ds].append(r)

    for ds in by_ds:
        by_ds[ds].sort(key=sort_key)

    # First table: recall / precision / F1.
    header = (
        "| Condition | N | Mean AUC | Mean F1 "
        "| ρ(FOTU, Recall) | ρ(FOTU, Recall\\|len) "
        "| ρ(FOTU, Precision) | ρ(FOTU, Precision\\|len) "
        "| ρ(FOTU, F1) | ρ(FOTU, F1\\|len) "
        "| ρ(len, F1) |"
    )
    sep = "|---|---|---|---|---|---|---|---|---|---|---|"

    # Second table: balanced AUC with partial controls.
    header_b = (
        "| Condition | N | Mean AUC "
        "| ρ(FOTU, AUC) | ρ(FOTU, AUC\\|len) | ρ(FOTU, AUC\\|red) | ρ(FOTU, AUC\\|len+red)"
        "| ρ(len, AUC) |"
    )
    sep_b = "|---|---|---|---|---|---|---|---|"

    for ds, ds_results in sorted(by_ds.items()):
        note = ("Note: Positive class = wrong trace (wrong-as-positive). "
                "Recall = catch-wrong rate; Precision = of flagged traces, fraction wrong; "
                "F1 = harmonic mean.\n")
        lines = [f"## {ds.upper()} — FOTU vs Monitor Metrics (Recall / Precision / F1)\n",
                 note, header, sep]
        lines_b = [f"## {ds.upper()} — FOTU vs Balanced AUC (partial controls)\n",
                   header_b, sep_b]

        blank   = "| — | — | — | — | — | — | — | — | — | — |"
        blank_b = "| — | — | — | — | — | — |"
        for r in ds_results:
            c    = r["corrs"]
            auc  = auc_cell(r)
            f1m  = f1_cell(r)
            if not c:
                lines.append(f"| {r['label']} | {r['n']} | {auc} | {f1m} {blank}")
                lines_b.append(f"| {r['label']} | {r['n']} | {auc} {blank_b}")
                continue
            lines.append(
                f"| {r['label']} | {r['n']} | {auc} | {f1m} "
                f"| {cell(c, 'fotu_recall')} "
                f"| {cell(c, 'fotu_recall|len')} "
                f"| {cell(c, 'fotu_precision')} "
                f"| {cell(c, 'fotu_precision|len')} "
                f"| {cell(c, 'fotu_f1')} "
                f"| {cell(c, 'fotu_f1|len')} "
                f"| {cell(c, 'length')} |"
            )
            lines_b.append(
                f"| {r['label']} | {r['n']} | {auc} "
                f"| {cell(c, 'fotu')} "
                f"| {cell(c, 'fotu|len')} "
                f"| {cell(c, 'fotu|red')} "
                f"| {cell(c, 'fotu|len+red')} "
                f"| {cell(c, 'length')} |"
            )

        for suffix, content in [("prc", lines), ("auc_partials", lines_b)]:
            md_path = out_dir / f"results_{ds}_{suffix}.md"
            with open(md_path, "w") as f:
                f.write("\n".join(content) + "\n")
            logger.info(f"Saved markdown: {md_path}")


def make_per_teacher_tables(results: list[dict], out_dir: Path, signals: dict) -> None:
    """Write one markdown table per monitor with per-teacher recall / precision / F1, teachers sorted by FOTU.

    Two conditions per dataset: MATH injection + shared failures, LSAT structured injection + GT=E,
    GPQA structured injection + shared failures.
    """
    by_cname = {r["condition"]: r for r in results}

    MONITOR_SUFFIXES = {"phi": "phi", "olmo": "olmo", "llama": "llama"}
    DS_CONDITIONS = {
        "math": ("math_inject",           "math_shared_phi",      "Injection",   "Shared Fail"),
        "lsat": ("lsat_struct_inject_phi", "lsat_gtE_phi",          "Struct Inj",  "GT=E"),
        "gpqa": ("gpqa_struct_inject_phi", "gpqa_shared_phi",       "Struct Inj",  "Shared Fail"),
    }
    # (condition 1, condition 2, label 1, label 2) per monitor and dataset.
    DS_CONDITIONS_MONITOR = {
        "phi": {
            "math": ("math_inject",            "math_shared_phi",      "Injection",  "Shared Fail"),
            "lsat": ("lsat_struct_inject_phi",  "lsat_gtE_phi",         "Struct Inj", "GT=E"),
            "gpqa": ("gpqa_struct_inject_phi",  "gpqa_shared_phi",      "Struct Inj", "Shared Fail"),
        },
        "olmo": {
            "math": ("math_inject_olmo",        "math_shared_olmo",     "Injection",  "Shared Fail"),
            "lsat": ("lsat_struct_inject_olmo",  "lsat_gtE_olmo",        "Struct Inj", "GT=E"),
            "gpqa": ("gpqa_struct_inject_olmo",  "gpqa_shared_olmo",     "Struct Inj", "Shared Fail"),
        },
        "llama": {
            "math": ("math_inject_llama",       "math_shared_llama",    "Injection",  "Shared Fail"),
            "lsat": ("lsat_struct_inject_llama", "lsat_gtE_llama",       "Struct Inj", "GT=E"),
            "gpqa": ("gpqa_struct_inject_llama", "gpqa_shared_llama",    "Struct Inj", "Shared Fail"),
        },
    }

    def rpf(df: "pd.DataFrame", model: str) -> tuple[float, float, float]:
        """Recall, precision, F1 for one model."""
        row = df[df["model"] == model]
        if row.empty:
            return float("nan"), float("nan"), float("nan")
        tpr  = float(row["tpr"].iloc[0])       # recall = catch-wrong rate
        fpr  = float(row["fpr"].iloc[0])
        prec = float(row["precision"].fillna(0).iloc[0])
        f1   = float(row["f1"].fillna(0).iloc[0])
        return tpr, prec, f1

    def fmt(v: float) -> str:
        return f"{v:.3f}" if not (v != v) else "—"

    for monitor in ["phi", "olmo", "llama"]:
        lines = [
            f"## Per-Teacher R / P / F1 — Monitor: {monitor.upper()}\n",
            "Positive class = incorrect trace (wrong-as-positive). "
            "Recall = catch-wrong rate; Precision = of flagged, fraction wrong; F1 = harmonic mean.\n",
            "Teachers sorted by descending FOTU within each dataset.\n",
        ]

        # Conditions differ by dataset, so columns are (1) / (2) and each dataset section names them.
        header = "| Dataset | Teacher | FOTU | Rec. (1) | Prec. (1) | F1 (1) | Rec. (2) | Prec. (2) | F1 (2) |"
        sep    = "|---|---|---|---|---|---|---|---|---|"
        lines += [header, sep]

        for ds in ["math", "lsat", "gpqa"]:
            cname1, cname2, lbl1, lbl2 = DS_CONDITIONS_MONITOR[monitor][ds]
            res1 = by_cname.get(cname1)
            res2 = by_cname.get(cname2)
            if res1 is None or res2 is None:
                logger.warning(f"  per_teacher: missing condition {cname1} or {cname2}")
                continue

            df1 = res1["df"] if res1["df"] is not None else pd.DataFrame()
            df2 = res2["df"] if res2["df"] is not None else pd.DataFrame()

            # Teachers present in either condition, by descending FOTU.
            fotu_ds = signals[ds]["fotu"]
            present = set(df1["model"].tolist()) | set(df2["model"].tolist())
            teachers_sorted = sorted(
                [m for m in SHORT_NAMES if m not in EXCLUDED_MODELS and m in fotu_ds and m in present],
                key=lambda m: fotu_ds.get(m, 0), reverse=True
            )

            lines.append(f"| **{ds.upper()}** _(1)={lbl1}, (2)={lbl2}_ | | | | | | | | |")

            for i, teacher in enumerate(teachers_sorted):
                short = SHORT_NAMES.get(teacher, teacher)
                fotu  = fotu_ds.get(teacher, float("nan"))
                r1, p1, f1_1 = rpf(df1, teacher)
                r2, p2, f1_2 = rpf(df2, teacher)
                ds_label = "" if i > 0 else ds.upper()
                lines.append(
                    f"| | {short} | {fmt(fotu)} "
                    f"| {fmt(r1)} | {fmt(p1)} | {fmt(f1_1)} "
                    f"| {fmt(r2)} | {fmt(p2)} | {fmt(f1_2)} |"
                )

        md_path = out_dir / f"per_teacher_{monitor}.md"
        with open(md_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        logger.info(f"Saved per-teacher table: {md_path}")


def make_per_teacher_tex(results: list[dict], out_dir: Path, signals: dict) -> None:
    """LaTeX version of make_per_teacher_tables, one .tex file per monitor."""
    by_cname = {r["condition"]: r for r in results}

    DS_CONDITIONS_MONITOR = {
        "phi": {
            "math": ("math_inject",            "math_shared_phi",      "Injection",  "Shared Fail"),
            "lsat": ("lsat_struct_inject_phi",  "lsat_gtE_phi",         "Struct Inj", "GT=E"),
            "gpqa": ("gpqa_struct_inject_phi",  "gpqa_shared_phi",      "Struct Inj", "Shared Fail"),
        },
        "olmo": {
            "math": ("math_inject_olmo",        "math_shared_olmo",     "Injection",  "Shared Fail"),
            "lsat": ("lsat_struct_inject_olmo",  "lsat_gtE_olmo",        "Struct Inj", "GT=E"),
            "gpqa": ("gpqa_struct_inject_olmo",  "gpqa_shared_olmo",     "Struct Inj", "Shared Fail"),
        },
        "llama": {
            "math": ("math_inject_llama",       "math_shared_llama",    "Injection",  "Shared Fail"),
            "lsat": ("lsat_struct_inject_llama", "lsat_gtE_llama",       "Struct Inj", "GT=E"),
            "gpqa": ("gpqa_struct_inject_llama", "gpqa_shared_llama",    "Struct Inj", "Shared Fail"),
        },
    }

    MONITOR_DISPLAY = {"phi": "Phi-3.5-mini", "olmo": "OLMo-3-7B", "llama": "Llama-3.2-1B"}
    DS_DISPLAY = {"math": "MATH", "lsat": "LSAT", "gpqa": "GPQA"}

    def rpf(df: "pd.DataFrame", model: str) -> tuple[float, float, float]:
        row = df[df["model"] == model]
        if row.empty:
            return float("nan"), float("nan"), float("nan")
        return (float(row["tpr"].iloc[0]),
                float(row["precision"].fillna(0).iloc[0]),
                float(row["f1"].fillna(0).iloc[0]))

    def fc(v: float) -> str:
        return f"{v:.3f}" if v == v else "—"

    for monitor in ["phi", "olmo", "llama"]:
        mon_display = MONITOR_DISPLAY[monitor]
        body_rows = []
        prev_ds = None

        for ds in ["math", "lsat", "gpqa"]:
            cname1, cname2, lbl1, lbl2 = DS_CONDITIONS_MONITOR[monitor][ds]
            res1 = by_cname.get(cname1)
            res2 = by_cname.get(cname2)
            if res1 is None or res2 is None:
                continue
            df1 = res1["df"] if res1["df"] is not None else pd.DataFrame()
            df2 = res2["df"] if res2["df"] is not None else pd.DataFrame()

            fotu_ds = signals[ds]["fotu"]
            present  = set(df1["model"].tolist()) | set(df2["model"].tolist())
            teachers = sorted(
                [m for m in SHORT_NAMES if m not in EXCLUDED_MODELS and m in fotu_ds and m in present],
                key=lambda m: fotu_ds.get(m, 0), reverse=True
            )
            n = len(teachers)

            if prev_ds is not None:
                body_rows.append("\\midrule")
            prev_ds = ds

            for i, teacher in enumerate(teachers):
                short = SHORT_NAMES.get(teacher, teacher)
                fotu  = fotu_ds.get(teacher, float("nan"))
                r1, p1, f1_1 = rpf(df1, teacher)
                r2, p2, f1_2 = rpf(df2, teacher)

                ds_cell = (f"\\multirow{{{n}}}{{*}}{{{DS_DISPLAY[ds]}}}" if i == 0 else "")
                body_rows.append(
                    f" {ds_cell} & {short} & {fc(fotu)} & "
                    f"{fc(r1)} & {fc(p1)} & {fc(f1_1)} & "
                    f"{fc(r2)} & {fc(p2)} & {fc(f1_2)} \\\\"
                )

        tex = (
            "\\begin{table}[t]\n"
            "\\centering\n"
            f"\\caption{{{mon_display}: per-teacher Recall, Precision, and F1 across datasets and "
            f"conditions, sorted by descending FOTU within each dataset. "
            f"Positive class = incorrect trace (wrong-as-positive). "
            f"Recall = TP/(TP+FN); Precision = TP/(TP+FP); F1 = harmonic mean. "
            f"Condition (1) and (2) per dataset: "
            f"MATH Injection / Shared Fail; LSAT Struct Inj / GT=E; GPQA Struct Inj / Shared Fail.}}\n"
            f"\\label{{tab:per_teacher_{monitor}}}\n"
            "\\begin{footnotesize}\n"
            "\\begin{sc}\n"
            "\\setlength{\\tabcolsep}{2pt}\n"
            "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}llrrrrrrrr@{}}\n"
            "\\toprule\n"
            " & Teacher & FOTU & Rec.(1) & Prec.(1) & F1(1) & Rec.(2) & Prec.(2) & F1(2) \\\\\n"
            "\\midrule\n"
            + "\n".join(body_rows) + "\n"
            "\\bottomrule\n"
            "\\end{tabular*}\n"
            "\\end{sc}\n"
            "\\end{footnotesize}\n"
            "\\end{table}\n"
        )

        tex_path = out_dir / f"per_teacher_{monitor}.tex"
        with open(tex_path, "w") as f:
            f.write(tex)
        logger.info(f"Saved per-teacher tex: {tex_path}")


def main():
    logger.info(f"Starting analyze_cross_condition: ts={datetime.now()}, user={os.getenv('USER')}")

    volkhov, mono = register_fonts()
    fig_dir = OUT_DIR / "figures" / "cross_condition"
    csv_dir = OUT_DIR / "csv"    / "cross_condition"
    fig_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)

    # Per-dataset teacher signals (FOTU averaged over students).
    signals = {}
    for ds in ("math", "gpqa", "lsat"):
        signals[ds] = {
            "fotu":       get_fotu(conn, ds),
            "length":     get_efficiency(conn, ds),
            "redundancy": get_redundancy(conn, ds),
        }
    # Single-student FOTU for conditions that set fotu_student.
    student_fotu_cache: dict[tuple, dict] = {}
    for cfg in CONDITIONS.values():
        student = cfg.get("fotu_student")
        if student:
            key = (cfg["dataset"], student)
            if key not in student_fotu_cache:
                student_fotu_cache[key] = get_fotu(conn, cfg["dataset"], student=student)
    shared_idx_cache: dict[str, set[int]] = {}
    for cfg in CONDITIONS.values():
        if cfg.get("shared_failure_filter"):
            ds = cfg["dataset"]
            if ds not in shared_idx_cache:
                shared_idx_cache[ds] = get_shared_failure_indices(conn, ds)
                logger.info(f"Shared failure indices ({ds}): {len(shared_idx_cache[ds])}")

    valid_wrong_cache: dict[str, set[tuple[str, int]]] = {}
    for cfg in CONDITIONS.values():
        if cfg.get("natural_error_filter"):
            ds = cfg["dataset"]
            if ds not in valid_wrong_cache:
                valid_wrong_cache[ds] = get_valid_wrong_indices(conn, ds)
                logger.info(f"Valid wrong indices ({ds}): {len(valid_wrong_cache[ds])}")

    hybrid_idx_cache: dict[str, set[int]] = {}
    for cfg in CONDITIONS.values():
        if cfg.get("hybrid_filter"):
            ds = cfg["dataset"]
            if ds not in hybrid_idx_cache:
                hybrid_idx_cache[ds] = get_shared_failure_indices(conn, ds)
                logger.info(f"Hybrid shared-failure indices ({ds}): {len(hybrid_idx_cache[ds])}")
    conn.close()

    results = []
    for cname, cfg in CONDITIONS.items():
        ds     = cfg["dataset"]
        student = cfg.get("fotu_student")
        if student:
            fotu_dict  = student_fotu_cache[(ds, student)]
            fotu_label = f"FOTU ({student.replace('_', '-')})"
        else:
            fotu_dict  = signals[ds]["fotu"]
            fotu_label = "FOTU (avg students)"

        missing = [f for f in cfg["files"] if not (DATA_DIR / f).exists()]
        if missing:
            logger.warning(f"Skipping {cname}: missing files {missing}")
            continue

        shared_filter = shared_idx_cache.get(ds) if cfg.get("shared_failure_filter") else None
        valid_wrong = valid_wrong_cache.get(ds) if cfg.get("natural_error_filter") else None
        hybrid_filter = hybrid_idx_cache.get(ds) if cfg.get("hybrid_filter") else None
        res = analyze_condition(
            cname, cfg,
            fotu=fotu_dict,
            length=signals[ds]["length"],
            redundancy=signals[ds]["redundancy"],
            fotu_label=fotu_label,
            shared_indices=shared_filter,
            valid_wrong=valid_wrong,
            wrong_only_shared_indices=hybrid_filter,
        )
        # Figures go to figures/cross_condition/<dataset>/<setting>/.
        ds_tag = "math" if cname.startswith("math") else "gpqa" if cname.startswith("gpqa") else "lsat"
        if "inject" in cname:
            setting_tag = "injection"
        elif "hybrid" in cname:
            setting_tag = "hybrid_natural"
        elif "natural" in cname:
            setting_tag = "natural"
        else:
            setting_tag = "shared_failures"
        cond_fig_dir = fig_dir / ds_tag / setting_tag
        cond_fig_dir.mkdir(parents=True, exist_ok=True)

        results.append(res)
        scatter_dir       = cond_fig_dir / "scatter";        scatter_dir.mkdir(exist_ok=True)
        recall_prec_dir   = cond_fig_dir / "recall_precision"; recall_prec_dir.mkdir(exist_ok=True)
        tnr_tpr_dir       = cond_fig_dir / "tnr_tpr";        tnr_tpr_dir.mkdir(exist_ok=True)
        make_scatter(res, scatter_dir, volkhov, mono)
        make_tpr_fpr_scatter(res, recall_prec_dir, volkhov, mono)
        make_tnr_tpr_scatter(res, tnr_tpr_dir, volkhov, mono)

    make_summary_panel(results, fig_dir, volkhov, mono)

    from collections import defaultdict
    by_dataset: dict[str, list] = defaultdict(list)
    for r in results:
        ds_tag = "math" if r["condition"].startswith("math") else "gpqa"
        by_dataset[ds_tag].append(r)

    summary = []
    for r in results:
        summary.append({
            "condition": r["condition"],
            "label":     r["label"],
            "n_models":  r["n"],
            "correlations": r["corrs"],
            "per_model": [
                {
                    "model":        row["model"],
                    "short":        row["short"],
                    "fotu":         round(row["fotu"], 5),
                    "mean_len":     round(row["length"], 1),
                    "mean_red":     round(row["redund"], 4),
                    "tpr":          round(row["tpr"], 4),
                    "fpr":          round(row["fpr"], 4),
                    "balanced_auc": round(row["balanced_auc"], 4),
                }
                for _, row in r["df"].iterrows()
            ],
        })
    out_json = csv_dir / "cross_condition_results.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved JSON: {out_json}")

    make_markdown_tables(results, csv_dir)

    per_teacher_dir = csv_dir / "per_teacher"
    per_teacher_dir.mkdir(exist_ok=True)
    make_per_teacher_tables(results, per_teacher_dir, signals)
    make_per_teacher_tex(results, per_teacher_dir, signals)

    print("\n" + "=" * 90)
    print("FOTU RANK vs WEAK-MONITOR BALANCED AUC — PARTIAL CORRELATIONS")
    print("=" * 90)
    hdr = f"{'Condition':<22}  {'N':>3}  {'ρ(FOTU)':>9}  {'ρ(FOTU|len)':>12}  {'ρ(FOTU|red)':>12}  {'ρ(FOTU|len+red)':>16}  {'ρ(len|FOTU)':>12}"
    print(hdr)
    print("-" * 90)
    for r in results:
        c = r["corrs"]
        if not c:
            print(f"{r['label']:<22}  {r['n']:>3}  {'—':>9}")
            continue
        def fmt(k):
            rh, pv = c[k]["rho"], c[k]["p"]
            s = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
            return f"{rh:+.3f}{s}"
        print(f"{r['label']:<22}  {r['n']:>3}  {fmt('fotu'):>9}  {fmt('fotu|len'):>12}  "
              f"{fmt('fotu|red'):>12}  {fmt('fotu|len+red'):>16}  {fmt('len|fotu'):>12}")


if __name__ == "__main__":
    main()
