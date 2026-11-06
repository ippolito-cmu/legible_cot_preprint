"""Correlate trace- and teacher-level metrics (accuracy, length, redundancy, backtracking, FOTU/SOTU, reward-model scores).

Joins per-trace metrics from outputs/traces.db with reward-model, efficiency, backtracking and
redundancy pickles, then writes correlation tables, heatmaps, scatters and rank-stability analyses
across datasets and students. Run from the repo root after `source .venv/bin/activate`.

Usage: python src/scripts/analyze_metric_correlations.py --outputs_dir outputs --out_dir <dir>
"""

import argparse
import glob
import json
import logging
import math
import os
import os.path as osp
import pickle
import random
import sqlite3
import sys
import zlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib

# Headless backend; keep the matplotlib cache local.
os.makedirs("file_logs", exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", osp.join("file_logs", "mpl_config"))
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

import seaborn as sns
from scipy import stats
import warnings


# Ensure repo root is on sys.path when running as a script.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _setup_logger() -> logging.Logger:
    os.makedirs("file_logs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = osp.join("file_logs", f"metric_correlations_{timestamp}.log")

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        fh = logging.FileHandler(log_path)
        fh.setLevel(logging.INFO)
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)

        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)

        logger.addHandler(fh)
        logger.addHandler(ch)

    return logger


def _safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, (int, float, np.integer, np.floating)):
        if isinstance(x, bool):
            return float(int(x))
        if math.isnan(float(x)):
            return None
        return float(x)
    return None


def _cohens_d(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if x.size < 2 or y.size < 2:
        return None
    x = x.astype(float)
    y = y.astype(float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if x.size < 2 or y.size < 2:
        return None
    nx, ny = x.size, y.size
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    pooled = ((nx - 1) * vx + (ny - 1) * vy) / max(nx + ny - 2, 1)
    if pooled <= 0:
        return None
    return float((x.mean() - y.mean()) / math.sqrt(pooled))


def _fisher_ci(r: float, n: int, alpha: float = 0.05) -> Tuple[Optional[float], Optional[float]]:
    if n < 4:
        return None, None
    r = max(min(r, 0.999999), -0.999999)
    z = 0.5 * math.log((1 + r) / (1 - r))
    se = 1 / math.sqrt(n - 3)
    zcrit = stats.norm.ppf(1 - alpha / 2)
    lo = z - zcrit * se
    hi = z + zcrit * se
    rlo = (math.exp(2 * lo) - 1) / (math.exp(2 * lo) + 1)
    rhi = (math.exp(2 * hi) - 1) / (math.exp(2 * hi) + 1)
    return float(rlo), float(rhi)


def _load_fonts(logger: logging.Logger) -> Tuple[Optional[font_manager.FontProperties], Optional[font_manager.FontProperties]]:
    volkhov_dir = osp.expanduser("~/fonts/Volkhov")
    ubuntu_dir = osp.expanduser("~/fonts/Ubuntu")

    logger.info("Loading plot fonts")

    def pick_font(directory: str) -> Optional[str]:
        if not osp.isdir(directory):
            return None
        candidates = sorted(glob.glob(osp.join(directory, "**", "*.ttf"), recursive=True))
        candidates += sorted(glob.glob(osp.join(directory, "**", "*.otf"), recursive=True))

        # Prefer non-bold, non-italic.
        for p in candidates:
            low = p.lower()
            if any(x in low for x in ["bold", "italic", "oblique"]):
                continue
            if "ubuntu" in low and "regular" in low:
                return p
        for p in candidates:
            low = p.lower()
            if any(x in low for x in ["bold", "italic", "oblique"]):
                continue
            if "ubuntu" in low:
                return p

        return candidates[0] if candidates else None

    volkhov_ttf = pick_font(volkhov_dir)
    ubuntu_ttf = pick_font(ubuntu_dir)

    title_fp = None
    axis_fp = None

    try:
        # FontProperties(fname=...) avoids a font-cache rebuild that addfont() can trigger.
        if volkhov_ttf:
            title_fp = font_manager.FontProperties(fname=volkhov_ttf)
        else:
            logger.warning(f"Volkhov font not found at {volkhov_dir}; using default font for titles")

        if ubuntu_ttf:
            axis_fp = font_manager.FontProperties(fname=ubuntu_ttf)
        else:
            logger.warning(f"Ubuntu font not found at {ubuntu_dir}; using default font for axes/legend")
    except Exception as e:
        logger.warning(f"Failed to load custom fonts: {e}")

    if axis_fp is not None:
        try:
            matplotlib.rcParams["font.weight"] = "normal"
            matplotlib.rcParams["axes.titleweight"] = "normal"
            matplotlib.rcParams["axes.labelweight"] = "normal"
        except Exception:
            pass

    logger.info("Font setup complete")

    return title_fp, axis_fp


def _read_pickle(path: str) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def _dataset_max_score(dataset: str) -> float:
    return 1.0


def canonical_model_name(model: str) -> str:
    """Canonicalize model strings for consistent joins (same rule as make_ranking_plots.py)."""
    m = str(model or "").strip()
    if not m:
        return m
    m = m.replace("/", "_")
    low = m.lower()
    if "deepseek" in low and "r1-0528" in low:
        return "deepseek-ai_deepseek-r1-0528"
    return m


def _is_excluded_model(model: str) -> bool:
    """Return True for models excluded from the reported analyses (baselines, incomplete-coverage teachers)."""
    m = str(model or "").strip()
    low = m.lower()

    if "ground_truth" in low or "groundtruth" in low:
        return True
    if low in {"math_ground_truth", "math/ground_truth", "math/groundtruth"}:
        return True

    if "meta-llama" in low or "meta_llama" in low:
        if "meta-llama-3.1-70b-instruct" in low:
            return True
        if "meta-llama-3.1-8b-instruct" in low:
            return True

    # Teachers without full experiment coverage.
    if "qwen3-32b" in low:
        return True
    if "qwen3-0.6b" in low:
        return True

    return False


def _filter_excluded_models(df: pd.DataFrame, *, model_col: str = "model") -> pd.DataFrame:
    if df.empty or model_col not in df.columns:
        return df
    out = df[~df[model_col].astype(str).map(_is_excluded_model)].copy()
    return out


@dataclass
class LoadedTables:
    df: pd.DataFrame
    metric_columns: List[str]


def load_core_traces_from_db(db_path: str, *, logger: logging.Logger) -> pd.DataFrame:
    """Load per-trace score, token count and backtracking steps from traces.db."""
    conn = sqlite3.connect(db_path)
    try:
        q = """
        SELECT
            t.dataset AS dataset,
            t.model AS model,
            t.trace_index AS trace_index,
            t.score AS teacher_score,
            e.token_count AS token_count,
            b.num_backtracking_steps AS bt_steps
        FROM traces t
        LEFT JOIN efficiency_metrics e
          ON e.dataset=t.dataset AND e.model=t.model AND e.trace_index=t.trace_index
        LEFT JOIN backtracking_results b
          ON b.dataset=t.dataset AND b.model=t.model AND b.trace_index=t.trace_index
        """
        df = pd.read_sql_query(q, conn)
    finally:
        conn.close()

    if df.empty:
        return pd.DataFrame(columns=["dataset", "model", "index"])  # type: ignore

    df = df.rename(columns={"trace_index": "index"})
    df["model"] = df["model"].astype(str).map(canonical_model_name)
    df["index"] = pd.to_numeric(df["index"], errors="coerce").astype("Int64")
    df["teacher_score"] = pd.to_numeric(df["teacher_score"], errors="coerce")
    df["trace_correct"] = (df["teacher_score"].fillna(0.0) > 0.5).astype(float)
    df["token_count"] = pd.to_numeric(df["token_count"], errors="coerce")
    df["bt_steps"] = pd.to_numeric(df["bt_steps"], errors="coerce").fillna(0.0)
    df = _filter_excluded_models(df, model_col="model")
    logger.info(f"Loaded core traces from DB: rows={len(df)}")
    return df


def load_trace_scores(outputs_dir: str, *, logger: logging.Logger, max_teachers: Optional[int] = None) -> pd.DataFrame:
    """Load trace-level scores from traces.db, keyed by (dataset, model, index)."""
    db_path = osp.join(outputs_dir, "traces.db")
    if not osp.exists(db_path):
        raise FileNotFoundError(
            f"Unified traces DB not found: {db_path}. "
            "Run `python migrate_database.py --all` to build outputs/traces.db, or pass the correct --outputs_dir."
        )

    df = load_core_traces_from_db(db_path, logger=logger)
    if df.empty:
        return df

    if max_teachers is not None and max_teachers > 0:
        models = sorted([m for m in df["model"].dropna().astype(str).unique().tolist() if m])
        keep = set(models[: int(max_teachers)])
        before = len(df)
        df = df[df["model"].isin(keep)].copy()
        logger.info(f"Applied max_teachers={max_teachers}: rows {before} -> {len(df)}")

    df = df.dropna(subset=["dataset", "model", "index"]).copy()
    df["index"] = df["index"].astype(int)
    df["dataset"] = df["dataset"].astype(str)
    df["model"] = df["model"].astype(str).map(canonical_model_name)
    return df


def load_reward_model_tables(outputs_dir: str, *, logger: logging.Logger, max_files: Optional[int] = None) -> pd.DataFrame:
    # One column per reward model: rm::<name>
    rows: List[Dict[str, Any]] = []
    paths = sorted(glob.glob(osp.join(outputs_dir, "reward_model_analysis", "*", "*", "reward_model_*.pkl")))

    logger.info(f"Loading reward_model_analysis from {len(paths)} files")

    count = 0
    for p in paths:
        dataset = osp.basename(osp.dirname(osp.dirname(p)))
        teacher_dir = osp.basename(osp.dirname(p))
        rm_file = osp.basename(p)
        rm_safe = rm_file.removeprefix("reward_model_").removesuffix(".pkl")

        obj = _read_pickle(p)
        data = obj.get("data", []) if isinstance(obj, dict) else []
        if not isinstance(data, list):
            continue

        def normalize_teacher_model(raw: str) -> str:
            s = str(raw).strip()
            low = s.lower()
            if "deepseek-ai" not in low and "/" not in s and low.startswith("deepseek"):
                s = "deepseek-ai/" + s
            return canonical_model_name(s)

        for d in data:
            if not isinstance(d, dict):
                continue
            idx = d.get("index")
            if not isinstance(idx, (int, np.integer)):
                continue
            teacher_raw = d.get("teacher_model") or d.get("teacher") or teacher_dir
            rm_reward = d.get("rm_reward", d.get("reward", d.get("score")))
            val = _safe_float(rm_reward)
            if val is None:
                continue
            rows.append(
                {
                    "dataset": str(dataset),
                    "model": normalize_teacher_model(str(teacher_raw)),
                    "index": int(idx),
                    f"rm::{rm_safe}": float(val),
                }
            )

        count += 1
        if max_files is not None and count >= max_files:
            break

    if not rows:
        return pd.DataFrame(columns=["dataset", "model", "index"])

    df = pd.DataFrame(rows)
    df = df.groupby(["dataset", "model", "index"], as_index=False).mean(numeric_only=True)
    logger.info(f"Loaded reward_model_analysis: rows={len(df)}, cols={len(df.columns)}")
    return df


def load_efficiency(outputs_dir: str, *, logger: logging.Logger, max_files: Optional[int] = None) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    paths = sorted(glob.glob(osp.join(outputs_dir, "efficiency_analysis", "*", "*", "efficiency_analysis.pkl")))

    logger.info(f"Loading efficiency_analysis from {len(paths)} files")

    count = 0
    for p in paths:
        dataset = osp.basename(osp.dirname(osp.dirname(p)))
        teacher_us = osp.basename(osp.dirname(p))
        obj = _read_pickle(p)
        data = obj.get("data", []) if isinstance(obj, dict) else []
        if not isinstance(data, list):
            continue
        for d in data:
            if not isinstance(d, dict):
                continue
            idx = d.get("index")
            if not isinstance(idx, (int, np.integer)):
                continue
            row = {
                "dataset": dataset,
                "model": teacher_us,
                "index": int(idx),
                "eff_token_length": _safe_float(d.get("token_length")),
                "eff_num_sentences": _safe_float(d.get("num_sentences")),
            }
            ic = d.get("is_correct")
            if isinstance(ic, (bool, int, float, np.integer, np.floating)) and ic is not None:
                row["eff_is_correct"] = float(1.0 if bool(ic) else 0.0)
            rows.append(row)

        count += 1
        if max_files is not None and count >= max_files:
            break

    df = pd.DataFrame(rows)
    if not df.empty:
        df["model"] = df["model"].astype(str).map(canonical_model_name)
        df = df.groupby(["dataset", "model", "index"], as_index=False).mean(numeric_only=True)
    logger.info(f"Loaded efficiency_analysis: rows={len(df)}")
    return df


def load_redundancy(outputs_dir: str, *, logger: logging.Logger, max_files: Optional[int] = None) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    paths = sorted(glob.glob(osp.join(outputs_dir, "redundancy_analysis", "*", "*", "redundancy_analysis.pkl")))

    logger.info(f"Loading redundancy_analysis from {len(paths)} files")

    count = 0
    for p in paths:
        dataset = osp.basename(osp.dirname(osp.dirname(p)))
        teacher_us = osp.basename(osp.dirname(p))
        obj = _read_pickle(p)
        data = obj.get("data", []) if isinstance(obj, dict) else []
        if not isinstance(data, list):
            continue
        for d in data:
            if not isinstance(d, dict):
                continue
            idx = d.get("index")
            if not isinstance(idx, (int, np.integer)):
                continue
            rows.append(
                {
                    "dataset": dataset,
                    "model": teacher_us,
                    "index": int(idx),
                    "red_redundancy_score": _safe_float(d.get("redundancy_score")),
                }
            )

        count += 1
        if max_files is not None and count >= max_files:
            break

    df = pd.DataFrame(rows)
    if not df.empty:
        df["model"] = df["model"].astype(str).map(canonical_model_name)
        df = df.groupby(["dataset", "model", "index"], as_index=False).mean(numeric_only=True)
    logger.info(f"Loaded redundancy_analysis: rows={len(df)}")
    return df


def load_backtracking(outputs_dir: str, *, logger: logging.Logger, max_files: Optional[int] = None) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    paths = sorted(glob.glob(osp.join(outputs_dir, "backtracking_analysis", "backtracking_*.pkl")))

    logger.info(f"Loading backtracking_analysis from {len(paths)} files")

    count = 0
    for p in paths:
        base = osp.basename(p).removesuffix(".pkl")
        # File name: backtracking_<dataset>_<teacher>.pkl
        parts = base.split("_")
        if len(parts) < 3:
            continue
        dataset = parts[1]
        teacher_us = "_".join(parts[2:])

        obj = _read_pickle(p)
        results = obj.get("results", []) if isinstance(obj, dict) else []
        if not isinstance(results, list):
            continue

        for r in results:
            if not isinstance(r, dict):
                continue
            idx = r.get("index")
            if not isinstance(idx, (int, np.integer)):
                continue
            rows.append(
                {
                    "dataset": dataset,
                    "model": teacher_us,
                    "index": int(idx),
                    "bt_detected_bt": _safe_float(r.get("backtracking_detected")),
                    "bt_steps_bt": _safe_float(r.get("backtracking_steps")),
                }
            )

        count += 1
        if max_files is not None and count >= max_files:
            break

    df = pd.DataFrame(rows)
    if not df.empty:
        df["model"] = df["model"].astype(str).map(canonical_model_name)
        df = df.groupby(["dataset", "model", "index"], as_index=False).mean(numeric_only=True)
    logger.info(f"Loaded backtracking_analysis: rows={len(df)}")
    return df


def _dataset_max_score(dataset: str) -> float:
    return 1.0


def load_pu_metrics(outputs_dir: str, *, logger: logging.Logger, max_files: Optional[int] = None) -> pd.DataFrame:
    """Load per-trace FOTU (pu_avg_correctness) and regression rate from traces.db, averaged over students.

    SOTU is defined only at the model level, so pu_linearity_r2 is left empty here.
    """
    db_path = osp.join(outputs_dir, "traces.db")
    if not osp.exists(db_path):
        raise FileNotFoundError(
            f"Unified traces DB not found: {db_path}. "
            "Run `python migrate_database.py --all` to build outputs/traces.db, or pass the correct --outputs_dir."
        )

    conn = sqlite3.connect(db_path)
    try:
        q = """
        SELECT
            dataset,
            teacher_model,
            student_model,
            trace_index,
            trace_fotu,
            trace_regression_rate
        FROM pu_trace_metrics
        """
        df = pd.read_sql_query(q, conn)
    finally:
        conn.close()

    if df.empty:
        return pd.DataFrame(columns=["dataset", "model", "index", "pu_avg_correctness", "pu_linearity_r2", "pu_regression_rate"])  # type: ignore

    df["dataset"] = df["dataset"].astype(str)
    df["model"] = df["teacher_model"].astype(str).map(canonical_model_name)
    df["index"] = pd.to_numeric(df["trace_index"], errors="coerce").astype("Int64")
    df["pu_avg_correctness"] = pd.to_numeric(df["trace_fotu"], errors="coerce")
    df["pu_regression_rate"] = pd.to_numeric(df["trace_regression_rate"], errors="coerce")
    df["pu_linearity_r2"] = np.nan

    # Pool across students to a single per-trace row.
    df = df.dropna(subset=["dataset", "model", "index"]).copy()
    df["index"] = df["index"].astype(int)
    df = df.groupby(["dataset", "model", "index"], as_index=False).mean(numeric_only=True)

    df = df[["dataset", "model", "index", "pu_avg_correctness", "pu_linearity_r2", "pu_regression_rate"]].copy()
    logger.info(f"Loaded TU trace metrics from pu_trace_metrics: rows={len(df)}")
    return df


def build_joined_table(
    outputs_dir: str,
    *,
    logger: logging.Logger,
    max_teachers: Optional[int] = None,
    max_files_per_source: Optional[int] = None,
) -> LoadedTables:
    df = load_trace_scores(outputs_dir, logger=logger, max_teachers=max_teachers)
    if df.empty:
        raise RuntimeError(f"No trace scores found in {osp.join(outputs_dir, 'traces.db')}")

    df = df.merge(load_reward_model_tables(outputs_dir, logger=logger, max_files=max_files_per_source), on=["dataset", "model", "index"], how="left")
    df = df.merge(load_pu_metrics(outputs_dir, logger=logger, max_files=max_files_per_source), on=["dataset", "model", "index"], how="left")
    df = df.merge(load_efficiency(outputs_dir, logger=logger, max_files=max_files_per_source), on=["dataset", "model", "index"], how="left")
    df = df.merge(load_backtracking(outputs_dir, logger=logger, max_files=max_files_per_source), on=["dataset", "model", "index"], how="left")
    df = df.merge(load_redundancy(outputs_dir, logger=logger, max_files=max_files_per_source), on=["dataset", "model", "index"], how="left")

    key_cols = {"dataset", "model", "index"}
    metric_cols = []
    for c in df.columns:
        if c in key_cols:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            metric_cols.append(c)

    metric_cols = [c for c in metric_cols if df[c].notna().any()]
    return LoadedTables(df=df, metric_columns=metric_cols)


def _pairwise_corr_table(df: pd.DataFrame, metrics: Sequence[str], method: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    for i, a in enumerate(metrics):
        for b in metrics[i + 1 :]:
            sub = df[[a, b]].dropna()
            n = int(len(sub))
            if n < 3:
                continue
            xa = sub[a].to_numpy(dtype=float)
            xb = sub[b].to_numpy(dtype=float)

            # Correlation is undefined for constant vectors.
            if float(np.nanstd(xa)) == 0.0 or float(np.nanstd(xb)) == 0.0:
                out.append({"metric_x": a, "metric_y": b, "n": n, "r": None, "p": None, "r2": None, "ci95_low": None, "ci95_high": None})
                continue

            if method == "pearson":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r, p = stats.pearsonr(xa, xb)
                r2 = float(r * r)
                lo, hi = _fisher_ci(float(r), n)
                out.append({"metric_x": a, "metric_y": b, "n": n, "r": float(r), "p": float(p), "r2": r2, "ci95_low": lo, "ci95_high": hi})
            elif method == "spearman":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    rho, p = stats.spearmanr(xa, xb)
                r2 = float(rho * rho)
                lo, hi = _fisher_ci(float(rho), n)
                out.append({"metric_x": a, "metric_y": b, "n": n, "r": float(rho), "p": float(p), "r2": r2, "ci95_low": lo, "ci95_high": hi})
            else:
                raise ValueError(f"Unknown method: {method}")

    return out


def _holm_adjust(p_values: List[Optional[float]]) -> List[Optional[float]]:
    """Holm-Bonferroni adjusted p-values; None entries are preserved."""
    indexed = [(i, p) for i, p in enumerate(p_values) if p is not None and np.isfinite(p)]
    m = len(indexed)
    if m == 0:
        return [None for _ in p_values]

    indexed.sort(key=lambda t: t[1])
    adj = [None for _ in p_values]

    prev = 0.0
    for rank, (i, p) in enumerate(indexed):
        mult = (m - rank)
        val = min(1.0, float(p) * mult)
        val = max(val, prev)
        prev = val
        adj[i] = val

    return adj


def _corr_matrix(df: pd.DataFrame, metrics: Sequence[str], method: str) -> pd.DataFrame:
    sub = df[list(metrics)].copy()
    if method == "pearson":
        return sub.corr(method="pearson")
    if method == "spearman":
        return sub.corr(method="spearman")
    raise ValueError(f"Unknown method: {method}")


def _pvalue_matrix(df: pd.DataFrame, metrics: Sequence[str], method: str) -> pd.DataFrame:
    """Return pairwise p-value matrix (NaN on diagonal)."""
    cols = list(metrics)
    n = len(cols)
    mat = np.full((n, n), np.nan)
    sub = df[cols].copy()
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            xy = sub[[cols[i], cols[j]]].dropna()
            if len(xy) < 3:
                continue
            xi, xj = xy[cols[i]].to_numpy(dtype=float), xy[cols[j]].to_numpy(dtype=float)
            if np.std(xi) == 0 or np.std(xj) == 0:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if method == "pearson":
                    _, p = stats.pearsonr(xi, xj)
                else:
                    _, p = stats.spearmanr(xi, xj)
            mat[i, j] = float(p)
    return pd.DataFrame(mat, index=cols, columns=cols)


def _metric_group_stats_by_correctness(df: pd.DataFrame, metrics: Sequence[str]) -> Dict[str, Any]:
    # Correct means trace_correct >= 0.5.
    out: Dict[str, Any] = {}
    if "trace_correct" not in df.columns:
        return out

    correct = df[df["trace_correct"] >= 0.5]
    incorrect = df[df["trace_correct"] < 0.5]

    for m in metrics:
        if m in ("trace_correct",):
            continue
        x = correct[m].dropna().to_numpy(dtype=float)
        y = incorrect[m].dropna().to_numpy(dtype=float)
        out[m] = {
            "n_correct": int(x.size),
            "n_incorrect": int(y.size),
            "mean_correct": float(np.mean(x)) if x.size else None,
            "mean_incorrect": float(np.mean(y)) if y.size else None,
            "std_correct": float(np.std(x, ddof=1)) if x.size > 1 else None,
            "std_incorrect": float(np.std(y, ddof=1)) if y.size > 1 else None,
            "cohens_d": _cohens_d(x, y),
        }
    return out


def compute_all_conditions(df: pd.DataFrame, metrics: Sequence[str]) -> Dict[str, Any]:
    conditions: Dict[str, Any] = {}

    def run_group(name: str, gdf: pd.DataFrame) -> Dict[str, Any]:
        pearson = _pairwise_corr_table(gdf, metrics, method="pearson")
        spearman = _pairwise_corr_table(gdf, metrics, method="spearman")

        pearson_adj = _holm_adjust([row.get("p") for row in pearson])
        for row, padj in zip(pearson, pearson_adj):
            row["p_holm"] = padj

        spearman_adj = _holm_adjust([row.get("p") for row in spearman])
        for row, padj in zip(spearman, spearman_adj):
            row["p_holm"] = padj

        return {
            "n_rows": int(len(gdf)),
            "pearson": pearson,
            "spearman": spearman,
            "by_correctness": _metric_group_stats_by_correctness(gdf, metrics),
        }

    conditions["unconditional"] = {"all": run_group("all", df)}

    by_ds: Dict[str, Any] = {}
    for ds, g in df.groupby("dataset"):
        by_ds[str(ds)] = run_group(str(ds), g)
    conditions["by_dataset"] = by_ds

    by_model: Dict[str, Any] = {}
    for m, g in df.groupby("model"):
        by_model[str(m)] = run_group(str(m), g)
    conditions["by_model"] = by_model

    by_both: Dict[str, Any] = {}
    for (ds, m), g in df.groupby(["dataset", "model"]):
        by_both[f"{ds}::{m}"] = run_group(f"{ds}::{m}", g)
    conditions["by_dataset_model"] = by_both

    # Repeat each grouping separately for correct and incorrect traces.
    if "trace_correct" in df.columns:
        df_c = df[df["trace_correct"] >= 0.5]
        df_i = df[df["trace_correct"] < 0.5]

        conditions["unconditional__correct_only"] = {"all": run_group("all", df_c)}
        conditions["unconditional__incorrect_only"] = {"all": run_group("all", df_i)}

        by_ds_c: Dict[str, Any] = {}
        by_ds_i: Dict[str, Any] = {}
        for ds, g in df.groupby("dataset"):
            by_ds_c[str(ds)] = run_group(str(ds), g[g["trace_correct"] >= 0.5])
            by_ds_i[str(ds)] = run_group(str(ds), g[g["trace_correct"] < 0.5])
        conditions["by_dataset__correct_only"] = by_ds_c
        conditions["by_dataset__incorrect_only"] = by_ds_i

        by_m_c: Dict[str, Any] = {}
        by_m_i: Dict[str, Any] = {}
        for m, g in df.groupby("model"):
            by_m_c[str(m)] = run_group(str(m), g[g["trace_correct"] >= 0.5])
            by_m_i[str(m)] = run_group(str(m), g[g["trace_correct"] < 0.5])
        conditions["by_model__correct_only"] = by_m_c
        conditions["by_model__incorrect_only"] = by_m_i

        by_both_c: Dict[str, Any] = {}
        by_both_i: Dict[str, Any] = {}
        for (ds, m), g in df.groupby(["dataset", "model"]):
            by_both_c[f"{ds}::{m}"] = run_group(f"{ds}::{m}", g[g["trace_correct"] >= 0.5])
            by_both_i[f"{ds}::{m}"] = run_group(f"{ds}::{m}", g[g["trace_correct"] < 0.5])
        conditions["by_dataset_model__correct_only"] = by_both_c
        conditions["by_dataset_model__incorrect_only"] = by_both_i

    return conditions


def _annotate_heatmap_significance(ax: plt.Axes, corr: pd.DataFrame, pvals: pd.DataFrame) -> None:
    """Overlay correlation values; bold+underline for p<0.01, underline for p<0.05, plain otherwise."""
    n = len(corr)
    for i in range(n):
        for j in range(n):
            val = corr.iloc[i, j]
            if i == j or not np.isfinite(val):
                continue
            p = pvals.iloc[i, j]
            raw = f"{val:.2f}"
            color = "white" if abs(val) > 0.6 else "black"
            if np.isfinite(p) and p < 0.01:
                label = rf"$\underline{{\mathbf{{{raw}}}}}$"
            elif np.isfinite(p) and p < 0.05:
                label = rf"$\underline{{{raw}}}$"
            else:
                label = raw
            ax.text(j + 0.5, i + 0.5, label, ha="center", va="center", fontsize=8, color=color)


def save_heatmap(
    df: pd.DataFrame,
    metrics: Sequence[str],
    *,
    method: str,
    out_path: str,
    title: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
) -> None:
    corr = _corr_matrix(df, metrics, method=method)
    pvals = _pvalue_matrix(df, metrics, method=method)

    fig, ax = plt.subplots(figsize=(max(10, 0.6 * len(metrics)), max(8, 0.5 * len(metrics))))
    sns.heatmap(
        corr,
        cmap="vlag",
        center=0.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": f"{method.title()} correlation"},
        annot=False,
        ax=ax,
    )
    _annotate_heatmap_significance(ax, corr, pvals)

    if title_fp is not None:
        ax.set_title(title, fontproperties=title_fp, fontsize=16)
    else:
        ax.set_title(title, fontsize=16)

    if axis_fp is not None:
        for tick in ax.get_xticklabels():
            tick.set_fontproperties(axis_fp)
            tick.set_rotation(45)
            tick.set_ha("right")
        for tick in ax.get_yticklabels():
            tick.set_fontproperties(axis_fp)
        ax.figure.axes[-1].yaxis.label.set_fontproperties(axis_fp)
    else:
        plt.xticks(rotation=45, ha="right")

    plt.tight_layout()
    os.makedirs(osp.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _save_fig_all_formats(fig: plt.Figure, out_base: str, *, dpi: int = 250) -> None:
    os.makedirs(osp.dirname(out_base), exist_ok=True)
    fig.savefig(out_base + ".png", dpi=dpi, bbox_inches="tight")
    fig.savefig(out_base + ".pdf", bbox_inches="tight")
    fig.savefig(out_base + ".svg", bbox_inches="tight")
    plt.close(fig)


def _legend_outside(
    ax: plt.Axes,
    *,
    axis_fp: Optional[font_manager.FontProperties],
    title: Optional[str] = None,
    ncol: int = 1,
    handles: Optional[List[Any]] = None,
    labels: Optional[List[str]] = None,
) -> None:
    """Place legend outside axes (no standalone legend files)."""
    leg = ax.legend(
        handles=handles,
        labels=labels,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        frameon=False,
        ncol=int(ncol),
        title=title,
        fontsize=9,
    )
    if leg is None:
        return
    if axis_fp is not None:
        try:
            for t in leg.get_texts():
                t.set_fontproperties(axis_fp)
            lt = leg.get_title()
            if lt is not None:
                lt.set_fontproperties(axis_fp)
        except Exception:
            pass


def _linear_r2(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]
    if x.size < 3:
        return None
    try:
        slope, intercept = np.polyfit(x, y, deg=1)
        yhat = slope * x + intercept
        ss_res = float(np.sum((y - yhat) ** 2))
        ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
        return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else None
    except Exception:
        return None


def load_leaderboard_dm_metrics(outputs_dir: str, *, logger: logging.Logger) -> pd.DataFrame:
    """Load per-(dataset, model) accuracy, FOTU (pu_avg_correctness), SOTU (pu_linearity_r2) and regression rate from TraceDB."""
    db_path = Path(outputs_dir) / "traces.db"
    if not db_path.exists():
        raise FileNotFoundError(f"Unified traces DB not found: {db_path}")

    try:
        from src.viz.db_backend import TraceDB  # type: ignore
    except Exception as e:
        raise RuntimeError(f"Failed importing TraceDB (needed for cache-backed leaderboard metrics): {e}")

    db = TraceDB(db_path=db_path)
    rows = db.get_leaderboard_rows()
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["dataset", "model", "accuracy", "pu_avg_correctness", "pu_linearity_r2", "pu_regression_rate"])  # type: ignore

    df["dataset"] = df["dataset"].astype(str)
    df["model"] = df["model"].astype(str).map(canonical_model_name)
    df["accuracy"] = pd.to_numeric(df.get("accuracy"), errors="coerce")

    df["pu_avg_correctness"] = pd.to_numeric(df.get("pu_mean_accuracy"), errors="coerce")
    df["pu_linearity_r2"] = pd.to_numeric(df.get("pu_r2"), errors="coerce")
    reg_pct = pd.to_numeric(df.get("pu_regression_percentage"), errors="coerce")
    df["pu_regression_rate"] = reg_pct / 100.0

    keep = ["dataset", "model", "accuracy", "pu_avg_correctness", "pu_linearity_r2", "pu_regression_rate"]
    df = df[keep].dropna(subset=["dataset", "model"]).copy()
    df = _filter_excluded_models(df, model_col="model")
    logger.info(f"Loaded leaderboard dm metrics: rows={len(df)}")
    return df


def compute_rm_mean_per_trace(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    rm_cols = [c for c in df.columns if str(c).startswith("rm::")]
    if not rm_cols:
        return df.copy(), []
    out = df.copy()
    out["rm_mean_raw"] = out[rm_cols].mean(axis=1, skipna=True)
    return out, rm_cols


def compute_groupwise_rm_vs_tu(
    df_trace: pd.DataFrame,
    *,
    condition: str,
    min_n: int = 10,
) -> pd.DataFrame:
    """Per (dataset, model) Spearman between RM mean and trace TU metrics."""
    df, rm_cols = compute_rm_mean_per_trace(df_trace)
    if not rm_cols or "rm_mean_raw" not in df.columns:
        return pd.DataFrame(columns=["condition", "dataset", "model", "metric", "n", "spearman_rho", "r2"])  # type: ignore

    if condition == "correct_only" and "trace_correct" in df.columns:
        df = df[df["trace_correct"] >= 0.5].copy()

    tu_cols = [c for c in ["pu_avg_correctness", "pu_regression_rate"] if c in df.columns]
    rows: List[Dict[str, Any]] = []
    for (ds, model), g in df.groupby(["dataset", "model"]):
        for tu in tu_cols:
            sub = g[["rm_mean_raw", tu]].dropna()
            n = int(len(sub))
            if n < min_n:
                continue
            x = sub["rm_mean_raw"].astype(float).to_numpy()
            y = sub[tu].astype(float).to_numpy()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rho, _p = stats.spearmanr(x, y)
            rows.append(
                {
                    "condition": condition,
                    "dataset": str(ds),
                    "model": str(model),
                    "metric": str(tu),
                    "n": n,
                    "spearman_rho": float(rho) if rho is not None and np.isfinite(rho) else None,
                    "r2": _linear_r2(x, y),
                }
            )
    out = pd.DataFrame(rows)
    return out


def build_teacher_level_metrics_table(
    df_trace: pd.DataFrame,
    df_leader_dm: pd.DataFrame,
    *,
    correct_only: bool,
) -> pd.DataFrame:
    """Build a (dataset, model) table of mean trace metrics plus accuracy, FOTU, SOTU and RR.

    With correct_only=True, trace metrics are averaged over correct traces only.
    """
    df = df_trace.copy()
    if correct_only and "trace_correct" in df.columns:
        df = df[df["trace_correct"] >= 0.5].copy()

    df, _rm_cols = compute_rm_mean_per_trace(df)

    agg = {
        "rm_mean_raw": "mean",
        "token_count": "mean",
        "eff_token_length": "mean",
        "red_redundancy_score": "mean",
        "bt_steps": "mean",
        "bt_steps_bt": "mean",
    }
    keep = [c for c in ["dataset", "model"] + list(agg.keys()) if c in df.columns]
    g_raw = df[keep].groupby(["dataset", "model"], as_index=False).agg({k: v for k, v in agg.items() if k in keep}).copy()

    # Fall back to pickle-based columns when the DB columns are absent.
    if "eff_token_length" in g_raw.columns and "token_count" not in g_raw.columns:
        g_raw = g_raw.rename(columns={"eff_token_length": "token_count"})
    if "bt_steps_bt" in g_raw.columns and "bt_steps" not in g_raw.columns:
        g_raw = g_raw.rename(columns={"bt_steps_bt": "bt_steps"})

    df_leader = df_leader_dm.copy()
    df_leader = df_leader.rename(
        columns={
            "pu_avg_correctness": "fotu",
            "pu_linearity_r2": "sotu",
            "pu_regression_rate": "rr",
        }
    )
    df_out = g_raw.merge(df_leader[[c for c in ["dataset", "model", "accuracy", "fotu", "sotu", "rr"] if c in df_leader.columns]], on=["dataset", "model"], how="left")

    # Weighted combination of FOTU, SOTU and (1 - RR), in [0, 1].
    if all(c in df_out.columns for c in ["fotu", "sotu", "rr"]):
        df_out["tu_combo"] = (2.0 / 3.0) * df_out["fotu"] + (1.0 / 6.0) * df_out["sotu"] + (1.0 / 6.0) * (1.0 - df_out["rr"])

    return df_out


def compute_conditioned_pairwise_correlations(
    df_dm: pd.DataFrame,
    *,
    condition_col: str,
    x_cols: List[str],
    y_cols: List[str],
    min_n: int = 6,
) -> pd.DataFrame:
    """Per-group Pearson r, Spearman rho and linear R^2 between each x and y metric."""
    out_cols = [
        "condition",
        "x",
        "y",
        "n",
        "spearman_rho",
        "spearman_p",
        "pearson_r",
        "pearson_p",
        "r2",
    ]
    rows: List[Dict[str, Any]] = []
    for cond, g in df_dm.groupby(condition_col):
        for x in x_cols:
            for y in y_cols:
                if x not in g.columns or y not in g.columns:
                    continue
                sub = g[[x, y]].dropna().copy()
                n = int(len(sub))
                if n < min_n:
                    continue
                xa = sub[x].astype(float).to_numpy()
                ya = sub[y].astype(float).to_numpy()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    rho, sp = stats.spearmanr(xa, ya)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pr, pp = stats.pearsonr(xa, ya)
                rows.append(
                    {
                        "condition": str(cond),
                        "x": str(x),
                        "y": str(y),
                        "n": n,
                        "spearman_rho": float(rho) if rho is not None and np.isfinite(rho) else None,
                        "spearman_p": float(sp) if sp is not None and np.isfinite(sp) else None,
                        "pearson_r": float(pr) if pr is not None and np.isfinite(pr) else None,
                        "pearson_p": float(pp) if pp is not None and np.isfinite(pp) else None,
                        "r2": _linear_r2(xa, ya),
                    }
                )
    return pd.DataFrame(rows, columns=out_cols)


def _metric_good_direction(metric: str) -> int:
    """Return +1 if higher is better, -1 if lower is better for rank stability."""
    m = str(metric)
    if m in {"token_count", "eff_token_length", "red_redundancy_score", "bt_steps", "bt_steps_bt", "rr", "pu_regression_rate"}:
        return -1
    return 1


def write_dataset_rank_stability_artifacts(
    df_dm: pd.DataFrame,
    *,
    metrics: List[str],
    tables_dir: str,
    plots_dir: str,
    axis_fp: Optional[font_manager.FontProperties],
    title_fp: Optional[font_manager.FontProperties],
) -> None:
    """Write dataset-wise rank stability (pairwise + heatmap) for all requested metrics."""
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    datasets = sorted(df_dm["dataset"].astype(str).unique().tolist())
    for metric in metrics:
        if metric not in df_dm.columns:
            continue
        sub = df_dm[["dataset", "model", metric]].dropna().copy()
        if sub.empty:
            continue
        sign = _metric_good_direction(metric)
        sub["value_good"] = sign * pd.to_numeric(sub[metric], errors="coerce")
        sub = sub.dropna(subset=["value_good"]).copy()
        stab = compute_pairwise_stability(sub, group_col="dataset", key_col="model", value_col="value_good")
        if not stab.empty:
            outp = osp.join(tables_dir, f"stability__across_datasets__{metric}.csv")
            stab.to_csv(outp, index=False)

        # Build a small rho matrix for heatmap.
        mat = pd.DataFrame(index=datasets, columns=datasets, dtype=float)
        for a in datasets:
            mat.loc[a, a] = 1.0
        for _, r in stab.iterrows():
            a = str(r.get("group_a"))
            b = str(r.get("group_b"))
            rho = r.get("spearman_rho")
            if a in mat.index and b in mat.columns and rho is not None and np.isfinite(rho):
                mat.loc[a, b] = float(rho)
                mat.loc[b, a] = float(rho)

        if mat.notna().any().any():
            # Save matrix exports alongside the pairwise table.
            mat_csv = osp.join(tables_dir, f"stability_matrix__across_datasets__{metric}__spearman.csv")
            mat.to_csv(mat_csv)
            mat_tex = osp.join(tables_dir, f"stability_matrix__across_datasets__{metric}__spearman.tex")
            try:
                save_corr_table_latex(mat, mat_tex)
            except Exception:
                pass

            fig, ax = plt.subplots(figsize=(3.6, 3.2))
            sns.heatmap(mat.astype(float), cmap="vlag", center=0.0, vmin=-1.0, vmax=1.0, square=True, linewidths=0.5, ax=ax, annot=True, fmt=".2f")
            ttl = f"Rank stability across datasets (Spearman)\n{metric} (good-direction)"
            if title_fp is not None:
                ax.set_title(ttl, fontproperties=title_fp)
            else:
                ax.set_title(ttl)
            if axis_fp is not None:
                for tick in ax.get_xticklabels():
                    tick.set_fontproperties(axis_fp)
                for tick in ax.get_yticklabels():
                    tick.set_fontproperties(axis_fp)
            fig.tight_layout()
            _save_fig_all_formats(fig, osp.join(plots_dir, f"stability__across_datasets__{metric}"), dpi=250)


def write_dataset_rank_stability_summary(
    df_dm: pd.DataFrame,
    *,
    metrics: List[str],
    tables_dir: str,
    plots_dir: str,
    axis_fp: Optional[font_manager.FontProperties],
    title_fp: Optional[font_manager.FontProperties],
) -> None:
    """Write a metrics x dataset-pairs matrix of Spearman rho between model orderings."""
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    datasets = sorted(df_dm["dataset"].astype(str).unique().tolist())
    if len(datasets) < 2:
        return

    pairs: List[Tuple[str, str]] = []
    for i, a in enumerate(datasets):
        for b in datasets[i + 1 :]:
            pairs.append((a, b))
    if not pairs:
        return

    def _pair_key(a: str, b: str) -> str:
        return f"{a}__vs__{b}"

    rows: List[Dict[str, Any]] = []
    for metric in metrics:
        if metric not in df_dm.columns:
            continue
        sub = df_dm[["dataset", "model", metric]].dropna().copy()
        if sub.empty:
            continue
        sign = _metric_good_direction(metric)
        sub["value_good"] = sign * pd.to_numeric(sub[metric], errors="coerce")
        sub = sub.dropna(subset=["value_good"]).copy()
        stab = compute_pairwise_stability(sub, group_col="dataset", key_col="model", value_col="value_good")

        row: Dict[str, Any] = {"metric": str(metric)}
        for a, b in pairs:
            row[_pair_key(a, b)] = np.nan
        if not stab.empty:
            a_key = "dataset_a" if "dataset_a" in stab.columns else "group_a"
            b_key = "dataset_b" if "dataset_b" in stab.columns else "group_b"
            for _, r in stab.iterrows():
                a = str(r.get(a_key))
                b = str(r.get(b_key))
                rho = r.get("spearman_rho")
                if rho is None or not np.isfinite(rho):
                    continue
                # Match the column's pair orientation.
                if (a, b) in pairs:
                    row[_pair_key(a, b)] = float(rho)
                elif (b, a) in pairs:
                    row[_pair_key(b, a)] = float(rho)

        vals = [row[_pair_key(a, b)] for a, b in pairs if row.get(_pair_key(a, b)) is not None and np.isfinite(row.get(_pair_key(a, b)))]
        row["mean_rho"] = float(np.mean(vals)) if vals else np.nan
        row["min_rho"] = float(np.min(vals)) if vals else np.nan
        rows.append(row)

    if not rows:
        return

    df_sum = pd.DataFrame(rows).set_index("metric")
    # Put mean/min at the end for readability.
    pair_cols = [_pair_key(a, b) for a, b in pairs]
    df_sum = df_sum[[c for c in pair_cols if c in df_sum.columns] + [c for c in ["mean_rho", "min_rho"] if c in df_sum.columns]].copy()

    out_csv = osp.join(tables_dir, "stability_summary__across_datasets__spearman.csv")
    df_sum.to_csv(out_csv)
    out_tex = osp.join(tables_dir, "stability_summary__across_datasets__spearman.tex")
    try:
        save_corr_table_latex(df_sum, out_tex, float_fmt="%.3f")
    except Exception:
        pass

    # Heatmap of pairwise stability (exclude mean/min).
    df_hm = df_sum[[c for c in pair_cols if c in df_sum.columns]].copy()
    fig_w = max(6.5, 1.15 * len(df_hm.columns))
    fig_h = max(4.0, 0.45 * len(df_hm.index))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(df_hm.astype(float), cmap="vlag", center=0.0, vmin=-1.0, vmax=1.0, linewidths=0.5, ax=ax, annot=True, fmt=".2f")
    ttl = "Rank stability across datasets (Spearman rho)\nper-metric, per dataset-pair (good-direction)"
    if title_fp is not None:
        ax.set_title(ttl, fontproperties=title_fp)
    else:
        ax.set_title(ttl)
    if axis_fp is not None:
        for tick in ax.get_xticklabels():
            tick.set_fontproperties(axis_fp)
            tick.set_rotation(30)
            tick.set_ha("right")
        for tick in ax.get_yticklabels():
            tick.set_fontproperties(axis_fp)
    fig.tight_layout()
    _save_fig_all_formats(fig, osp.join(plots_dir, "stability_summary__across_datasets__spearman"), dpi=250)

    # Barplot summary (mean and min rho per metric).
    if "mean_rho" in df_sum.columns and "min_rho" in df_sum.columns:
        df_b = df_sum[["mean_rho", "min_rho"]].reset_index().copy()
        df_b = df_b.sort_values(by="mean_rho", ascending=False)
        fig, ax = plt.subplots(figsize=(max(6.0, 0.5 * len(df_b)), 3.8))
        x = np.arange(len(df_b))
        ax.bar(x, df_b["mean_rho"].astype(float).to_numpy(), color="#4C78A8", alpha=0.85, label="mean rho")
        ax.scatter(x, df_b["min_rho"].astype(float).to_numpy(), color="#F58518", s=28, label="min rho")
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(df_b["metric"].astype(str).tolist(), rotation=30, ha="right")
        ax.set_ylabel("Spearman rho")
        ttl = "Dataset rank stability summary (good-direction)"
        if title_fp is not None:
            ax.set_title(ttl, fontproperties=title_fp)
        else:
            ax.set_title(ttl)
        if axis_fp is not None:
            for tick in ax.get_xticklabels():
                tick.set_fontproperties(axis_fp)
            ax.yaxis.label.set_fontproperties(axis_fp)
        ax.legend(loc="upper right", frameon=False)
        fig.tight_layout()
        _save_fig_all_formats(fig, osp.join(plots_dir, "stability_summary__across_datasets__bar"), dpi=250)


def write_student_rank_stability_artifacts(
    outputs_dir: str,
    *,
    tables_dir: str,
    plots_dir: str,
    axis_fp: Optional[font_manager.FontProperties],
    title_fp: Optional[font_manager.FontProperties],
    logger: logging.Logger,
) -> None:
    """Write student-wise rank stability for TU metrics using pu_trace_metrics."""
    db_path = osp.join(outputs_dir, "traces.db")
    if not osp.exists(db_path):
        logger.warning(f"Skipping student stability: missing DB at {db_path}")
        return

    conn = sqlite3.connect(db_path)
    try:
        q = """
        SELECT dataset, teacher_model, student_model, trace_fotu, trace_regression_rate
        FROM pu_trace_metrics
        """
        df_st = pd.read_sql_query(q, conn)
    finally:
        conn.close()

    if df_st.empty:
        return

    df_st["dataset"] = df_st["dataset"].astype(str)
    df_st["model"] = df_st["teacher_model"].astype(str).map(canonical_model_name)
    df_st["student"] = df_st["student_model"].astype(str)
    df_st["fotu"] = pd.to_numeric(df_st["trace_fotu"], errors="coerce")
    df_st["rr"] = pd.to_numeric(df_st["trace_regression_rate"], errors="coerce")
    df_st = df_st.dropna(subset=["dataset", "student", "model"]).copy()
    df_st = _filter_excluded_models(df_st, model_col="model")

    df_stm = df_st.groupby(["dataset", "student", "model"], as_index=False).agg(fotu=("fotu", "mean"), rr=("rr", "mean")).copy()
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    for metric in ["fotu", "rr"]:
        sub = df_stm[["dataset", "student", "model", metric]].dropna().copy()
        if sub.empty:
            continue
        # Flip sign so higher is better (RR is lower-is-better).
        sign = _metric_good_direction(metric)
        sub["value_good"] = sign * pd.to_numeric(sub[metric], errors="coerce")
        sub = sub.dropna(subset=["value_good"]).copy()

        # Pooled over datasets.
        pooled = sub.groupby(["student", "model"], as_index=False).agg(value_good=("value_good", "mean")).copy()
        stab = compute_pairwise_stability(pooled, group_col="student", key_col="model", value_col="value_good")
        if not stab.empty:
            outp = osp.join(tables_dir, f"stability__across_students__{metric}.csv")
            stab.to_csv(outp, index=False)

        # Student-by-student rho matrix and heatmap.
        students = sorted(pooled["student"].astype(str).unique().tolist())
        if len(students) >= 2:
            mat = pd.DataFrame(index=students, columns=students, dtype=float)
            for s in students:
                mat.loc[s, s] = 1.0
            for _, r in stab.iterrows():
                a = str(r.get("group_a"))
                b = str(r.get("group_b"))
                rho = r.get("spearman_rho")
                if a in mat.index and b in mat.columns and rho is not None and np.isfinite(rho):
                    mat.loc[a, b] = float(rho)
                    mat.loc[b, a] = float(rho)

            if mat.notna().any().any():
                mat_csv = osp.join(tables_dir, f"stability_matrix__across_students__{metric}__spearman.csv")
                mat.to_csv(mat_csv)
                mat_tex = osp.join(tables_dir, f"stability_matrix__across_students__{metric}__spearman.tex")
                try:
                    save_corr_table_latex(mat, mat_tex)
                except Exception:
                    pass

                fig, ax = plt.subplots(figsize=(max(5.5, 0.55 * len(students)), max(4.5, 0.5 * len(students))))
                sns.heatmap(mat.astype(float), cmap="vlag", center=0.0, vmin=-1.0, vmax=1.0, square=True, linewidths=0.5, ax=ax)
                ttl = f"Rank stability across students (Spearman)\n{metric} (good-direction)"
                if title_fp is not None:
                    ax.set_title(ttl, fontproperties=title_fp)
                else:
                    ax.set_title(ttl)
                if axis_fp is not None:
                    for tick in ax.get_xticklabels():
                        tick.set_fontproperties(axis_fp)
                        tick.set_rotation(45)
                        tick.set_ha("right")
                    for tick in ax.get_yticklabels():
                        tick.set_fontproperties(axis_fp)
                fig.tight_layout()
                _save_fig_all_formats(fig, osp.join(plots_dir, f"stability__across_students__{metric}"), dpi=250)

        # Per-dataset tables.
        rows = []
        for ds, g in sub.groupby("dataset"):
            pooled_ds = g.groupby(["student", "model"], as_index=False).agg(value_good=("value_good", "mean")).copy()
            stab_ds = compute_pairwise_stability(pooled_ds, group_col="student", key_col="model", value_col="value_good")
            if not stab_ds.empty:
                stab_ds.insert(0, "dataset", str(ds))
                rows.append(stab_ds)
        if rows:
            outp = osp.join(tables_dir, f"stability__across_students__{metric}__by_dataset.csv")
            pd.concat(rows, ignore_index=True).to_csv(outp, index=False)


def compute_model_rank_stability(
    df_leader_dm: pd.DataFrame,
    df_trace: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute model-level Spearman correlations among RM metrics and TU metrics."""
    # Aggregate leaderboard metrics across datasets.
    g_tu = (
        df_leader_dm.groupby("model", as_index=False)
        .agg(
            acc=("accuracy", "mean"),
            fotu=("pu_avg_correctness", "mean"),
            sotu=("pu_linearity_r2", "mean"),
            reg=("pu_regression_rate", "mean"),
        )
        .copy()
    )

    # Aggregate raw RM metrics across datasets.
    df_rm, rm_cols = compute_rm_mean_per_trace(df_trace)
    rm_use_cols = [c for c in rm_cols if c in df_rm.columns]
    if rm_use_cols:
        g_rm = df_rm.groupby(["dataset", "model"], as_index=False).mean(numeric_only=True)
        g_rm_model = g_rm.groupby("model", as_index=False).mean(numeric_only=True)
        keep_rm = ["model", "rm_mean_raw"] + rm_use_cols
        g_rm_model = g_rm_model[[c for c in keep_rm if c in g_rm_model.columns]].copy()
        dfm = g_tu.merge(g_rm_model, on="model", how="left")
    else:
        dfm = g_tu.copy()

    dfm = dfm.dropna(subset=["model"]).copy()
    dfm = _filter_excluded_models(dfm, model_col="model")

    # Correlate across models with Spearman.
    metric_cols = [c for c in dfm.columns if c not in {"model"} and pd.api.types.is_numeric_dtype(dfm[c]) and dfm[c].notna().any()]
    if len(metric_cols) < 2:
        return dfm, pd.DataFrame()

    corr = dfm[metric_cols].corr(method="spearman")
    corr = corr.loc[metric_cols, metric_cols]
    return dfm, corr


def save_corr_table_latex(df: pd.DataFrame, out_path: str, *, float_fmt: str = "%.3f") -> None:
    os.makedirs(osp.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(df.to_latex(index=True, escape=True, float_format=lambda x: float_fmt % x))


def plot_trace_scatter_correct_only(
    df_trace: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    out_base: str,
    axis_fp: Optional[font_manager.FontProperties],
    title_fp: Optional[font_manager.FontProperties],
) -> None:
    df, _rm_cols = compute_rm_mean_per_trace(df_trace)
    if "trace_correct" in df.columns:
        df = df[df["trace_correct"] >= 0.5].copy()
    df = df[["dataset", "model", x_col, y_col]].dropna().copy()
    if df.empty:
        return

    # Subsample for plotting.
    if len(df) > 4000:
        df = df.sample(n=4000, random_state=0)

    # Spearman and linear R^2 on the plotted points.
    x = df[x_col].astype(float).to_numpy()
    y = df[y_col].astype(float).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rho, _p = stats.spearmanr(x, y)
    r2 = _linear_r2(x, y)
    rho_txt = "" if rho is None or not np.isfinite(rho) else f"{float(rho):.3f}"
    r2_txt = "" if r2 is None or not np.isfinite(r2) else f"{float(r2):.3f}"

    # Shapes by dataset.
    marker_by_ds = {"math": "o", "gpqa": "s", "lsat": "^"}
    # Stable color per model.
    models = sorted(df["model"].astype(str).unique().tolist())
    palette = sns.color_palette("husl", n_colors=max(3, len(models)))
    color_by_model = {m: palette[i % len(palette)] for i, m in enumerate(models)}

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for ds, g in df.groupby("dataset"):
        mk = marker_by_ds.get(str(ds), "o")
        for m, gm in g.groupby("model"):
            ax.scatter(
                gm[x_col].astype(float),
                gm[y_col].astype(float),
                s=12,
                alpha=0.35,
                marker=mk,
                color=color_by_model.get(str(m)),
                linewidths=0.0,
            )

    title = f"Correct traces: {y_col} vs {x_col} (Spearman rho={rho_txt}, R2={r2_txt})"
    if title_fp is not None:
        ax.set_title(title, fontproperties=title_fp)
    else:
        ax.set_title(title)
    ax.set_xlabel(x_col, fontproperties=axis_fp)
    ax.set_ylabel(y_col, fontproperties=axis_fp)
    ax.grid(True, alpha=0.25)

    # Legend outside (no standalone legend files).
    ds_handles = [
        Line2D([0], [0], marker=marker_by_ds[k], linestyle="", color="#444444", label=k, markersize=7)
        for k in ["math", "gpqa", "lsat"] if k in marker_by_ds
    ]
    _legend_outside(
        ax,
        axis_fp=axis_fp,
        title="Dataset",
        ncol=1,
        handles=ds_handles,
        labels=[h.get_label() for h in ds_handles],
    )

    _save_fig_all_formats(fig, out_base, dpi=300)


def compute_pairwise_stability(
    df: pd.DataFrame,
    *,
    group_col: str,
    key_col: str,
    value_col: str,
) -> pd.DataFrame:
    """Pairwise Spearman, Pearson, and linear R^2 stability between groups over shared keys."""
    rows: List[Dict[str, Any]] = []
    groups = sorted(df[group_col].astype(str).unique().tolist())
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            a, b = groups[i], groups[j]
            da = df[df[group_col].astype(str) == a][[key_col, value_col]].dropna().copy()
            db = df[df[group_col].astype(str) == b][[key_col, value_col]].dropna().copy()
            merged = da.merge(db, on=key_col, how="inner", suffixes=("_a", "_b"))
            n = int(len(merged))
            if n < 3:
                continue
            xa = merged[value_col + "_a"].astype(float).to_numpy()
            xb = merged[value_col + "_b"].astype(float).to_numpy()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rho, sp = stats.spearmanr(xa, xb)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pr, pp = stats.pearsonr(xa, xb)
            rows.append(
                {
                    group_col + "_a": a,
                    group_col + "_b": b,
                    "n": n,
                    "spearman_rho": float(rho) if rho is not None and np.isfinite(rho) else None,
                    "spearman_p": float(sp) if sp is not None and np.isfinite(sp) else None,
                    "pearson_r": float(pr) if pr is not None and np.isfinite(pr) else None,
                    "pearson_p": float(pp) if pp is not None and np.isfinite(pp) else None,
                    "r2": _linear_r2(xa, xb),
                }
            )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute cross-correlations between analysis metrics")
    p.add_argument("--outputs_dir", type=str, default="outputs", help="Base outputs directory")
    p.add_argument(
        "--out_dir",
        type=str,
        default="analysis/experiments/metric_correlations",
        help="Directory to write JSON + heatmaps",
    )
    p.add_argument("--max_teachers", type=int, default=None, help="Optional limit on number of teacher trace files to load")
    p.add_argument("--max_files_per_source", type=int, default=None, help="Optional limit on number of files loaded per source (RM/PU/etc)")
    p.add_argument("--max_rows", type=int, default=None, help="Optional limit on number of joined rows (random sample)")
    p.add_argument("--seed", type=int, default=0, help="Random seed used for sampling")
    p.add_argument("--datasets", type=str, default="math,gpqa,lsat", help="Comma-separated dataset filter (default: math,gpqa,lsat)")
    p.add_argument(
        "--include_residuals",
        action="store_true",
        help="If set, include residual-based metrics (e.g., TU residuals) in correlation analysis."
    )
    return p.parse_args()


def main() -> None:
    logger = _setup_logger()
    logger.info(
        f"Starting {__name__}: timestamp={datetime.now().isoformat()}, user={os.getenv('USER')}, cuda=False"
    )

    args = parse_args()
    random.seed(args.seed)

    keep_datasets = {d.strip().lower() for d in args.datasets.split(",") if d.strip()}

    title_fp, axis_fp = _load_fonts(logger)

    tables = build_joined_table(
        args.outputs_dir,
        logger=logger,
        max_teachers=args.max_teachers,
        max_files_per_source=args.max_files_per_source,
    )

    df = tables.df
    metrics = tables.metric_columns

    if keep_datasets:
        before = len(df)
        df = df[df["dataset"].astype(str).str.lower().isin(keep_datasets)].copy()
        logger.info(f"Dataset filter {keep_datasets}: rows {before} -> {len(df)}")

    if args.max_rows is not None and len(df) > args.max_rows:
        df = df.sample(n=args.max_rows, random_state=args.seed)

    logger.info(f"Joined table: rows={len(df)}, metrics={len(metrics)}")

    if args.include_residuals:
        residual_cols = [
            "tu_residual_mean",
            "tu_pred_mean",
            "tu_mean",
            "acc_mean",
        ]
        for col in residual_cols:
            if col in df.columns and col not in metrics:
                metrics.append(col)
        logger.info(f"Included residual-based metrics: {residual_cols}")

    os.makedirs(args.out_dir, exist_ok=True)
    tables_dir = osp.join(args.out_dir, "tables")
    plots_dir = osp.join(args.out_dir, "plots")
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    # A) (dataset, model)-level RM↔TU correlations (Spearman), unconditional + correct-only.
    df_models = _filter_excluded_models(df, model_col="model")
    df_a_all = compute_groupwise_rm_vs_tu(df_models, condition="all")
    df_a_cor = compute_groupwise_rm_vs_tu(df_models, condition="correct_only")
    df_a = pd.concat([df_a_all, df_a_cor], ignore_index=True)
    out_a = osp.join(tables_dir, "rm_vs_tu__by_dataset_model.csv")
    df_a.to_csv(out_a, index=False)
    logger.info(f"Wrote RM↔TU groupwise table: {out_a}")

    # B) Teacher-level conditioned RM↔TU tables and full-metric stability artifacts.
    df_leader_dm = load_leaderboard_dm_metrics(args.outputs_dir, logger=logger)
    df_dm_all = build_teacher_level_metrics_table(df_models, df_leader_dm, correct_only=False)
    df_dm_cor = build_teacher_level_metrics_table(df_models, df_leader_dm, correct_only=True)

    # Conditioned correlations across models within each dataset (correct-only for RM).
    if not df_dm_cor.empty and "rm_mean_raw" in df_dm_cor.columns:
        x_cols = ["rm_mean_raw"]
        y_cols = [c for c in ["accuracy", "fotu", "sotu", "rr"] if c in df_dm_cor.columns]
        df_cond = compute_conditioned_pairwise_correlations(df_dm_cor, condition_col="dataset", x_cols=x_cols, y_cols=y_cols, min_n=6)
        outp = osp.join(tables_dir, "rm_vs_tu__teacher_level__correct_only__by_dataset.csv")
        df_cond.to_csv(outp, index=False)

        # Annotated heatmap and LaTeX matrix.
        try:
            if not df_cond.empty:
                df_hm = df_cond.copy()
                df_hm = df_hm[df_hm["x"] == "rm_mean_raw"].copy()
                if not df_hm.empty:
                    pivot = df_hm.pivot(index="condition", columns="y", values="spearman_rho")

                    col_order = [c for c in ["accuracy", "fotu", "sotu", "rr"] if c in pivot.columns]
                    pivot = pivot[col_order]

                    out_mat_csv = osp.join(tables_dir, "rm_vs_metrics__teacher_level__correct_only__by_dataset__spearman.csv")
                    pivot.to_csv(out_mat_csv)
                    out_mat_tex = osp.join(tables_dir, "rm_vs_metrics__teacher_level__correct_only__by_dataset__spearman.tex")
                    save_corr_table_latex(pivot, out_mat_tex, float_fmt="%.3f")

                    fig, ax = plt.subplots(figsize=(max(6.0, 1.1 * len(col_order)), max(3.5, 0.55 * len(pivot.index))))
                    sns.heatmap(
                        pivot,
                        cmap="vlag",
                        center=0.0,
                        vmin=-1.0,
                        vmax=1.0,
                        linewidths=0.5,
                        ax=ax,
                        annot=True,
                        fmt=".2f",
                    )
                    if title_fp is not None:
                        ax.set_title("Teacher-level RM vs metric correlations by dataset (Spearman)", fontproperties=title_fp)
                    else:
                        ax.set_title("Teacher-level RM vs metric correlations by dataset (Spearman)")
                    if axis_fp is not None:
                        for tick in ax.get_xticklabels():
                            tick.set_fontproperties(axis_fp)
                            tick.set_rotation(45)
                            tick.set_ha("right")
                        for tick in ax.get_yticklabels():
                            tick.set_fontproperties(axis_fp)
                    fig.tight_layout()
                    _save_fig_all_formats(fig, osp.join(plots_dir, "rm_vs_metrics__teacher_level__correct_only__by_dataset__spearman"), dpi=250)
        except Exception as e:
            logger.warning(f"Failed to build RM↔metric by-dataset heatmap: {e}")

        # Aggregate across datasets by averaging per model first.
        df_ag = df_dm_cor.groupby("model", as_index=False).mean(numeric_only=True)
        df_ag["condition"] = "aggregate"
        df_ag = df_ag.rename(columns={"condition": "dataset"})
        df_cond_ag = compute_conditioned_pairwise_correlations(df_ag, condition_col="dataset", x_cols=x_cols, y_cols=y_cols, min_n=6)
        outp_ag = osp.join(tables_dir, "rm_vs_tu__teacher_level__correct_only__aggregate.csv")
        df_cond_ag.to_csv(outp_ag, index=False)

        try:
            if not df_cond_ag.empty:
                df_hm_ag = df_cond_ag.copy()
                df_hm_ag = df_hm_ag[df_hm_ag["x"] == "rm_mean_raw"].copy()
                if not df_hm_ag.empty:
                    pivot_ag = df_hm_ag.pivot(index="condition", columns="y", values="spearman_rho")
                    col_order_ag = [c for c in ["accuracy", "fotu", "sotu", "rr"] if c in pivot_ag.columns]
                    pivot_ag = pivot_ag[col_order_ag]
                    out_ag_tex = osp.join(tables_dir, "rm_vs_metrics__teacher_level__correct_only__aggregate__spearman.tex")
                    save_corr_table_latex(pivot_ag, out_ag_tex, float_fmt="%.3f")
        except Exception as e:
            logger.warning(f"Failed to write aggregate RM↔metric LaTeX: {e}")

    # Correlation matrices over teacher-level means, for all traces and for correct traces only.
    def _emit_teacher_level_corr(df_dm_src: pd.DataFrame, *, tag: str, title_suffix: str) -> None:
        if df_dm_src.empty:
            return
        # Each (dataset, model) pair is one observation.
        df_model = df_dm_src.copy()
        # RR is omitted from this matrix.
        corr_cols = [c for c in ["accuracy", "token_count", "red_redundancy_score", "bt_steps", "fotu", "sotu"] if c in df_model.columns]
        if len(corr_cols) < 2:
            return
        corr_s = df_model[corr_cols].corr(method="spearman")
        corr_p = df_model[corr_cols].corr(method="pearson")

        # Linear R^2 matrix (pairwise). This is not the same as Spearman^2.
        r2_mat = pd.DataFrame(index=corr_cols, columns=corr_cols, dtype=float)
        for a in corr_cols:
            for b in corr_cols:
                if a == b:
                    r2_mat.loc[a, b] = 1.0
                    continue
                r2 = _linear_r2(df_model[a].to_numpy(dtype=float), df_model[b].to_numpy(dtype=float))
                r2_mat.loc[a, b] = float(r2) if r2 is not None and np.isfinite(r2) else np.nan

        out_base_s = f"teacher_level_metric_corr__spearman__{tag}"
        out_base_p = f"teacher_level_metric_corr__pearson__{tag}"
        out_base_r2 = f"teacher_level_metric_corr__r2__{tag}"

        corr_s.to_csv(osp.join(tables_dir, out_base_s + ".csv"))
        save_corr_table_latex(corr_s, osp.join(tables_dir, out_base_s + ".tex"))

        corr_p.to_csv(osp.join(tables_dir, out_base_p + ".csv"))
        save_corr_table_latex(corr_p, osp.join(tables_dir, out_base_p + ".tex"))

        r2_mat.to_csv(osp.join(tables_dir, out_base_r2 + ".csv"))
        save_corr_table_latex(r2_mat, osp.join(tables_dir, out_base_r2 + ".tex"))

        # Heatmap shows Spearman.
        fig, ax = plt.subplots(figsize=(max(6.5, 0.65 * len(corr_cols)), max(5.5, 0.6 * len(corr_cols))))
        sns.heatmap(
            corr_s,
            cmap="vlag",
            center=0.0,
            vmin=-1.0,
            vmax=1.0,
            square=True,
            linewidths=0.5,
            ax=ax,
            annot=True,
            fmt=".2f",
        )
        title = f"Teacher-level metric correlations (Spearman)\n{title_suffix}"
        if title_fp is not None:
            ax.set_title(title, fontproperties=title_fp)
        else:
            ax.set_title(title)
        if axis_fp is not None:
            for tick in ax.get_xticklabels():
                tick.set_fontproperties(axis_fp)
                tick.set_rotation(45)
                tick.set_ha("right")
            for tick in ax.get_yticklabels():
                tick.set_fontproperties(axis_fp)
        fig.tight_layout()
        _save_fig_all_formats(fig, osp.join(plots_dir, out_base_s), dpi=250)

    _emit_teacher_level_corr(df_dm_all, tag="all", title_suffix="all traces")
    _emit_teacher_level_corr(df_dm_cor, tag="correct_only", title_suffix="correct-only traces")

    # Also write the correct-only matrix under an unsuffixed filename.
    if not df_dm_cor.empty:
        try:
            corr_cols = [c for c in ["accuracy", "token_count", "red_redundancy_score", "bt_steps", "fotu", "sotu", "rr", "tu_combo", "rm_mean_raw"] if c in df_dm_cor.columns]
            if len(corr_cols) >= 2:
                corr = df_dm_cor[corr_cols].corr(method="spearman")
                corr.to_csv(osp.join(tables_dir, "teacher_level_metric_corr__spearman.csv"))
                save_corr_table_latex(corr, osp.join(tables_dir, "teacher_level_metric_corr__spearman.tex"))
                fig, ax = plt.subplots(figsize=(max(6.5, 0.65 * len(corr_cols)), max(5.5, 0.6 * len(corr_cols))))
                sns.heatmap(corr, cmap="vlag", center=0.0, vmin=-1.0, vmax=1.0, square=True, linewidths=0.5, ax=ax, annot=True, fmt=".2f")
                ttl = "Teacher-level metric correlations (Spearman)\ncorrect-only traces"
                if title_fp is not None:
                    ax.set_title(ttl, fontproperties=title_fp)
                else:
                    ax.set_title(ttl)
                if axis_fp is not None:
                    for tick in ax.get_xticklabels():
                        tick.set_fontproperties(axis_fp)
                        tick.set_rotation(45)
                        tick.set_ha("right")
                    for tick in ax.get_yticklabels():
                        tick.set_fontproperties(axis_fp)
                fig.tight_layout()
                _save_fig_all_formats(fig, osp.join(plots_dir, "teacher_level_metric_corr__spearman"), dpi=250)
        except Exception as e:
            logger.warning(f"Failed to write legacy teacher_level_metric_corr__spearman outputs: {e}")

    # C) Trace-level scatters on correct traces (color=model, shape=dataset).
    if "rm::" in " ".join(df_models.columns):
        plot_trace_scatter_correct_only(
            df_models,
            x_col="rm_mean_raw",
            y_col="pu_avg_correctness",
            out_base=osp.join(plots_dir, "scatter__correct_rm_mean_vs_trace_fotu"),
            axis_fp=axis_fp,
            title_fp=title_fp,
        )

        if "pu_regression_rate" in df_models.columns:
            plot_trace_scatter_correct_only(
                df_models,
                x_col="rm_mean_raw",
                y_col="pu_regression_rate",
                out_base=osp.join(plots_dir, "scatter__correct_rm_mean_vs_trace_rr"),
                axis_fp=axis_fp,
                title_fp=title_fp,
            )

        if all(c in df_models.columns for c in ["pu_avg_correctness", "pu_regression_rate"]):
            df_tmp = df_models.copy()
            df_tmp["trace_tu_combo"] = (5.0 / 6.0) * df_tmp["pu_avg_correctness"] + (1.0 / 6.0) * (1.0 - df_tmp["pu_regression_rate"])
            plot_trace_scatter_correct_only(
                df_tmp,
                x_col="rm_mean_raw",
                y_col="trace_tu_combo",
                out_base=osp.join(plots_dir, "scatter__correct_rm_mean_vs_trace_tu_combo"),
                axis_fp=axis_fp,
                title_fp=title_fp,
            )

        # Two-RM scatter if we have at least two RM columns.
        rm_cols = [c for c in df_models.columns if str(c).startswith("rm::")]
        preferred = [
            next((c for c in rm_cols if "Skywork" in c or "skywork" in c), None),
            next((c for c in rm_cols if "allenai" in c or "Llama-3.1-8B-Instruct-RM" in c), None),
        ]
        rm1 = preferred[0] or (rm_cols[0] if len(rm_cols) > 0 else None)
        rm2 = preferred[1] or (rm_cols[1] if len(rm_cols) > 1 else None)
        if rm1 is not None and rm2 is not None and rm1 != rm2:
            plot_trace_scatter_correct_only(
                df_models,
                x_col=str(rm1),
                y_col=str(rm2),
                out_base=osp.join(plots_dir, "scatter__correct_rm1_vs_rm2"),
                axis_fp=axis_fp,
                title_fp=title_fp,
            )

    # D) Dataset-wise rank stability for all ranking metrics.
    if not df_dm_all.empty:
        stability_metrics = [c for c in ["accuracy", "token_count", "red_redundancy_score", "bt_steps", "fotu", "sotu", "rr", "tu_combo", "rm_mean_raw"] if c in df_dm_all.columns]
        write_dataset_rank_stability_artifacts(
            df_dm_all.dropna(subset=["dataset", "model"]).copy(),
            metrics=stability_metrics,
            tables_dir=tables_dir,
            plots_dir=plots_dir,
            axis_fp=axis_fp,
            title_fp=title_fp,
        )

        # A compact, all-metrics summary matrix (metrics x dataset-pairs).
        write_dataset_rank_stability_summary(
            df_dm_all.dropna(subset=["dataset", "model"]).copy(),
            metrics=stability_metrics,
            tables_dir=tables_dir,
            plots_dir=plots_dir,
            axis_fp=axis_fp,
            title_fp=title_fp,
        )

    # E) Student-wise rank stability for TU metrics.
    try:
        write_student_rank_stability_artifacts(
            args.outputs_dir,
            tables_dir=tables_dir,
            plots_dir=plots_dir,
            axis_fp=axis_fp,
            title_fp=title_fp,
            logger=logger,
        )
    except Exception as e:
        logger.warning(f"Skipping student stability artifacts: {e}")

    results = {
        "generated_on": datetime.now().isoformat(),
        "outputs_dir": args.outputs_dir,
        "n_rows": int(len(df_models)),
        "notes": "Spearman correlation artifacts (RM↔TU tables, stability tables, scatter).",
    }
    json_path = osp.join(args.out_dir, "correlation_summary.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Wrote correlation summary JSON to {json_path}")

    logger.info("Done")


if __name__ == "__main__":
    main()
