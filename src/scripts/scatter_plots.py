# scatter_plots.py: scatter plots of per-(dataset, model) aggregates: transfer-utility metrics vs accuracy,
# reward-model scores and content cost. Reads the SQLite trace DB and reward_model_analysis pickles.

from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import logging
import math
import os
import os.path as osp
import pickle
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

# Ensure repo root is on sys.path when running as a script (e.g., `python src/scripts/scatter_plots.py`).
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Ensure matplotlib stays headless and avoids shared-cache locking.
os.makedirs("file_logs", exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", osp.join("file_logs", "mpl_config"))
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sqlite3
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy import stats

from src.viz.db_backend import TraceDB


def _fit_line(x: np.ndarray, y: np.ndarray) -> Optional[Tuple[float, float, float, float, int]]:
    """Fit y = m x + b and return (m, b, pearson_rho, p_value, n)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    n = int(x.size)
    if n < 2:
        return None
    # Degenerate: no variance in x.
    if float(np.nanstd(x)) == 0.0:
        return None
    m, b = np.polyfit(x, y, deg=1)

    try:
        rho, p = stats.pearsonr(x, y)
        rho = float(rho)
        p = float(p)
    except Exception:
        rho = float("nan")
        p = float("nan")

    return float(m), float(b), rho, p, n


def _add_lobf(
    ax: plt.Axes,
    *,
    x: np.ndarray,
    y: np.ndarray,
    color: str,
    alpha: float,
    linestyle: str,
    linewidth: float,
    text_xy_axes: Tuple[float, float],
    axis_fp: Optional[font_manager.FontProperties],
    text_size: int,
    label_prefix: str,
) -> Optional[Dict[str, Any]]:
    fit = _fit_line(x, y)
    if fit is None:
        return None
    m, b, rho, p, n = fit

    x_min = float(np.nanmin(x))
    x_max = float(np.nanmax(x))
    xs = np.array([x_min, x_max], dtype=float)
    ys = m * xs + b
    ax.plot(xs, ys, color=color, alpha=alpha, linestyle=linestyle, linewidth=linewidth, zorder=4)

    # Annotate with the fit equation and Spearman rho.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s_rho, s_p = stats.spearmanr(x, y)
        s_rho = float(s_rho)
        s_p = float(s_p)
    except Exception:
        s_rho = float("nan")
        s_p = float("nan")

    p_txt = f"{s_p:.2g}" if np.isfinite(s_p) else "nan"
    eq = f"{label_prefix}: y = {m:.3f}x + {b:.3f}\nSpearman $\\rho$ = {s_rho:.3f} (p={p_txt}, n={n})"
    # Place stats where they won't occlude high-scoring points (prefer bottom-left).
    va = "top" if float(text_xy_axes[1]) >= 0.5 else "bottom"
    txt = ax.text(
        text_xy_axes[0],
        text_xy_axes[1],
        eq,
        transform=ax.transAxes,
        ha="left",
        va=va,
        fontsize=text_size,
        color="black",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#333333", linewidth=0.25, alpha=0.65),
        zorder=5,
    )
    if axis_fp is not None:
        txt.set_fontproperties(axis_fp)

    return {
        "m": m,
        "b": b,
        "pearson_r": rho,
        "pearson_p": p,
        "spearman_rho": s_rho,
        "spearman_p": s_p,
        "n": n,
    }


def _setup_logger() -> logging.Logger:
    os.makedirs("file_logs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = osp.join("file_logs", f"scatter_plots_{timestamp}.log")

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


def _read_pickle(path: str) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def _dataset_marker(dataset: str) -> str:
    ds = str(dataset or "").strip().lower()
    if ds == "math":
        return "o"
    if ds == "gpqa":
        return "D"
    if ds == "connections":
        return "s"
    return "o"


def _dataset_max_score(dataset: str) -> float:
    # Same convention as make_ranking_plots.py.
    return 4.0 if str(dataset or "").lower() == "connections" else 1.0


def _load_fonts(logger: logging.Logger) -> Tuple[Optional[font_manager.FontProperties], Optional[font_manager.FontProperties]]:
    """Return (title, axis) FontProperties for Volkhov and Ubuntu from ~/fonts, or None where missing."""
    volkhov_dir = osp.expanduser("~/fonts/Volkhov")
    ubuntu_dir = osp.expanduser("~/fonts/Ubuntu")

    logger.info("Loading plot fonts")

    def pick_font(directory: str, *, prefer: Sequence[str], avoid: Sequence[str]) -> Optional[str]:
        if not osp.isdir(directory):
            return None
        candidates = sorted(glob.glob(osp.join(directory, "**", "*.ttf"), recursive=True))
        candidates += sorted(glob.glob(osp.join(directory, "**", "*.otf"), recursive=True))

        def ok(path: str, *, prefer: Sequence[str], avoid: Sequence[str]) -> bool:
            p = path.lower()
            if any(a.lower() in p for a in avoid):
                return False
            if prefer:
                return any(pr.lower() in p for pr in prefer)
            return True

        # Prefer a non-bold, non-italic face when requested.
        for cand in candidates:
            if ok(cand, prefer=prefer, avoid=avoid):
                return cand

        # Fallback: first available.
        return candidates[0] if candidates else None

    volkhov_path = pick_font(
        volkhov_dir,
        prefer=("volkhov",),
        avoid=(),
    )
    # Ubuntu must be non-bold per spec.
    ubuntu_path = pick_font(
        ubuntu_dir,
        prefer=("regular", "ubuntu"),
        avoid=("bold", "italic", "oblique"),
    )

    title_fp = None
    axis_fp = None

    try:
        if volkhov_path:
            title_fp = font_manager.FontProperties(fname=volkhov_path)
            logger.info(f"Loaded Volkhov from {volkhov_path}")
        else:
            logger.warning("Volkhov font not found at ~/fonts/Volkhov (will use default)")

        if ubuntu_path:
            axis_fp = font_manager.FontProperties(fname=ubuntu_path)
            logger.info(f"Loaded Ubuntu from {ubuntu_path}")
        else:
            logger.warning("Ubuntu font not found at ~/fonts/Ubuntu (will use default)")
    except Exception as e:
        logger.warning(f"Failed to load custom fonts: {e}")

    # Enforce non-bold everywhere if available.
    # Do not set rcParams["font.family"] here; it can silently select Ubuntu-Light.
    if axis_fp is not None:
        try:
            matplotlib.rcParams["font.weight"] = "normal"
            matplotlib.rcParams["axes.titleweight"] = "normal"
            matplotlib.rcParams["axes.labelweight"] = "normal"
        except Exception:
            pass

    logger.info("Font setup complete")
    return title_fp, axis_fp


def _apply_axis_fonts(ax: plt.Axes, *, title: str, title_fp: Optional[font_manager.FontProperties], axis_fp: Optional[font_manager.FontProperties]) -> None:
    if title_fp is not None:
        ax.set_title(title, fontproperties=title_fp)
    else:
        ax.set_title(title)

    if axis_fp is not None:
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            lab.set_fontproperties(axis_fp)

        ax.xaxis.label.set_fontproperties(axis_fp)
        ax.yaxis.label.set_fontproperties(axis_fp)


def _save_fig(fig: plt.Figure, out_base: str, *, dpi: int = 300) -> None:
    os.makedirs(osp.dirname(out_base), exist_ok=True)
    fig.savefig(out_base + ".png", dpi=dpi, bbox_inches="tight")
    fig.savefig(out_base + ".pdf", bbox_inches="tight")
    fig.savefig(out_base + ".svg", bbox_inches="tight")
    plt.close(fig)


def _legend_outside(ax: plt.Axes, *, axis_fp: Optional[font_manager.FontProperties], title: Optional[str] = None) -> None:
    """Place the legend outside the plot box (no standalone legend files)."""
    leg = ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        frameon=False,
        title=title,
        fontsize=11,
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


def _limit_rm_paths_balanced(paths: List[str], max_files: Optional[int]) -> List[str]:
    """Limit RM pickle files while keeping every dataset represented (a plain paths[:N] can cover only one)."""
    if max_files is None:
        return paths
    try:
        max_n = int(max_files)
    except Exception:
        return paths
    if max_n <= 0:
        return []
    if len(paths) <= max_n:
        return paths

    by_ds: Dict[str, List[str]] = {"math": [], "gpqa": [], "connections": []}
    other: List[str] = []
    for p in paths:
        ds = osp.basename(osp.dirname(osp.dirname(p))).lower()
        if ds in by_ds:
            by_ds[ds].append(p)
        else:
            other.append(p)

    out: List[str] = []
    keys = ["math", "gpqa", "connections"]
    i = 0
    while len(out) < max_n:
        progressed = False
        for k in keys:
            if len(out) >= max_n:
                break
            lst = by_ds.get(k) or []
            if i < len(lst):
                out.append(lst[i])
                progressed = True
        if not progressed:
            break
        i += 1

    if len(out) < max_n:
        for p in other:
            if len(out) >= max_n:
                break
            out.append(p)

    return out


def _deterministic_hsl(name: str) -> str:
    # Stable HSL fallback (md5) vs python's randomized hash().
    h = hashlib.md5(name.encode("utf-8", errors="replace")).hexdigest()
    hue = int(h[:6], 16) % 360
    light = 35 + (int(h[6:8], 16) % 15)
    return f"hsl({hue}, 80%, {light}%)"


def _hsl_to_hex(hsl: str) -> Optional[str]:
    """Convert CSS-like 'hsl(h, s%, l%)' to '#RRGGBB' for matplotlib."""
    s = str(hsl or "").strip().lower()
    if not s.startswith("hsl(") or not s.endswith(")"):
        return None
    try:
        inside = s[len("hsl(") : -1]
        h_str, s_str, l_str = [x.strip() for x in inside.split(",")]
        h_val = float(h_str)
        s_val = float(s_str.rstrip("%")) / 100.0
        l_val = float(l_str.rstrip("%")) / 100.0

        c = (1 - abs(2 * l_val - 1)) * s_val
        hp = (h_val % 360) / 60.0
        x = c * (1 - abs(hp % 2 - 1))
        r1, g1, b1 = 0.0, 0.0, 0.0
        if 0 <= hp < 1:
            r1, g1, b1 = c, x, 0
        elif 1 <= hp < 2:
            r1, g1, b1 = x, c, 0
        elif 2 <= hp < 3:
            r1, g1, b1 = 0, c, x
        elif 3 <= hp < 4:
            r1, g1, b1 = 0, x, c
        elif 4 <= hp < 5:
            r1, g1, b1 = x, 0, c
        elif 5 <= hp < 6:
            r1, g1, b1 = c, 0, x
        m = l_val - c / 2
        r, g, b = r1 + m, g1 + m, b1 + m

        def clamp(v: float) -> int:
            return int(max(0, min(255, round(v * 255))))

        return f"#{clamp(r):02x}{clamp(g):02x}{clamp(b):02x}"
    except Exception:
        return None


def canonical_model_name(model: str) -> str:
    """Canonicalize model strings for consistent joins (same mapping as make_ranking_plots.py)."""
    m = str(model or "").strip()
    if not m:
        return ""
    m = m.replace("/", "_")
    low = m.lower()

    # Merge DeepSeek R1 0528 variants.
    if "deepseek" in low and "r1-0528" in low:
        return "deepseek-ai_deepseek-r1-0528"

    return m


def _is_excluded_model(model: str) -> bool:
    """Return True if the model is excluded from the ranking plots."""
    m = str(model or "").strip()
    low = m.lower()

    # Models excluded from the ranking plots: ground-truth baselines, a few baseline teachers
    # with incomplete experiment coverage.

    # Remove ground-truth baselines.
    if "ground_truth" in low or "groundtruth" in low:
        return True
    if low in {"math_ground_truth", "math/ground_truth", "math/groundtruth"}:
        return True

    # Remove specific Meta-Llama baselines only.
    if "meta-llama" in low or "meta_llama" in low:
        if "meta-llama-3.1-70b-instruct" in low:
            return True
        if "meta-llama-3.1-8b-instruct" in low:
            return True

    # Remove Qwen3 teacher baselines with incomplete experiment coverage.
    if "qwen3-32b" in low:
        return True
    if "qwen3-0.6b" in low:
        return True

    return False


def _filter_excluded_models(df: pd.DataFrame, *, model_col: str = "model") -> pd.DataFrame:
    if df.empty or model_col not in df.columns:
        return df.copy()
    return df[~df[model_col].astype(str).map(_is_excluded_model)].copy()


def _load_model_colors_from_app_db(app_db_path: str, *, logger: logging.Logger) -> Dict[str, str]:
    """Extract MODEL_COLORS literal from src/viz/app_db.py without importing it."""
    try:
        src = Path(app_db_path).read_text()
        mod = ast.parse(src)
    except Exception as e:
        logger.warning(f"Failed to parse app_db.py for MODEL_COLORS: {e}")
        return {}

    for node in mod.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "MODEL_COLORS":
                    try:
                        raw = ast.literal_eval(node.value)
                        if isinstance(raw, dict):
                            # Convert to hex eagerly for matplotlib.
                            out: Dict[str, str] = {}
                            for k, v in raw.items():
                                hx = _hsl_to_hex(str(v))
                                out[str(k)] = hx or "#777777"
                            return out
                    except Exception as e:
                        logger.warning(f"Failed to literal-eval MODEL_COLORS: {e}")
                        return {}
    logger.warning("MODEL_COLORS not found in app_db.py")
    return {}


def get_model_color(model: str, model_colors: Dict[str, str]) -> str:
    """Model color lookup (same palette as make_ranking_plots.py) with a stable hash-based fallback."""
    m = canonical_model_name(model)
    if m in model_colors:
        return model_colors[m]
    norm = m.replace("/", "_")
    if norm in model_colors:
        return model_colors[norm]
    alt = m.replace("_", "/")
    if alt in model_colors:
        return model_colors[alt]
    return _hsl_to_hex(_deterministic_hsl(m)) or "#777777"


@dataclass
class ScatterTables:
    df_points: pd.DataFrame
    df_rm_uncond: pd.DataFrame
    df_rm_correct_only: pd.DataFrame


def _iter_pu_split_tables(conn: sqlite3.Connection) -> List[Tuple[str, str, str]]:
    """Return list of (table_name, dataset, student_short) for PU split tables."""
    cur = conn.cursor()
    cur.execute(
        """
        SELECT name FROM sqlite_master
        WHERE type='table' AND name LIKE 'pu_%'
          AND name NOT IN ('pu_percentage_bins','pu_absolute_bins','pu_regression_cache')
          AND name NOT LIKE 'pu_%_bins'
        ORDER BY name
        """
    )
    tables: List[Tuple[str, str, str]] = []
    for (name,) in cur.fetchall():
        parts = str(name).split("_", 2)
        if len(parts) < 3:
            continue
        dataset = parts[1]
        student_short = parts[2]
        tables.append((str(name), str(dataset), str(student_short)))
    return tables


def _compute_pu_aggregates_from_split_tables(
    db_path: str,
    *,
    logger: logging.Logger,
    pu_student: str = "both",
) -> pd.DataFrame:
    """Compute per-(dataset, model) TU metrics from PU split tables.

    Same definitions as make_ranking_plots.load_pu_per_trace and analyze_metric_correlations.py:
    - pu_avg_correctness: mean(1[score>0]) over rows
    - pu_linearity_mse: MSE of linear fit over normalized score curve (score/max)
    - pu_regression_rate: regressions / transitions on stepwise correctness

    If pu_student == 'phi': only microsoft_phi_3_mini_128k.
    If pu_student == 'both': average students per trace when both present.
    """

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        tables = _iter_pu_split_tables(conn)
        if not tables:
            raise RuntimeError("No PU split tables found in DB")

        want_students: Optional[set] = None
        if pu_student == "phi":
            want_students = {"microsoft_phi_3_mini_128k"}
        elif pu_student == "both":
            want_students = None
        else:
            raise ValueError(f"Unknown pu_student: {pu_student}")

        out_rows: List[Dict[str, Any]] = []

        def flush_trace(
            *,
            dataset: str,
            student_short: str,
            model: str,
            trace_index: int,
            total_correct: float,
            total_n: int,
            step_sum_norm: Dict[int, float],
            step_sum_correct: Dict[int, float],
            step_n: Dict[int, int],
        ) -> None:
            if total_n <= 0:
                return
            avg_correct = float(total_correct / float(total_n))

            steps_sorted = sorted(step_n.keys())
            xs: List[float] = []
            y_norm: List[float] = []
            y_correct: List[float] = []
            for s in steps_sorted:
                n = int(step_n.get(s, 0))
                if n <= 0:
                    continue
                xs.append(float(s))
                y_norm.append(float(step_sum_norm.get(s, 0.0)) / float(n))
                y_correct.append(float(step_sum_correct.get(s, 0.0)) / float(n))

            linearity_mse = None
            if len(xs) >= 2:
                coeff = np.polyfit(np.asarray(xs, dtype=float), np.asarray(y_norm, dtype=float), deg=1)
                yhat = coeff[0] * np.asarray(xs, dtype=float) + coeff[1]
                linearity_mse = float(np.mean((np.asarray(y_norm, dtype=float) - yhat) ** 2))

            regressions = 0
            transitions = 0
            if len(y_correct) >= 2:
                for a, b in zip(y_correct[:-1], y_correct[1:]):
                    transitions += 1
                    if a >= 0.5 and b < 0.5:
                        regressions += 1
            regression_rate = float(regressions / transitions) if transitions > 0 else None

            out_rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "trace_index": int(trace_index),
                    "student": student_short,
                    "pu_avg_correctness": avg_correct,
                    "pu_linearity_mse": linearity_mse,
                    "pu_regression_rate": regression_rate,
                }
            )

        for table, dataset, student_short in tables:
            if want_students is not None and student_short not in want_students:
                continue

            max_score = float(_dataset_max_score(dataset))
            cur = conn.cursor()
            cur.execute(
                f"""
                SELECT teacher_model, trace_index, num_steps, score
                FROM {table}
                ORDER BY teacher_model, trace_index, num_steps
                """
            )

            current_key: Optional[Tuple[str, int]] = None
            total_correct = 0.0
            total_n = 0
            step_sum_norm: Dict[int, float] = {}
            step_sum_correct: Dict[int, float] = {}
            step_n: Dict[int, int] = {}
            n_rows = 0

            for r in cur:
                teacher_model = canonical_model_name(r["teacher_model"])
                trace_index = int(r["trace_index"])
                num_steps = int(r["num_steps"])
                score_raw = r["score"]
                try:
                    score = float(score_raw) if score_raw is not None else 0.0
                except Exception:
                    score = 0.0

                key = (teacher_model, trace_index)
                if current_key is None:
                    current_key = key

                if key != current_key:
                    flush_trace(
                        dataset=str(dataset).lower(),
                        student_short=student_short,
                        model=str(current_key[0]),
                        trace_index=int(current_key[1]),
                        total_correct=total_correct,
                        total_n=total_n,
                        step_sum_norm=step_sum_norm,
                        step_sum_correct=step_sum_correct,
                        step_n=step_n,
                    )
                    current_key = key
                    total_correct = 0.0
                    total_n = 0
                    step_sum_norm = {}
                    step_sum_correct = {}
                    step_n = {}

                correct = 1.0 if score > 0.0 else 0.0
                norm = (score / max_score) if max_score > 0 else 0.0

                total_correct += correct
                total_n += 1
                step_sum_norm[num_steps] = float(step_sum_norm.get(num_steps, 0.0)) + float(norm)
                step_sum_correct[num_steps] = float(step_sum_correct.get(num_steps, 0.0)) + float(correct)
                step_n[num_steps] = int(step_n.get(num_steps, 0)) + 1

                n_rows += 1
                if n_rows % 250000 == 0:
                    logger.info(f"PU ingest progress: table={table}, rows={n_rows}")

            if current_key is not None:
                flush_trace(
                    dataset=str(dataset).lower(),
                    student_short=student_short,
                    model=str(current_key[0]),
                    trace_index=int(current_key[1]),
                    total_correct=total_correct,
                    total_n=total_n,
                    step_sum_norm=step_sum_norm,
                    step_sum_correct=step_sum_correct,
                    step_n=step_n,
                )

        if not out_rows:
            raise RuntimeError("No PU rows computed from split tables")

        df = pd.DataFrame(out_rows)
        df["model"] = df["model"].map(canonical_model_name)
        df = _filter_excluded_models(df, model_col="model")

        # Average across students per trace (for pu_student == 'both').
        if pu_student == "both":
            df = (
                df.groupby(["dataset", "model", "trace_index"], as_index=False)
                .mean(numeric_only=True)
                .drop(columns=[c for c in ["student"] if c in df.columns], errors="ignore")
            )

        # Aggregate per (dataset, model).
        df_agg = (
            df.groupby(["dataset", "model"], as_index=False)
            .agg(
                pu_avg_correctness=("pu_avg_correctness", "mean"),
                pu_linearity_mse=("pu_linearity_mse", "mean"),
                pu_regression_rate=("pu_regression_rate", "mean"),
            )
            .sort_values(["dataset", "model"])
            .reset_index(drop=True)
        )

        logger.info(f"Computed TU metrics from PU split tables: rows={len(df_agg)}")
        return df_agg
    finally:
        conn.close()


def _load_leaderboard_metrics(db_path: str, *, logger: logging.Logger) -> pd.DataFrame:
    """Load per-(dataset, model) aggregates from the dashboard leaderboard (fast, cache-backed)."""
    db = TraceDB(db_path)
    rows = db.get_leaderboard_rows() or []
    if not rows:
        raise RuntimeError("TraceDB.get_leaderboard_rows() returned no rows")

    df = pd.DataFrame(rows)

    # Normalize expected columns.
    for c in ["dataset", "model"]:
        if c not in df.columns:
            raise RuntimeError(f"Leaderboard rows missing required column: {c}")

    # TU scalars from the cache tables.
    df["pu_avg_correctness"] = pd.to_numeric(df.get("pu_mean_accuracy"), errors="coerce")
    df["pu_linearity_r2"] = pd.to_numeric(df.get("pu_r2"), errors="coerce")
    # Cached regression metric is already a percentage in [0, 100].
    df["pu_regression_rate"] = pd.to_numeric(df.get("pu_regression_percentage"), errors="coerce")

    # Content axes (always populate a consistent trio).
    # - Token length: eff_token_length from the cache table if present, else avg_tokens from model_metadata.
    # - Redundancy: red_frac_0_8 from the cache table if present, else avg_redundancy from model_metadata.
    # - Backtracking steps: bt_steps_all from the cache table if present, else rate * avg_steps_detected.
    if "wl_eff_token_length" in df.columns:
        df["content_token_length"] = df["wl_eff_token_length"]
    else:
        df["content_token_length"] = df.get("avg_tokens")

    if "wl_red_frac_0_8" in df.columns:
        df["content_redundancy"] = df["wl_red_frac_0_8"]
    else:
        df["content_redundancy"] = df.get("avg_redundancy")

    if "wl_bt_steps_all" in df.columns:
        df["content_backtracking_steps"] = df["wl_bt_steps_all"]
    else:
        rate = pd.to_numeric(df.get("backtracking_detected_rate"), errors="coerce")
        steps = pd.to_numeric(df.get("bt_avg_steps_detected"), errors="coerce")
        df["content_backtracking_steps"] = rate * steps

    df["dataset"] = df["dataset"].astype(str).str.lower()
    df["model_raw"] = df["model"].astype(str)
    df["model"] = df["model_raw"].map(canonical_model_name)

    df = _filter_excluded_models(df, model_col="model")

    keep = [
        "dataset",
        "model",
        "accuracy",
        "pu_avg_correctness",
        "pu_linearity_r2",
        "pu_regression_rate",
        "content_token_length",
        "content_redundancy",
        "content_backtracking_steps",
    ]
    for c in keep:
        if c not in df.columns:
            df[c] = np.nan

    df = df[keep].copy()

    # Average again by canonical model to merge aliases.
    df = (
        df.groupby(["dataset", "model"], as_index=False)
        .mean(numeric_only=True)
        .sort_values(["dataset", "model"])
        .reset_index(drop=True)
    )

    logger.info(
        "Point missingness: "
        f"pu_avg_correctness_na={float(df['pu_avg_correctness'].isna().mean()):.3f}, "
        f"pu_linearity_r2_na={float(df['pu_linearity_r2'].isna().mean()):.3f}, "
        f"pu_regression_rate_na={float(df['pu_regression_rate'].isna().mean()):.3f}, "
        f"accuracy_na={float(df['accuracy'].isna().mean()):.3f}, "
        f"content_token_length_na={float(df['content_token_length'].isna().mean()):.3f}, "
        f"content_redundancy_na={float(df['content_redundancy'].isna().mean()):.3f}, "
        f"content_backtracking_steps_na={float(df['content_backtracking_steps'].isna().mean()):.3f}"
    )

    logger.info(f"Loaded leaderboard aggregates: rows={len(df)}")
    return df


def _load_rm_per_trace(outputs_dir: str, *, logger: logging.Logger, max_files: Optional[int] = None) -> pd.DataFrame:
    """Load reward model per-trace tables from outputs/reward_model_analysis pickles.

    Returns columns:
      dataset, model_raw, index, rm::<rm_safe>...
    """

    def _extract_score(d: Dict[str, Any]) -> float:
        """Extract a scalar RM score from a reward_model_analysis row.

        The numeric score is stored under `reward` or `rm_reward`; `score` may be None.
        """

        def _as_float(x: Any) -> Optional[float]:
            if x is None:
                return None
            try:
                v = float(x)
                if not np.isfinite(v):
                    return None
                return v
            except Exception:
                return None

        for k in ["score", "reward", "rm_reward"]:
            v = _as_float(d.get(k))
            if v is not None:
                return v

        # Fallback: per-model mapping.
        rbm = d.get("rewards_by_model")
        if isinstance(rbm, dict):
            # Common key names:
            # - reward_model: the string identifier for the RM
            # - reward_model_analysis file name-derived identifier
            rm_key = d.get("reward_model")
            if rm_key is not None:
                v = _as_float(rbm.get(rm_key))
                if v is not None:
                    return v
            for vv in rbm.values():
                v = _as_float(vv)
                if v is not None:
                    return v

        return float("nan")

    rows: List[Dict[str, Any]] = []
    paths_all = sorted(glob.glob(osp.join(outputs_dir, "reward_model_analysis", "*", "*", "reward_model_*.pkl")))
    paths = _limit_rm_paths_balanced(paths_all, max_files)
    logger.info(f"Loading reward_model_analysis from {len(paths_all)} files (using {len(paths)} after cap)")

    count = 0
    for p in paths:
        dataset = osp.basename(osp.dirname(osp.dirname(p))).lower()
        model_raw = osp.basename(osp.dirname(p))
        rm_file = osp.basename(p)
        rm_safe = rm_file.removeprefix("reward_model_").removesuffix(".pkl")
        col = f"rm::{rm_safe}"

        obj = _read_pickle(p)
        data = obj.get("data", []) if isinstance(obj, dict) else []
        if not isinstance(data, list):
            continue

        for d in data:
            if not isinstance(d, dict):
                continue
            idx = d.get("index")
            if idx is None:
                continue
            try:
                idx_i = int(idx)
            except Exception:
                continue
            score_f = _extract_score(d)
            rows.append({"dataset": dataset, "model_raw": str(model_raw), "index": idx_i, col: score_f})

        count += 1

    if not rows:
        raise RuntimeError("No RM rows loaded from reward_model_analysis pickles")

    df = pd.DataFrame(rows)
    df = df.groupby(["dataset", "model_raw", "index"], as_index=False).mean(numeric_only=True)

    # RM column missingness, as a sanity check.
    rm_cols = [c for c in df.columns if c.startswith("rm::")]
    for c in rm_cols:
        na = float(df[c].isna().mean())
        logger.info(f"RM column missingness: {c} na={na:.3f}")

    logger.info(f"Loaded RM per-trace: rows={len(df)}, cols={len(df.columns)}")
    return df


def _load_trace_correctness_from_db(db_path: str, *, logger: logging.Logger) -> pd.DataFrame:
    """Load per-trace correctness mask from SQLite.

    The traces table is found by introspection. A trace counts as correct when score > 0.5.
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    # Find a likely traces table.
    tables = [r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    if "traces" in tables:
        traces_table = "traces"
    else:
        # Heuristic fallback: first table containing both dataset + model columns.
        traces_table = None
        for t in tables:
            try:
                cols = [c["name"] for c in conn.execute(f"PRAGMA table_info({t})").fetchall()]
            except Exception:
                continue
            if "dataset" in cols and "model" in cols:
                traces_table = t
                break
        if traces_table is None:
            raise RuntimeError("Could not find a traces-like table in the SQLite DB")

    cols = [c["name"] for c in conn.execute(f"PRAGMA table_info({traces_table})").fetchall()]
    idx_col = "index" if "index" in cols else ("trace_index" if "trace_index" in cols else None)
    score_col = "score" if "score" in cols else ("raw_score" if "raw_score" in cols else None)
    if idx_col is None or score_col is None:
        raise RuntimeError(f"Could not locate index/score columns in table {traces_table}: cols={cols}")

    q = f"""
        SELECT
            LOWER(dataset) AS dataset,
            model AS model_raw,
            {idx_col} AS trace_index,
            {score_col} AS trace_score
        FROM {traces_table}
    """
    df = pd.read_sql_query(q, conn)
    conn.close()

    df["index"] = df["trace_index"].astype(int)
    df["trace_correct"] = df["trace_score"].astype(float) > 0.5

    df = df[["dataset", "model_raw", "index", "trace_correct"]].copy()
    logger.info(f"Loaded trace correctness: rows={len(df)} from table={traces_table}")
    return df


def _build_rm_aggregates(
    df_rm_trace: pd.DataFrame,
    df_trace_correct: pd.DataFrame,
    *,
    logger: logging.Logger,
    rm_cols: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute unconditional and correct-only RM means per (dataset, canonical_model)."""
    miss = [c for c in rm_cols if c not in df_rm_trace.columns]
    if miss:
        raise RuntimeError(f"Missing expected RM columns in RM table: {miss}")

    df = df_rm_trace.merge(df_trace_correct, on=["dataset", "model_raw", "index"], how="left")
    df["trace_correct"] = df["trace_correct"].fillna(False)

    df["model"] = df["model_raw"].map(canonical_model_name)
    df = _filter_excluded_models(df, model_col="model")

    df["rm_mean_2"] = df[list(rm_cols)].mean(axis=1, skipna=True)

    # Unconditional aggregate.
    df_uncond = (
        df.groupby(["dataset", "model"], as_index=False)["rm_mean_2"]
        .mean()
        .rename(columns={"rm_mean_2": "rm_mean_uncond"})
    )

    # Correct-only aggregate.
    df_corr = df[df["trace_correct"]].copy()
    df_corr_only = (
        df_corr.groupby(["dataset", "model"], as_index=False)["rm_mean_2"]
        .mean()
        .rename(columns={"rm_mean_2": "rm_mean_correct_only"})
    )

    logger.info(f"Built RM aggregates: uncond_rows={len(df_uncond)}, correct_only_rows={len(df_corr_only)}")
    return df_uncond, df_corr_only


def _base_scatter_style(axis_fp: Optional[font_manager.FontProperties]) -> Dict[str, Any]:
    if axis_fp is not None:
        try:
            base = axis_fp.get_name()
            matplotlib.rcParams["font.family"] = base
            matplotlib.rcParams["font.weight"] = "normal"
        except Exception:
            pass

    sns.set_style("whitegrid")
    return {
        "title_size": 15,
        "label_size": 13,
        "tick_size": 11,
        "point_size": 55,
        "edge_lw": 0.35,
    }


def _plot_scatter(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    title: str,
    x_label: str,
    y_label: str,
    out_base: str,
    model_colors: Dict[str, str],
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
    invert_y: bool = False,
    alpha: float = 0.85,
    dpi: int = 300,
) -> None:
    style = _base_scatter_style(axis_fp)

    # Square figures so three fit side by side.
    fig, ax = plt.subplots(figsize=(6.5, 6.5))

    # Plot per dataset with distinct markers; color by model.
    ds_label = {"math": "MATH", "gpqa": "GPQA", "connections": "Connections"}
    for ds, g in df.groupby("dataset"):
        mk = _dataset_marker(ds)
        colors = [get_model_color(m, model_colors) for m in g["model"].astype(str).tolist()]
        ax.scatter(
            g[x_col].astype(float),
            g[y_col].astype(float),
            s=style["point_size"],
            c=colors,
            marker=mk,
            alpha=alpha,
            edgecolors="black",
            linewidths=style["edge_lw"],
            label=ds_label.get(str(ds).lower(), str(ds)),
            zorder=3,
        )

    ax.set_xlabel(x_label, fontsize=style["label_size"])
    ax.set_ylabel(y_label, fontsize=style["label_size"])
    ax.tick_params(axis="both", labelsize=style["tick_size"])

    # Global line-of-best-fit across all points (for the plotted subset).
    _add_lobf(
        ax,
        x=df[x_col].to_numpy(dtype=float),
        y=df[y_col].to_numpy(dtype=float),
        color="#222222",
        alpha=0.95,
        linestyle="-",
        linewidth=1.1,
        text_xy_axes=(0.03, 0.03),
        axis_fp=axis_fp,
        text_size=10,
        label_prefix="LOBF",
    )

    if invert_y:
        ax.invert_yaxis()

    _apply_axis_fonts(ax, title=title, title_fp=title_fp, axis_fp=axis_fp)
    ax.title.set_fontsize(style["title_size"])

    # Legend outside the axes.
    _legend_outside(ax, axis_fp=axis_fp, title="Dataset")

    fig.tight_layout()
    _save_fig(fig, out_base, dpi=dpi)


def plot_tu_vs_rm(
    df_points: pd.DataFrame,
    df_rm: pd.DataFrame,
    *,
    y_col: str,
    title: str,
    out_base: str,
    model_colors: Dict[str, str],
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
    dpi: int,
) -> None:
    df = df_points.merge(df_rm, on=["dataset", "model"], how="inner")
    df = df.dropna(subset=["pu_avg_correctness", y_col]).copy()
    if df.empty:
        raise RuntimeError(f"No points to plot for {title} after joining + dropna.")

    _plot_scatter(
        df,
        x_col="pu_avg_correctness",
        y_col=y_col,
        title=title,
        x_label="TU average correctness",
        y_label="Reward model score",
        out_base=out_base,
        model_colors=model_colors,
        title_fp=title_fp,
        axis_fp=axis_fp,
        invert_y=False,
        alpha=0.85,
        dpi=dpi,
    )


def plot_tu_vs_linearity_r2(
    df_points: pd.DataFrame,
    *,
    model_colors: Dict[str, str],
    out_base: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
    dpi: int,
) -> None:
    df = df_points.dropna(subset=["pu_avg_correctness", "pu_linearity_r2"]).copy()
    if df.empty:
        raise RuntimeError("No points to plot for TU vs TU SOTU (hazard entropy) (all NaN after dropna)")
    _plot_scatter(
        df,
        x_col="pu_avg_correctness",
        y_col="pu_linearity_r2",
        title="TU Avg Correctness vs TU SOTU (Hazard Entropy)",
        x_label="TU average correctness",
        y_label="TU SOTU (hazard entropy; higher is better)",
        out_base=out_base,
        model_colors=model_colors,
        title_fp=title_fp,
        axis_fp=axis_fp,
        invert_y=False,
        alpha=0.85,
        dpi=dpi,
    )


def plot_tu_vs_accuracy(
    df_points: pd.DataFrame,
    *,
    model_colors: Dict[str, str],
    out_base: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
    dpi: int,
) -> None:
    df = df_points.dropna(subset=["pu_avg_correctness", "accuracy"]).copy()
    if df.empty:
        raise RuntimeError("No points to plot for TU vs accuracy (all NaN after dropna)")
    _plot_scatter(
        df,
        x_col="pu_avg_correctness",
        y_col="accuracy",
        title="TU Avg Correctness vs Accuracy",
        x_label="TU average correctness",
        y_label="Accuracy",
        out_base=out_base,
        model_colors=model_colors,
        title_fp=title_fp,
        axis_fp=axis_fp,
        invert_y=False,
        alpha=0.85,
        dpi=dpi,
    )


def _zscore(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    mu = float(np.nanmean(x.to_numpy(dtype=float)))
    sd = float(np.nanstd(x.to_numpy(dtype=float)))
    if not np.isfinite(sd) or sd == 0.0:
        return x * 0.0
    return (x - mu) / sd


def plot_content_vs_tu_tradeoff(
    df_points: pd.DataFrame,
    *,
    model_colors: Dict[str, str],
    out_base: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
    dpi: int,
) -> None:
    """Scatter: content-cost composite vs transfer-utility composite.

    Content composite (higher = more cost): z-avg(tokens, redundancy, backtracking_steps).
    TU composite (higher = better): z-avg(avg_correctness, linearity_r2, -regression_rate).
    """

    df = df_points.copy()
    need = [
        "content_token_length",
        "content_redundancy",
        "content_backtracking_steps",
        "pu_avg_correctness",
        "pu_linearity_r2",
        "pu_regression_rate",
    ]
    for c in need:
        if c not in df.columns:
            df[c] = np.nan

    # Direction-align and z-score.
    z_tokens = _zscore(df["content_token_length"])
    z_red = _zscore(df["content_redundancy"])
    z_bt = _zscore(df["content_backtracking_steps"])
    df["content_cost_zavg"] = pd.concat([z_tokens, z_red, z_bt], axis=1).mean(axis=1, skipna=False)

    z_tu_acc = _zscore(df["pu_avg_correctness"])
    z_tu_lin = _zscore(pd.to_numeric(df["pu_linearity_r2"], errors="coerce"))
    z_tu_reg = _zscore(-pd.to_numeric(df["pu_regression_rate"], errors="coerce"))
    df["tu_utility_zavg"] = pd.concat([z_tu_acc, z_tu_lin, z_tu_reg], axis=1).mean(axis=1, skipna=False)

    df = df.dropna(subset=["content_cost_zavg", "tu_utility_zavg"]).copy()

    # Identify nondominated (Pareto frontier) points: minimize content cost, maximize TU utility.
    # A point i is dominated if exists j with cost_j <= cost_i and tu_j >= tu_i and at least one strict.
    costs = df["content_cost_zavg"].to_numpy(dtype=float)
    tus = df["tu_utility_zavg"].to_numpy(dtype=float)
    is_frontier = np.ones(len(df), dtype=bool)
    for i in range(len(df)):
        if not is_frontier[i]:
            continue
        dominated_by_any = False
        for j in range(len(df)):
            if i == j:
                continue
            if (costs[j] <= costs[i] and tus[j] >= tus[i]) and (costs[j] < costs[i] or tus[j] > tus[i]):
                dominated_by_any = True
                break
        if dominated_by_any:
            is_frontier[i] = False
    df["is_pareto_frontier"] = is_frontier

    _plot_scatter(
        df,
        x_col="content_cost_zavg",
        y_col="tu_utility_zavg",
        title="Content Cost vs Transfer Utility",
        x_label="Content cost (z-avg: tokens, redundancy, backtracking)",
        y_label="Transfer utility (z-avg: TU metrics)",
        out_base=out_base,
        model_colors=model_colors,
        title_fp=title_fp,
        axis_fp=axis_fp,
        invert_y=False,
        alpha=0.85,
        dpi=dpi,
    )

    # Also save an overlay version that highlights the frontier and draws a connecting line.
    style = _base_scatter_style(axis_fp)
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    for ds, g in df.groupby("dataset"):
        mk = _dataset_marker(ds)
        colors = [get_model_color(m, model_colors) for m in g["model"].astype(str).tolist()]
        ax.scatter(
            g["content_cost_zavg"].astype(float),
            g["tu_utility_zavg"].astype(float),
            s=style["point_size"],
            c=colors,
            marker=mk,
            alpha=0.85,
            edgecolors="black",
            linewidths=style["edge_lw"],
            zorder=3,
        )

    # Frontier highlight.
    f = df[df["is_pareto_frontier"]].copy().sort_values("content_cost_zavg")
    if not f.empty:
        ax.scatter(
            f["content_cost_zavg"].astype(float),
            f["tu_utility_zavg"].astype(float),
            s=style["point_size"] * 1.25,
            facecolors="none",
            edgecolors="black",
            linewidths=1.2,
            zorder=4,
        )
        ax.plot(
            f["content_cost_zavg"].astype(float),
            f["tu_utility_zavg"].astype(float),
            color="#111111",
            linewidth=1.1,
            alpha=0.8,
            zorder=2,
        )

    # LOBF + pearson stats.
    _add_lobf(
        ax,
        x=df["content_cost_zavg"].to_numpy(dtype=float),
        y=df["tu_utility_zavg"].to_numpy(dtype=float),
        color="#222222",
        alpha=0.95,
        linestyle="-",
        linewidth=1.1,
        text_xy_axes=(0.03, 0.97),
        axis_fp=axis_fp,
        text_size=10,
        label_prefix="LOBF",
    )

    ax.set_xlabel("Content cost (z-avg: tokens, redundancy, backtracking)", fontsize=style["label_size"])
    ax.set_ylabel("Transfer utility (z-avg: TU metrics)", fontsize=style["label_size"])
    ax.tick_params(axis="both", labelsize=style["tick_size"])
    _apply_axis_fonts(ax, title="Content Cost vs Transfer Utility (Pareto)", title_fp=title_fp, axis_fp=axis_fp)
    ax.title.set_fontsize(style["title_size"])
    fig.tight_layout()
    _save_fig(fig, out_base + "_pareto", dpi=dpi)

    # Save frontier point list.
    df[df["is_pareto_frontier"]].sort_values(["dataset", "model"]).to_csv(out_base + "_pareto_points.csv", index=False)


def plot_tu_vs_accuracy_per_dataset(
    df_points: pd.DataFrame,
    *,
    model_colors: Dict[str, str],
    out_dir: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
    dpi: int,
) -> None:
    """Emit one square plot per dataset to avoid pooled-correlation confusion."""

    for ds in ["math", "gpqa", "connections"]:
        g = df_points[df_points["dataset"].astype(str).str.lower() == ds].copy()
        g = g.dropna(subset=["pu_avg_correctness", "accuracy"]).copy()
        if g.empty:
            continue
        _plot_scatter(
            g,
            x_col="pu_avg_correctness",
            y_col="accuracy",
            title=f"TU Avg Correctness vs Accuracy ({ds.upper()})",
            x_label="TU average correctness",
            y_label="Accuracy",
            out_base=osp.join(out_dir, f"scatter_03_{ds}_tu_avg_correctness_vs_accuracy"),
            model_colors=model_colors,
            title_fp=title_fp,
            axis_fp=axis_fp,
            invert_y=False,
            alpha=0.85,
            dpi=dpi,
        )


def plot_content_components_vs_tu(
    df_points: pd.DataFrame,
    *,
    model_colors: Dict[str, str],
    out_dir_base: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
    dpi: int,
) -> None:
    """Supporting plots: each content metric vs TU composite."""

    df = df_points.copy()
    z_tu_acc = _zscore(df["pu_avg_correctness"])
    z_tu_lin = _zscore(pd.to_numeric(df["pu_linearity_r2"], errors="coerce"))
    z_tu_reg = _zscore(-pd.to_numeric(df["pu_regression_rate"], errors="coerce"))
    df["tu_utility_zavg"] = pd.concat([z_tu_acc, z_tu_lin, z_tu_reg], axis=1).mean(axis=1, skipna=False)

    specs = [
        ("content_token_length", "Token length", "Token length"),
        ("content_redundancy", "Redundancy", "Redundancy"),
        ("content_backtracking_steps", "Backtracking steps", "Backtracking steps (expected)"),
    ]
    for col, short, xlab in specs:
        dfx = df.dropna(subset=[col, "tu_utility_zavg"]).copy()
        _plot_scatter(
            dfx,
            x_col=col,
            y_col="tu_utility_zavg",
            title=f"{short} vs Transfer Utility",
            x_label=xlab,
            y_label="Transfer utility (z-avg: TU metrics)",
            out_base=osp.join(out_dir_base, f"scatter_{short.lower().replace(' ', '_')}_vs_tu_utility"),
            model_colors=model_colors,
            title_fp=title_fp,
            axis_fp=axis_fp,
            invert_y=False,
            alpha=0.85,
            dpi=dpi,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scatter plots of the per-model metrics")
    p.add_argument("--db_path", type=str, default="outputs/traces.db", help="SQLite DB path (outputs/traces.db)")
    p.add_argument("--outputs_dir", type=str, default="outputs", help="Base outputs directory (for reward_model_analysis)")
    p.add_argument(
        "--out_dir",
        type=str,
        default="analysis/experiments/scatter_plots",
        help="Directory to write plots (timestamped subdir will be created)",
    )
    # Optional positional output dir: python scatter_plots.py --db_path ... some/out/dir
    p.add_argument(
        "out_dir_pos",
        nargs="?",
        default=None,
        help="Optional output directory (positional). Overrides --out_dir if provided.",
    )
    p.add_argument("--max_rm_files", type=int, default=None, help="Optional cap on RM pickle files loaded (debug)")
    # Unused; kept so older command lines still parse.
    p.add_argument("--alpha_light", type=float, default=0.25, help="(unused) Alpha for unconditional RM layer")
    p.add_argument("--alpha_dark", type=float, default=0.9, help="(unused) Alpha for correct-only RM layer")
    p.add_argument("--dpi", type=int, default=300, help="Output PNG DPI")
    p.add_argument(
        "--rm_cols",
        type=str,
        default=None,
        help=(
            "Optional comma-separated list of rm::<name> columns to average. "
            "If omitted, averages across all available rm::* columns found in the RM pickles."
        ),
    )
    return p.parse_args()


def main() -> None:
    logger = _setup_logger()

    # Log CUDA availability without requiring torch.
    cuda = False
    try:
        import torch  # type: ignore

        cuda = bool(torch.cuda.is_available())
    except Exception:
        cuda = False

    args = parse_args()

    out_dir = args.out_dir_pos if args.out_dir_pos is not None else args.out_dir
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = osp.join(out_dir, run_stamp)
    os.makedirs(run_dir, exist_ok=True)

    logger.info(
        f"Starting {__name__}: timestamp={datetime.now().isoformat()}, user={os.getenv('USER')}, cuda={cuda}"
    )
    logger.info(f"db_path={args.db_path}")
    logger.info(f"outputs_dir={args.outputs_dir}")
    logger.info(f"out_dir={out_dir}")
    logger.info(f"run_dir={run_dir}")

    title_fp, axis_fp = _load_fonts(logger)

    # Model colors shared with the dashboard (src/viz/app_db.py).
    model_colors = _load_model_colors_from_app_db(
        str(_REPO_ROOT / "src" / "viz" / "app_db.py"),
        logger=logger,
    )

    # Per-(dataset, model) core points from leaderboard (cache-backed).
    df_points = _load_leaderboard_metrics(args.db_path, logger=logger)

    # Save the exact point table used for the plots.
    points_csv = osp.join(run_dir, "scatter_points_model_dataset.csv")
    df_points.sort_values(["dataset", "model"]).to_csv(points_csv, index=False)
    logger.info(f"Wrote point table to {points_csv}")

    # RM aggregates (unconditional + correct-only) from RM pickles + DB correctness.
    df_rm_trace = _load_rm_per_trace(args.outputs_dir, logger=logger, max_files=args.max_rm_files)
    df_trace_correct = _load_trace_correctness_from_db(args.db_path, logger=logger)

    rm_cols_all = [c for c in df_rm_trace.columns if str(c).startswith("rm::")]
    if args.rm_cols:
        rm_cols = [c.strip() for c in str(args.rm_cols).split(",") if c.strip()]
    else:
        rm_cols = rm_cols_all
    if not rm_cols:
        raise RuntimeError("No rm::* columns found in reward_model_analysis pickles")
    df_rm_uncond, df_rm_correct = _build_rm_aggregates(
        df_rm_trace,
        df_trace_correct,
        logger=logger,
        rm_cols=rm_cols,
    )

    df_rm_uncond.sort_values(["dataset", "model"]).to_csv(
        osp.join(run_dir, "rm_aggregates_unconditional.csv"), index=False
    )
    df_rm_correct.sort_values(["dataset", "model"]).to_csv(
        osp.join(run_dir, "rm_aggregates_correct_only.csv"), index=False
    )

    # JSON summary of the run.
    summary_path = osp.join(run_dir, "scatter_inputs_summary.json")
    with open(summary_path, "w") as f:
        json.dump(
            {
                "generated_on": datetime.now().isoformat(),
                "db_path": args.db_path,
                "outputs_dir": args.outputs_dir,
                "n_points": int(len(df_points)),
                "n_rm_uncond": int(len(df_rm_uncond)),
                "n_rm_correct_only": int(len(df_rm_correct)),
                "rm_cols": rm_cols,
                "alpha_light_unused": float(args.alpha_light),
                "alpha_dark_unused": float(args.alpha_dark),
            },
            f,
            indent=2,
            sort_keys=True,
        )
    logger.info(f"Wrote input summary to {summary_path}")

    # Plot 1a: TU avg correctness vs RM mean (unconditional).
    plot_tu_vs_rm(
        df_points,
        df_rm_uncond,
        y_col="rm_mean_uncond",
        title="TU Avg Correctness vs Reward Model (Unconditional)",
        out_base=osp.join(run_dir, "scatter_01a_tu_avg_correctness_vs_rm_uncond"),
        model_colors=model_colors,
        title_fp=title_fp,
        axis_fp=axis_fp,
        dpi=args.dpi,
    )

    # Plot 1b: TU avg correctness vs RM mean (correct-only).
    plot_tu_vs_rm(
        df_points,
        df_rm_correct,
        y_col="rm_mean_correct_only",
        title="TU Avg Correctness vs Reward Model (Correct-only)",
        out_base=osp.join(run_dir, "scatter_01b_tu_avg_correctness_vs_rm_correct_only"),
        model_colors=model_colors,
        title_fp=title_fp,
        axis_fp=axis_fp,
        dpi=args.dpi,
    )

    # Plot 2: TU avg correctness vs TU SOTU (hazard entropy).
    plot_tu_vs_linearity_r2(
        df_points,
        model_colors=model_colors,
        out_base=osp.join(run_dir, "scatter_02_tu_avg_correctness_vs_tu_linearity_r2"),
        title_fp=title_fp,
        axis_fp=axis_fp,
        dpi=args.dpi,
    )

    # Plot 3: TU avg correctness vs accuracy.
    plot_tu_vs_accuracy(
        df_points,
        model_colors=model_colors,
        out_base=osp.join(run_dir, "scatter_03_tu_avg_correctness_vs_accuracy"),
        title_fp=title_fp,
        axis_fp=axis_fp,
        dpi=args.dpi,
    )

    # Plot 3 (per-dataset): avoid pooled correlation confusion.
    plot_tu_vs_accuracy_per_dataset(
        df_points,
        model_colors=model_colors,
        out_dir=run_dir,
        title_fp=title_fp,
        axis_fp=axis_fp,
        dpi=args.dpi,
    )

    # Plot 4: content-cost vs TU-utility composite tradeoff.
    plot_content_vs_tu_tradeoff(
        df_points,
        model_colors=model_colors,
        out_base=osp.join(run_dir, "scatter_04_content_cost_vs_tu_utility"),
        title_fp=title_fp,
        axis_fp=axis_fp,
        dpi=args.dpi,
    )

    # Supporting plots: each content component vs TU composite.
    plot_content_components_vs_tu(
        df_points,
        model_colors=model_colors,
        out_dir_base=run_dir,
        title_fp=title_fp,
        axis_fp=axis_fp,
        dpi=args.dpi,
    )

    logger.info(f"Done. Wrote plots under: {run_dir}")


if __name__ == "__main__":
    main()