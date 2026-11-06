# scoring_suite_unified.py: build per-(dataset, model) metric tables from the SQLite trace DB and produce the
# ranking tables (LaTeX), metric bar panels, pareto/scatter grids and rank-stability heatmaps.


from __future__ import annotations

import argparse
import ast
import hashlib
import logging
import os
import os.path as osp
import sqlite3
import subprocess
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

import numpy as np
import pandas as pd


# Ensure repo root is on sys.path when running as a script.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# Ensure matplotlib stays headless and avoids shared-cache locking.
os.makedirs("file_logs", exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", osp.join("file_logs", "mpl_config"))
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager
from scipy import stats


def _read_pickle(path: str) -> Any:
    import pickle

    with open(path, "rb") as f:
        return pickle.load(f)


def _limit_rm_paths_balanced(paths: List[str], max_files: Optional[int]) -> List[str]:
    """Limit RM pickle files while keeping every dataset represented (as in scatter_plots.py)."""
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

    by_ds: Dict[str, List[str]] = {"math": [], "gpqa": [], "lsat": []}
    other: List[str] = []
    for p in paths:
        ds = osp.basename(osp.dirname(osp.dirname(p))).lower()
        if ds in by_ds:
            by_ds[ds].append(p)
        else:
            other.append(p)

    out: List[str] = []
    keys = ["math", "gpqa", "lsat"]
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


def _load_rm_per_trace(outputs_dir: str, *, logger: logging.Logger, max_files: Optional[int] = None) -> pd.DataFrame:
    """Load reward_model_analysis pickles and return per-trace RM columns.

    Same as scatter_plots.py. Returns columns: dataset, model_raw, index, rm::<rm_safe>...
    """
    import glob

    def _extract_score(d: Dict[str, Any]) -> float:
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

        rbm = d.get("rewards_by_model")
        if isinstance(rbm, dict):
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

    if not rows:
        raise RuntimeError("No RM rows loaded from reward_model_analysis pickles")

    df = pd.DataFrame(rows)
    df = df.groupby(["dataset", "model_raw", "index"], as_index=False).mean(numeric_only=True)

    rm_cols = [c for c in df.columns if str(c).startswith("rm::")]
    for c in rm_cols:
        na = float(df[c].isna().mean())
        logger.info(f"RM column missingness: {c} na={na:.3f}")

    logger.info(f"Loaded RM per-trace: rows={len(df)}, cols={len(df.columns)}")
    return df


def _load_trace_correctness_from_db(db_path: str, *, logger: logging.Logger) -> pd.DataFrame:
    """Load per-trace correctness mask from SQLite.

    Same as scatter_plots.py. A trace counts as correct when score > 0.5.
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    tables = [r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    if "traces" in tables:
        traces_table = "traces"
    else:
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

    df["rm_mean_2"] = df[list(rm_cols)].mean(axis=1, skipna=True)

    df_uncond = (
        df.groupby(["dataset", "model"], as_index=False)["rm_mean_2"]
        .mean()
        .rename(columns={"rm_mean_2": "rm_mean_uncond"})
    )

    df_corr = df[df["trace_correct"]].copy()
    df_corr_only = (
        df_corr.groupby(["dataset", "model"], as_index=False)["rm_mean_2"]
        .mean()
        .rename(columns={"rm_mean_2": "rm_mean_correct_only"})
    )

    logger.info(f"Built RM aggregates: uncond_rows={len(df_uncond)}, correct_only_rows={len(df_corr_only)}")
    return df_uncond, df_corr_only


def _dataset_marker(dataset: str) -> str:
    ds = str(dataset or "").strip().lower()
    if ds == "math":
        return "o"
    if ds == "gpqa":
        return "D"
    if ds == "lsat":
        return "s"
    return "o"


def _deterministic_hsl(name: str) -> str:
    h = hashlib.md5(name.encode("utf-8", errors="replace")).hexdigest()
    hue = int(h[:6], 16) % 360
    light = 35 + (int(h[6:8], 16) % 15)
    return f"hsl({hue}, 80%, {light}%)"


def _hsl_to_hex(hsl: str) -> Optional[str]:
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


def _legend_outside(ax: plt.Axes, *, axis_fp: Optional[font_manager.FontProperties], title: Optional[str] = None) -> None:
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


def _fit_line(x: np.ndarray, y: np.ndarray) -> Optional[Tuple[float, float, float, float, int]]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    n = int(x.size)
    if n < 2:
        return None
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
    log_path = osp.join("file_logs", f"scoring_suite_unified_{timestamp}.log")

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


def _load_fonts(logger: logging.Logger) -> Tuple[Optional[font_manager.FontProperties], Optional[font_manager.FontProperties]]:
    """Load Volkhov (title) and Ubuntu (axis) from ~/fonts if present."""
    volkhov_dir = osp.expanduser("~/fonts/Volkhov")
    ubuntu_dir = osp.expanduser("~/fonts/Ubuntu")

    def pick_font(directory: str, *, prefer: Sequence[str], avoid: Sequence[str]) -> Optional[str]:
        if not osp.isdir(directory):
            return None
        candidates: List[str] = []
        for root, _dirs, files in os.walk(directory):
            for f in files:
                if f.lower().endswith((".ttf", ".otf")):
                    candidates.append(osp.join(root, f))
        candidates = sorted(candidates)

        def ok(path: str) -> bool:
            p = path.lower()
            if any(a.lower() in p for a in avoid):
                return False
            if prefer:
                return any(pr.lower() in p for pr in prefer)
            return True

        for cand in candidates:
            if ok(cand):
                return cand
        return candidates[0] if candidates else None

    title_fp = None
    axis_fp = None

    try:
        volkhov_path = pick_font(volkhov_dir, prefer=("volkhov",), avoid=())
        if volkhov_path:
            title_fp = font_manager.FontProperties(fname=volkhov_path)
    except Exception as e:
        logger.warning(f"Failed to load title font: {e}")

    try:
        ubuntu_path = pick_font(ubuntu_dir, prefer=("regular", "ubuntu"), avoid=("bold", "italic", "oblique"))
        if ubuntu_path:
            axis_fp = font_manager.FontProperties(fname=ubuntu_path)
    except Exception as e:
        logger.warning(f"Failed to load axis font: {e}")

    return title_fp, axis_fp


def _save_df_csv(df: pd.DataFrame, out_base: str) -> str:
    os.makedirs(osp.dirname(out_base), exist_ok=True)
    out_path = out_base + ".csv"
    df.to_csv(out_path, index=False)
    return out_path


def _save_fig_svg(fig: plt.Figure, out_base: str, *, dpi: Optional[int] = None, tight: bool = True) -> str:
    os.makedirs(osp.dirname(out_base), exist_ok=True)
    bbox = "tight" if tight else None

    # Make SVGs robust for paper tooling.
    # Artists are not rasterized, so bar charts stay true vector paths.
    prev_fonttype = matplotlib.rcParams.get("svg.fonttype", "path")
    try:
        matplotlib.rcParams["svg.fonttype"] = "path"
        save_kwargs: Dict[str, Any] = {"format": "svg", "bbox_inches": bbox}
        if dpi is not None:
            save_kwargs["dpi"] = int(dpi)
        fig.savefig(out_base + ".svg", **save_kwargs)
    finally:
        try:
            matplotlib.rcParams["svg.fonttype"] = prev_fonttype
        except Exception:
            pass

    # Also save a high-res PNG alongside every SVG.
    png_kwargs: Dict[str, Any] = {"format": "png", "bbox_inches": bbox, "dpi": 300}
    fig.savefig(out_base + ".png", **png_kwargs)

    plt.close(fig)
    return out_base + ".svg"


def _display_model_name_no_provider(model: str) -> str:
    """Short display name for plots: drop provider prefix like 'google/' or 'google_'."""
    m = str(model or "").strip()
    if not m:
        return m

    if "/" in m:
        parts = [p for p in m.split("/") if p]
        if len(parts) >= 2:
            return "/".join(parts[1:])
        return parts[-1] if parts else m

    providers = {
        "google",
        "openai",
        "mistralai",
        "nvidia",
        "qwen",
        "deepseek-ai",
        "deepseek",
        "anthropic",
        "meta-llama",
        "fireworks",
    }
    if "_" in m:
        prefix, rest = m.split("_", 1)
        if prefix.lower() in providers and rest:
            return rest
    return m


def _parse_csv_list(s: Optional[str], *, lower: bool = False) -> Optional[List[str]]:
    if not s:
        return None
    items = [x.strip() for x in str(s).split(",") if x.strip()]
    if not items:
        return None
    if lower:
        return [x.lower() for x in items]
    return items


def canonical_model_name(model: str) -> str:
    """Canonicalize model strings for consistent joins."""
    m = str(model or "").strip()
    if not m:
        return ""
    m = m.replace("/", "_")
    low = m.lower()

    # Merge DeepSeek R1 0528 variants.
    # The DB uses the short key `deepseek-r1-0528`; keeping it lets `--metrics_source dashboard_csv`
    # output be compared directly with the dashboard leaderboard.
    if "deepseek" in low and "r1-0528" in low:
        return "deepseek-r1-0528"

    return m


def _is_excluded_model(model: str) -> bool:
    """Return True if the model is excluded from the ranking outputs (baselines, incomplete-coverage teachers)."""
    m = str(model or "").strip()
    low = m.lower()

    if "ground_truth" in low or "groundtruth" in low:
        return True

    if "meta-llama" in low or "meta_llama" in low:
        if "meta-llama-3.1-70b-instruct" in low:
            return True
        if "meta-llama-3.1-8b-instruct" in low:
            return True

    if "qwen3-32b" in low:
        return True
    if "qwen3-0.6b" in low:
        return True

    return False


def _filter_excluded_models(df: pd.DataFrame, *, model_col: str = "model") -> pd.DataFrame:
    if df.empty or model_col not in df.columns:
        return df
    return df[~df[model_col].astype(str).map(_is_excluded_model)].copy()


def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        v = float(x)
        return v if np.isfinite(v) else None
    except Exception:
        return None


def _validate_regression_rate_fraction(s: pd.Series, *, context: str = "") -> None:
    """Warn (non-fatally) if the regression-rate fraction is outside [0, 1], i.e. a percent/fraction mix-up."""
    try:
        x = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return
        mx = float(np.max(x))
        mn = float(np.min(x))
        if mx > 1.25 or mn < -0.25:
            raise ValueError(f"RR fraction outside [0,1] range: min={mn:.3g} max={mx:.3g}")
    except Exception as e:
        msg = f"Regression-rate fraction validation failed"
        if context:
            msg += f" ({context})"
        msg += f": {e}"
        logging.getLogger(__name__).warning(msg)


def _deterministic_color(name: str) -> str:
    h = hashlib.md5(name.encode("utf-8", errors="replace")).hexdigest()
    hue = int(h[:6], 16) % 360

    # Convert HSL -> RGB hex for matplotlib compatibility.
    # Fixed saturation/lightness.
    import colorsys

    s = 0.55
    l = 0.45
    r, g, b = colorsys.hls_to_rgb(hue / 360.0, l, s)
    return "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))


def _compute_sotu_entropy_from_mass(masses: np.ndarray) -> Optional[float]:
    masses = np.asarray(masses, dtype=float)
    total = float(np.sum(masses))
    if total <= 0.0:
        return None
    qv = masses / total
    eps = 1e-12
    h = -float(np.sum(qv * np.log(qv + eps)))
    denom = float(np.log(len(qv))) if len(qv) > 1 else 1.0
    return float(h / denom) if denom > 0 else 0.0


def _compute_pu_leaderboard_stats_from_tables(
    conn: sqlite3.Connection,
    *,
    logger: logging.Logger,
    datasets: Optional[List[str]] = None,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Compute TU curve stats per (dataset, teacher_model) from `pu_percentage_bins`.

    - FOTU: unweighted mean of per-bin mean_correct (students pooled equally per bin)
    - SOTU: mean normalized entropy of hazard_prob mass over bins (per student, then averaged)
    """
    where = ""
    params: List[Any] = []
    if datasets:
        placeholders = ",".join(["?"] * len(datasets))
        where = f"WHERE LOWER(dataset) IN ({placeholders})"
        params.extend([str(d).lower() for d in datasets])

    q = f"""
    SELECT
        LOWER(dataset) AS dataset,
        teacher_model,
        student_model,
        bin_center,
        mean_correct,
        hazard_prob
    FROM pu_percentage_bins
    {where}
    ORDER BY LOWER(dataset), teacher_model, bin_center, student_model
    """
    rows = conn.execute(q, tuple(params)).fetchall()
    if not rows:
        return {}

    by_bin: Dict[Tuple[str, str], Dict[float, List[float]]] = {}
    hazard_by_student: Dict[Tuple[str, str, str], Dict[float, float]] = {}

    for (ds, teacher_model, student_model, bin_center, mean_correct, hazard_prob) in rows:
        dataset = str(ds)
        teacher = canonical_model_name(str(teacher_model))
        student = str(student_model)
        x = float(bin_center)
        y = float(mean_correct)
        hz = float(hazard_prob or 0.0)

        by_bin.setdefault((dataset, teacher), {}).setdefault(x, []).append(y)
        hazard_by_student.setdefault((dataset, teacher, student), {})[x] = hz

    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for (dataset, teacher), bins in by_bin.items():
        points: List[Tuple[float, float]] = []
        for x, ys in bins.items():
            if ys:
                points.append((float(x), float(np.mean(ys))))
        points.sort(key=lambda t: t[0])

        fotu = float(np.mean([p[1] for p in points])) if points else None

        ents: List[float] = []
        student_keys = [k for k in hazard_by_student.keys() if k[0] == dataset and k[1] == teacher]
        for (_ds, _t, stu) in student_keys:
            hmap = hazard_by_student.get((_ds, _t, stu)) or {}
            masses = np.array([float(hmap.get(x, 0.0)) for (x, _y) in points], dtype=float)
            ent = _compute_sotu_entropy_from_mass(masses)
            if ent is not None and np.isfinite(ent):
                ents.append(float(ent))
        sotu = float(np.mean(ents)) if ents else None

        out[(dataset, teacher)] = {
            "pu_mean_accuracy": fotu,
            "pu_r2": sotu,
        }

    logger.info(f"Recomputed PU leaderboard stats from pu_percentage_bins: keys={len(out)}")
    return out


def _compute_pu_leaderboard_regressions_from_tables(
    conn: sqlite3.Connection,
    *,
    logger: logging.Logger,
    datasets: Optional[List[str]] = None,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Compute regression stats per (dataset, teacher_model) from `pu_regression_cache`."""
    where = ""
    params: List[Any] = []
    if datasets:
        placeholders = ",".join(["?"] * len(datasets))
        where = f"WHERE LOWER(dataset) IN ({placeholders})"
        params.extend([str(d).lower() for d in datasets])

    q = f"""
    SELECT
        LOWER(dataset) AS dataset,
        teacher_model,
        student_model,
        regression_percentage
    FROM pu_regression_cache
    {where}
    """
    rows = conn.execute(q, tuple(params)).fetchall()
    if not rows:
        return {}

    grouped: Dict[Tuple[str, str], List[float]] = {}
    for (ds, teacher_model, _student_model, regression_percentage) in rows:
        dataset = str(ds)
        teacher = canonical_model_name(str(teacher_model))
        pct = float(regression_percentage or 0.0)
        grouped.setdefault((dataset, teacher), []).append(pct)

    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for key, pcts in grouped.items():
        pct = float(np.mean(pcts)) if pcts else None
        out[key] = {"pu_regression_percentage": pct}

    logger.info(f"Recomputed PU regressions from pu_regression_cache: keys={len(out)}")
    return out


def build_ranking_table_from_db_aggregates(
    db_path: str,
    *,
    logger: logging.Logger,
    datasets: Optional[List[str]] = None,
    models: Optional[List[str]] = None,
    apply_model_filter: bool = True,
) -> pd.DataFrame:
    """Recompute dataset/model metrics from SQLite tables."""
    if not osp.exists(db_path):
        raise FileNotFoundError(f"DB not found: {db_path}")

    conn = sqlite3.connect(db_path)
    try:
        where = ""
        params: List[Any] = []
        if datasets:
            placeholders = ",".join(["?"] * len(datasets))
            where = f"WHERE LOWER(dataset) IN ({placeholders})"
            params.extend([str(d).lower() for d in datasets])

        df_acc = pd.read_sql_query(
            f"""
            SELECT LOWER(dataset) AS dataset, model AS model,
                   COUNT(*) AS n_traces,
                   AVG(CASE WHEN score > 0.5 THEN 1.0 ELSE 0.0 END) AS accuracy
            FROM traces
            {where}
            GROUP BY LOWER(dataset), model
            """,
            conn,
            params=params,
        )

        df_eff = pd.read_sql_query(
            f"""
            SELECT LOWER(dataset) AS dataset, model AS model, AVG(token_count) AS eff_token_length
            FROM efficiency_metrics
            {where}
            GROUP BY LOWER(dataset), model
            """,
            conn,
            params=params,
        )

        df_red = pd.read_sql_query(
            f"""
            SELECT LOWER(dataset) AS dataset, model AS model, AVG(redundancy_score) AS red_frac
            FROM redundancy_metrics
            {where}
            GROUP BY LOWER(dataset), model
            """,
            conn,
            params=params,
        )

        df_bt = pd.read_sql_query(
            f"""
            SELECT LOWER(dataset) AS dataset, model AS model,
                   AVG(COALESCE(num_backtracking_steps, 0)) AS bt_steps,
                   AVG(CASE WHEN backtracking_detected = 1 THEN 1.0 ELSE 0.0 END) AS bt_detected_rate
            FROM backtracking_results
            {where}
            GROUP BY LOWER(dataset), model
            """,
            conn,
            params=params,
        )

        pu_stats = _compute_pu_leaderboard_stats_from_tables(conn, logger=logger, datasets=datasets)
        pu_regs = _compute_pu_leaderboard_regressions_from_tables(conn, logger=logger, datasets=datasets)
    finally:
        conn.close()

    if df_acc.empty:
        return pd.DataFrame(
            columns=[
                "dataset",
                "model",
                "n_traces",
                "accuracy",
                "eff_token_length",
                "red_frac",
                "bt_steps",
                "bt_detected_rate",
                "pu_avg_correctness",
                "pu_linearity_r2",
                "pu_regression_rate",
            ]
        )

    df = df_acc.copy()
    df["model"] = df["model"].astype(str).map(canonical_model_name)
    for dfx in (df_eff, df_red, df_bt):
        if not dfx.empty:
            dfx = dfx.copy()
            dfx["model"] = dfx["model"].astype(str).map(canonical_model_name)
            df = df.merge(dfx, on=["dataset", "model"], how="left")

    df["pu_avg_correctness"] = np.nan
    df["pu_linearity_r2"] = np.nan
    df["pu_regression_rate"] = np.nan
    for i, r in df.iterrows():
        key = (str(r["dataset"]), str(r["model"]))
        s = pu_stats.get(key) or {}
        g = pu_regs.get(key) or {}
        if s.get("pu_mean_accuracy") is not None:
            df.at[i, "pu_avg_correctness"] = float(s["pu_mean_accuracy"])
        if s.get("pu_r2") is not None:
            df.at[i, "pu_linearity_r2"] = float(s["pu_r2"])
        if g.get("pu_regression_percentage") is not None:
            df.at[i, "pu_regression_rate"] = float(g["pu_regression_percentage"]) / 100.0

    if models:
        allow = {canonical_model_name(m) for m in models}
        df = df[df["model"].astype(str).isin(allow)].copy()

    if apply_model_filter:
        df = _filter_excluded_models(df, model_col="model")

    logger.info(f"Built ranking table from DB aggregates: rows={len(df)}")
    return df


def _metric_higher_better(metric: str) -> bool:
    return metric in {
        "accuracy",
        "pu_avg_correctness",
        "pu_linearity_r2",
        "fotu",
        "sotu",
        "tu_combo",
        "rm_mean_uncond",
        "rm_mean_correct_only",
    }


def _zscore_series(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    arr = x.to_numpy(dtype=float)
    mu = float(np.nanmean(arr))
    sd = float(np.nanstd(arr))
    if not np.isfinite(sd) or sd == 0.0:
        # Preserve NaNs; map finite values to 0.
        return x.where(x.isna(), other=0.0)
    return (x - mu) / sd


def _add_tu_combo(df: pd.DataFrame) -> pd.DataFrame:
    """Add `tu_combo` as a z-avg of TU components.

    Definition (higher is better):
      z(avg_correctness) + z(linearity_r2) + z(-regression_rate)
    """
    out = df.copy()
    if not {"pu_avg_correctness", "pu_linearity_r2", "pu_regression_rate"}.issubset(set(out.columns)):
        out["tu_combo"] = np.nan
        return out

    z_acc = _zscore_series(out["pu_avg_correctness"])
    z_lin = _zscore_series(out["pu_linearity_r2"])
    z_rr = _zscore_series(-pd.to_numeric(out["pu_regression_rate"], errors="coerce"))
    out["tu_combo"] = pd.concat([z_acc, z_lin, z_rr], axis=1).mean(axis=1, skipna=False)
    return out


def _add_content_combo(df: pd.DataFrame) -> pd.DataFrame:
    """Add `content_combo` as a z-avg of content cost components.

    Definition (higher is worse):
      z(eff_token_length) + z(red_frac) + z(bt_steps)
    """
    out = df.copy()
    if not {"eff_token_length", "red_frac", "bt_steps"}.issubset(set(out.columns)):
        out["content_combo"] = np.nan
        return out

    z_len = _zscore_series(out["eff_token_length"])
    z_red = _zscore_series(out["red_frac"])
    z_bt = _zscore_series(out["bt_steps"])
    out["content_combo"] = pd.concat([z_len, z_red, z_bt], axis=1).mean(axis=1, skipna=False)
    return out


def _order_pair_for_scatter(a: str, b: str) -> Tuple[str, str]:
    """Choose x/y ordering for a metric pair; FOTU (pu_avg_correctness) stays on the x-axis."""
    if a == "pu_avg_correctness" and b != "pu_avg_correctness":
        return a, b
    if b == "pu_avg_correctness" and a != "pu_avg_correctness":
        return b, a
    return a, b


def _rank_points_within_dataset(df: pd.DataFrame, *, value_col: str, higher_better: bool) -> pd.Series:
    """Return points where higher is better (N-best rank)."""
    rank = df.groupby("dataset")[value_col].rank(method="average", ascending=(not higher_better))
    n = df.groupby("dataset")[value_col].transform("count")
    return (n + 1) - rank


def compute_rank_tables(df_dm: pd.DataFrame, *, logger: logging.Logger) -> Tuple[pd.DataFrame, pd.DataFrame]:
    metrics = {
        "accuracy": ("accuracy", True),
        "eff": ("eff_token_length", False),
        "red": ("red_frac", False),
        "bt": ("bt_steps", False),
        "fotu": ("pu_avg_correctness", True),
        "sotu": ("pu_linearity_r2", True),
        "rr": ("pu_regression_rate", False),
    }

    df = df_dm.copy()
    for key, (col, hb) in metrics.items():
        if col not in df.columns:
            continue
        df[f"pts__{key}"] = _rank_points_within_dataset(df, value_col=col, higher_better=hb)

    df_avg = df.groupby("model", as_index=False).agg(**{f"avg_pts__{k}": (f"pts__{k}", "mean") for k in metrics.keys() if f"pts__{k}" in df.columns})
    logger.info(f"Computed rank tables: per-dataset rows={len(df)}, avg rows={len(df_avg)}")
    return df, df_avg


def compute_aggregated_ranking(
    df_dm: pd.DataFrame,
    *,
    weights: Dict[str, float],
    tu_subweights: Dict[str, float],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute aggregated score from rank-points (accuracy weight can be 0)."""
    df = df_dm.copy()

    def norm_pos(w: Dict[str, float]) -> Dict[str, float]:
        w_pos = {k: float(v) for k, v in (w or {}).items() if float(v) > 0}
        s = float(sum(w_pos.values()))
        if s <= 0:
            return {k: 0.0 for k in (w or {}).keys()}
        return {k: float(w_pos.get(k, 0.0)) / s for k in (w or {}).keys()}

    # TU sub-scores
    tu_cols = {
        "pu_avg_correctness": ("pu_avg_correctness", True),
        "pu_linearity_r2": ("pu_linearity_r2", True),
        "pu_regression_rate": ("pu_regression_rate", False),
    }
    for name, (col, hb) in tu_cols.items():
        if col in df.columns:
            df[f"pts__{name}"] = _rank_points_within_dataset(df, value_col=col, higher_better=hb)

    tu_w = norm_pos(tu_subweights)
    df["tu_score"] = 0.0
    for name in tu_cols.keys():
        c = f"pts__{name}"
        if c in df.columns:
            df["tu_score"] += float(tu_w.get(name, 0.0)) * df[c]

    df["eff_score"] = _rank_points_within_dataset(df, value_col="eff_token_length", higher_better=False)
    df["red_score"] = _rank_points_within_dataset(df, value_col="red_frac", higher_better=False)
    df["bt_score"] = _rank_points_within_dataset(df, value_col="bt_steps", higher_better=False)
    df["acc_score"] = _rank_points_within_dataset(df, value_col="accuracy", higher_better=True)

    w = norm_pos(
        {
            "accuracy": weights.get("accuracy", 0.0),
            "tu": weights.get("tu", 0.0),
            "efficiency": weights.get("efficiency", 0.0),
            "redundancy": weights.get("redundancy", 0.0),
            "backtracking": weights.get("backtracking", 0.0),
        }
    )

    df["contrib__acc"] = float(w.get("accuracy", 0.0)) * df["acc_score"]
    df["contrib__tu"] = float(w.get("tu", 0.0)) * df["tu_score"]
    df["contrib__eff"] = float(w.get("efficiency", 0.0)) * df["eff_score"]
    df["contrib__red"] = float(w.get("redundancy", 0.0)) * df["red_score"]
    df["contrib__bt"] = float(w.get("backtracking", 0.0)) * df["bt_score"]

    df["agg_score"] = df[["contrib__acc", "contrib__tu", "contrib__eff", "contrib__red", "contrib__bt"]].sum(axis=1)
    df["rank__agg"] = df.groupby("dataset")["agg_score"].rank(method="average", ascending=False)

    # Rank models within each dataset by agg_score, then average the within-dataset ranks,
    # so that no single high-variance dataset dominates.
    df["within_ds_rank"] = df.groupby("dataset")["agg_score"].rank(method="average", ascending=False)

    df_avg = df.groupby("model", as_index=False).agg(
        agg_score=("agg_score", "mean"),
        mean_within_ds_rank=("within_ds_rank", "mean"),
        contrib__acc_mean=("contrib__acc", "mean"),
        contrib__tu_mean=("contrib__tu", "mean"),
        contrib__eff_mean=("contrib__eff", "mean"),
        contrib__red_mean=("contrib__red", "mean"),
        contrib__bt_mean=("contrib__bt", "mean"),
    )
    # Final ranking: mean within-dataset rank (lower is better).
    df_avg["rank__agg"] = df_avg["mean_within_ds_rank"].rank(method="average", ascending=True)

    return df, df_avg


def _apply_font(ax: plt.Axes, *, axis_fp: Optional[font_manager.FontProperties]) -> None:
    if axis_fp is None:
        return
    try:
        for t in ax.get_xticklabels():
            t.set_fontproperties(axis_fp)
        for t in ax.get_yticklabels():
            t.set_fontproperties(axis_fp)
        ax.xaxis.label.set_fontproperties(axis_fp)
        ax.yaxis.label.set_fontproperties(axis_fp)
    except Exception:
        return


def plot_metric_rank_bars(
    df_model: pd.DataFrame,
    *,
    value_col: str,
    higher_better: bool,
    title: str,
    x_label: str,
    out_base: str,
    axis_fp: Optional[font_manager.FontProperties],
    title_fp: Optional[font_manager.FontProperties],
) -> None:
    d = df_model[["model", value_col]].dropna().copy()
    if d.empty:
        return

    # Drop excluded models.
    d = d[~d["model"].astype(str).map(_is_excluded_model)].copy()
    if d.empty:
        return

    d["value"] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna(subset=["value"]).copy()
    if d.empty:
        return

    d = d.sort_values(by="value", ascending=(not higher_better)).copy()

    model_colors = _load_model_colors_from_app_db(
        str(_REPO_ROOT / "src" / "viz" / "app_db.py"),
        logger=logging.getLogger(__name__),
    )

    # Narrow bars; figure height scales with the number of models.
    fig, ax = plt.subplots(figsize=(3.25, max(2.2, 0.22 * len(d) + 0.8)))
    y = np.arange(len(d))
    bar_colors = [get_model_color(str(m), model_colors) for m in d["model"].astype(str).tolist()]
    ax.barh(
        y,
        d["value"].astype(float).to_numpy(),
        color=bar_colors,
        alpha=0.9,
        edgecolor="white",
        linewidth=0.7,
    )
    ax.set_yticks(y)
    ax.set_yticklabels([_display_model_name_no_provider(str(m)) for m in d["model"].astype(str).tolist()])
    ax.invert_yaxis()
    ax.set_xlabel(x_label)
    ax.tick_params(axis="y", labelsize=7)
    ax.tick_params(axis="x", labelsize=7)
    if title_fp is not None:
        ax.set_title(title, fontproperties=title_fp)
    else:
        ax.set_title(title)
    _apply_font(ax, axis_fp=axis_fp)
    ax.grid(axis="x", alpha=0.2)

    # Fixed geometry: no bbox_inches="tight" for these compact figures.
    fig.subplots_adjust(left=0.40, right=0.98, bottom=0.18, top=0.90)
    _save_fig_svg(fig, out_base, tight=False)


def plot_aggregated_ranking_stacked(
    df_avg: pd.DataFrame,
    *,
    out_base: str,
    axis_fp: Optional[font_manager.FontProperties],
    title_fp: Optional[font_manager.FontProperties],
) -> None:
    if df_avg.empty:
        return

    d = df_avg.copy()
    d = d.sort_values(by="agg_score", ascending=False).copy()

    # Accuracy is excluded from the plot (its weight is 0 in the default ranking).
    parts = [
        ("TU", "contrib__tu_mean", "#4C78A8"),
        ("Efficiency", "contrib__eff_mean", "#F58518"),
        ("Redundancy", "contrib__red_mean", "#54A24B"),
        ("Backtracking", "contrib__bt_mean", "#B279A2"),
    ]

    fig, ax = plt.subplots(figsize=(9.2, max(4.2, 0.33 * len(d))))
    left = np.zeros(len(d), dtype=float)
    y = np.arange(len(d))
    for label, col, color in parts:
        vals = pd.to_numeric(d.get(col), errors="coerce").fillna(0.0).to_numpy(dtype=float)
        ax.barh(y, vals, left=left, color=color, alpha=0.9, label=label)
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels(d["model"].astype(str).tolist())
    ax.invert_yaxis()
    ax.set_xlabel("Aggregated score (rank-points, weighted)")
    if title_fp is not None:
        ax.set_title("Aggregated ranking (accuracy weight=0)", fontproperties=title_fp)
    else:
        ax.set_title("Aggregated ranking (accuracy weight=0)")
    _apply_font(ax, axis_fp=axis_fp)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    _save_fig_svg(fig, out_base)


def _build_metric_panel_tables_from_df_dm(
    *,
    df_dm: pd.DataFrame,
    logger: logging.Logger,
    datasets: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-dataset and pooled tables for the 6-panel metric plot from per-(dataset, model) metrics in df_dm.

    Datasets are pooled with equal weight (not weighted by trace count).
    """
    if df_dm.empty:
        return pd.DataFrame(), pd.DataFrame()

    want_ds = ["math", "gpqa", "lsat"]
    if datasets:
        want_set = {str(d).strip().lower() for d in datasets if str(d).strip()}
        want_ds = [d for d in want_ds if d in want_set]
    if not want_ds:
        return pd.DataFrame(), pd.DataFrame()

    cols = [
        "dataset",
        "model",
        "eff_token_length",
        "bt_steps",
        "red_frac",
        "pu_avg_correctness",
        "pu_linearity_r2",
        "pu_regression_rate",
    ]
    have = [c for c in cols if c in df_dm.columns]
    d = df_dm[have].copy()
    if d.empty:
        return pd.DataFrame(), pd.DataFrame()
    d["dataset"] = d["dataset"].astype(str).str.strip().str.lower()
    d["model"] = d["model"].astype(str)
    d = d[d["dataset"].isin(want_ds)].copy()
    if d.empty:
        return pd.DataFrame(), pd.DataFrame()

    metric_map = {
        "eff_token_length": "eff_token_length",
        "bt_steps": "bt_steps",
        "red_frac": "red_frac",
        "pu_avg_correctness": "pu_avg_correctness",
        "pu_linearity_r2": "pu_linearity_r2",
        "pu_regression_rate": "pu_regression_rate",
    }

    ds_rows: List[Dict[str, Any]] = []
    for metric_key, col in metric_map.items():
        if col not in d.columns:
            continue
        sub = d[["dataset", "model", col]].copy()
        sub["mean_value"] = pd.to_numeric(sub[col], errors="coerce")
        sub = sub.dropna(subset=["mean_value"]).copy()
        if sub.empty:
            continue
        sub["metric_key"] = metric_key
        ds_rows.extend(sub[["metric_key", "dataset", "model", "mean_value"]].to_dict(orient="records"))

    df_ds = pd.DataFrame(ds_rows)
    if df_ds.empty:
        logger.warning("Metric panels: no usable rows")
        return df_ds, pd.DataFrame()

    # Pooled means across datasets with equal weights.
    agg_rows: List[Dict[str, Any]] = []
    for (metric_key, model), g in df_ds.groupby(["metric_key", "model"]):
        g = g[g["dataset"].astype(str).isin(want_ds)].copy()
        if g.empty:
            continue
        # Equal-weight pool across available datasets for this model/metric.
        k = int(g["dataset"].nunique())
        if k <= 0:
            continue
        pooled = float(g["mean_value"].mean())
        seg = {ds: 0.0 for ds in want_ds}
        for _, r in g.iterrows():
            ds = str(r["dataset"])
            mv = float(r["mean_value"])
            if ds in seg:
                seg[ds] = mv / float(k)
        agg_rows.append(
            {
                "metric_key": str(metric_key),
                "model": str(model),
                "pooled_mean": pooled,
                "n_total": k,
                **{f"segment_{ds}": float(seg.get(ds, 0.0)) for ds in want_ds},
            }
        )

    df_agg = pd.DataFrame(agg_rows)
    return df_ds, df_agg


def plot_ranking_metric_panels_svg(
    df_ds: pd.DataFrame,
    df_agg: pd.DataFrame,
    *,
    model_colors: Dict[str, str],
    out_base: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
    datasets: Optional[List[str]] = None,
) -> None:
    """Create a single 1x6 row of horizontal bar charts with dataset-hatched segments (SVG-only)."""
    if df_ds.empty or df_agg.empty:
        return

    from matplotlib.patches import Patch

    ds_order = ["math", "gpqa", "lsat"]
    if datasets:
        want = {str(d).strip().lower() for d in datasets if str(d).strip()}
        ds_order = [d for d in ds_order if d in want]
    if not ds_order:
        return

    cfgs = [
        ("eff_token_length", r"Token length ($\downarrow$)", False, "int", 1.0),
        ("bt_steps", r"# backtracks ($\downarrow$)", False, "float2", 1.0),
        ("red_frac", r"% redundancies ($\downarrow$)", False, "pct1", 100.0),
        ("pu_avg_correctness", r"First-Order TU ($\uparrow$)", True, "pct1", 100.0),
        ("pu_linearity_r2", r"Second-Order TU Hazard Entropy ($\uparrow$)", True, "pct1", 100.0),
        ("pu_regression_rate", r"Regression rate ($\downarrow$)", False, "pct1", 100.0),
    ]

    hatch_by_ds = {"math": "///", "gpqa": "\\\\", "lsat": "..."}
    ds_label = {"math": "MATH", "gpqa": "GPQA", "lsat": "LSAT"}

    # Fixed model ordering from pooled efficiency (lower is better).
    base = df_agg[df_agg["metric_key"] == "eff_token_length"].copy()
    if base.empty:
        return
    base = base.sort_values("pooled_mean", ascending=True)
    models = base["model"].astype(str).tolist()
    if not models:
        return
    models = [m for m in models if not _is_excluded_model(m)]
    if not models:
        return

    n_models = len(models)
    y = np.arange(n_models)

    def format_value(v: float, kind: str) -> str:
        if kind == "int":
            return f"{int(round(float(v)))}"
        if kind == "float2":
            return f"{float(v):.2f}"
        if kind == "pct1":
            return f"{100.0 * float(v):.1f}%"
        return f"{float(v):.3f}"

    fig_h = max(2.35, 0.18 * n_models + 0.60)
    fig_w = 12.6
    fig, axes = plt.subplots(
        nrows=1,
        ncols=6,
        figsize=(fig_w, fig_h),
        gridspec_kw={"wspace": 0.14},
        sharex=False,
        sharey=False,
    )

    for i, (metric_key, title, _higher_better, fmt_kind, scale) in enumerate(cfgs):
        ax = axes[i]
        sub_agg = df_agg[df_agg["metric_key"] == metric_key].copy()
        if sub_agg.empty:
            ax.axis("off")
            continue
        sub_agg = sub_agg.set_index(sub_agg["model"].astype(str)).reindex(models)

        left = np.zeros(n_models, dtype=float)
        for ds in ds_order:
            seg_col = f"segment_{ds}"
            if seg_col not in sub_agg.columns:
                continue
            vals = pd.to_numeric(sub_agg[seg_col], errors="coerce").fillna(0.0).to_numpy(dtype=float) * float(scale)
            colors = [get_model_color(m, model_colors) for m in models]
            cont = ax.barh(
                y,
                vals,
                left=left,
                color=colors,
                alpha=0.9,
                edgecolor="white",
                linewidth=0.7,
                hatch=hatch_by_ds.get(ds),
            )
            try:
                for p in cont.patches:
                    p.set_rasterized(False)
            except Exception:
                pass
            left = left + vals

        ax.set_yticks(y)
        if i == 0:
            ax.set_yticklabels([_display_model_name_no_provider(m) for m in models])
            ax.tick_params(axis="y", labelsize=7, labelleft=True, left=True)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", left=False, labelleft=False)

        ax.set_ylim(-0.5, float(n_models) - 0.5)
        ax.invert_yaxis()

        ax.set_xlabel("")
        ax.set_xticks([])
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.grid(False)

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
            spine.set_edgecolor("#444444")

        totals_raw = pd.to_numeric(sub_agg["pooled_mean"], errors="coerce").to_numpy(dtype=float)
        totals = totals_raw * float(scale)
        finite = totals[np.isfinite(totals)]
        xmax = float(np.nanmax(finite)) if finite.size else 1.0
        xmin = float(np.nanmin(finite)) if finite.size else 0.0
        span = max(xmax - xmin, 1e-6)
        pad = 0.01 * xmax if xmax > 0 else 0.01
        if metric_key == "pu_avg_correctness" and finite.size:
            lo = max(0.0, xmin - 0.12 * span)
            hi = xmax + 0.30 * span + 3 * pad
            ax.set_xlim(lo, hi)
        else:
            ax.set_xlim(0.0, xmax * 1.12 + 3 * pad)
        for yi, v_raw, v in zip(y, totals_raw, totals):
            if not np.isfinite(v_raw):
                continue
            ax.text(
                float(v) + 2 * pad,
                float(yi),
                format_value(float(v_raw), fmt_kind),
                va="center",
                fontsize=7,
                fontproperties=axis_fp,
            )

        _apply_font(ax, axis_fp=axis_fp)
        ax.set_title(title, fontsize=8, pad=6, fontproperties=axis_fp)

    # Dataset-order legend (hatches).
    try:
        handles = []
        for j, ds in enumerate(ds_order, 1):
            label = f"{j}. {ds_label.get(ds, ds)}"
            handles.append(Patch(facecolor="#BBBBBB", edgecolor="#555555", hatch=hatch_by_ds.get(ds), label=label))
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.985), ncol=len(handles), frameon=False, fontsize=8)
    except Exception:
        pass

    fig.subplots_adjust(left=0.26, right=0.995, bottom=0.08, top=0.90, wspace=0.14)
    _save_fig_svg(fig, out_base, tight=False)


def _scatter_single(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    x_higher_better: bool,
    y_higher_better: bool,
    title: str,
    out_base: str,
    axis_fp: Optional[font_manager.FontProperties],
    title_fp: Optional[font_manager.FontProperties],
) -> None:
    # Same style as scatter_plots.py: dataset markers, shared model colors,
    # whitegrid, outside legend, and LOBF + Spearman annotation.
    if "dataset" not in df.columns:
        df = df.copy()
        df["dataset"] = "global"

    sub = df[["dataset", "model", x_col, y_col]].dropna().copy()
    if sub.empty:
        return

    x = pd.to_numeric(sub[x_col], errors="coerce")
    y = pd.to_numeric(sub[y_col], errors="coerce")
    sub = sub.assign(x=x, y=y).dropna(subset=["x", "y"]).copy()
    if sub.empty:
        return

    # Orient every metric so that larger is better.
    sub["x_good"] = sub["x"] if x_higher_better else (-sub["x"])
    sub["y_good"] = sub["y"] if y_higher_better else (-sub["y"])

    style = {
        "title_size": 15,
        "label_size": 13,
        "tick_size": 11,
        "point_size": 55,
        "edge_lw": 0.35,
    }

    # Keep styling local to this plot so other plots are unaffected.
    rc: Dict[str, Any] = {}
    if axis_fp is not None:
        try:
            rc["font.family"] = axis_fp.get_name()
            rc["font.weight"] = "normal"
            rc["axes.titleweight"] = "normal"
            rc["axes.labelweight"] = "normal"
        except Exception:
            rc = {}

    with matplotlib.rc_context(rc):
        with sns.axes_style("whitegrid"):
            fig, ax = plt.subplots(figsize=(9.0, 6.5))

            # Model colors shared with the dashboard (src/viz/app_db.py); deterministic HSL fallback.
            model_colors = _load_model_colors_from_app_db(
                str(_REPO_ROOT / "src" / "viz" / "app_db.py"),
                logger=logging.getLogger(__name__),
            )

            ds_label = {"math": "MATH", "gpqa": "GPQA", "lsat": "LSAT", "global": "Global"}
            for ds, g in sub.groupby("dataset"):
                mk = _dataset_marker(ds)
                colors = [get_model_color(m, model_colors) for m in g["model"].astype(str).tolist()]
                ax.scatter(
                    g["x_good"].astype(float),
                    g["y_good"].astype(float),
                    s=style["point_size"],
                    c=colors,
                    marker=mk,
                    alpha=0.85,
                    edgecolors="black",
                    linewidths=style["edge_lw"],
                    label=ds_label.get(str(ds).lower(), str(ds)),
                    zorder=3,
                )

            ax.set_xlabel(f"{x_col} (good-direction)", fontsize=style["label_size"])
            ax.set_ylabel(f"{y_col} (good-direction)", fontsize=style["label_size"])
            ax.tick_params(axis="both", labelsize=style["tick_size"])

            _add_lobf(
                ax,
                x=sub["x_good"].to_numpy(dtype=float),
                y=sub["y_good"].to_numpy(dtype=float),
                color="#222222",
                alpha=0.95,
                linestyle="-",
                linewidth=1.1,
                text_xy_axes=(0.03, 0.03),
                axis_fp=axis_fp,
                text_size=10,
                label_prefix="LOBF",
            )

            _apply_axis_fonts(ax, title=title, title_fp=title_fp, axis_fp=axis_fp)
            ax.title.set_fontsize(style["title_size"])

            _legend_outside(ax, axis_fp=axis_fp, title="Dataset")

            # Keep axes geometry identical across all scatter exports;
            # bbox_inches="tight" with outside legends would make output sizes vary.
            fig.subplots_adjust(left=0.12, right=0.78, bottom=0.12, top=0.92)
            _save_fig_svg(fig, out_base, tight=False)


def _pareto_front(points: np.ndarray) -> np.ndarray:
    """Return boolean mask for non-dominated points (maximize all dims)."""
    n = points.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        pi = points[i]
        # Any point j dominates i if pj >= pi in all dims and > in at least one.
        dominates = np.all(points >= pi, axis=1) & np.any(points > pi, axis=1)
        if np.any(dominates):
            keep[i] = False
    return keep


def _plot_pareto_single(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    x_higher_better: bool,
    y_higher_better: bool,
    title: str,
    out_base: str,
    axis_fp: Optional[font_manager.FontProperties],
    title_fp: Optional[font_manager.FontProperties],
    use_rank: bool,
) -> None:
    sub = df[["dataset", "model", x_col, y_col]].dropna().copy()
    if sub.empty:
        return

    if use_rank:
        sub["x_val"] = sub.groupby("dataset")[x_col].rank(method="average", ascending=(not x_higher_better))
        sub["y_val"] = sub.groupby("dataset")[y_col].rank(method="average", ascending=(not y_higher_better))
        # Lower rank is better; convert to good-direction (larger is better).
        sub["x_good"] = -pd.to_numeric(sub["x_val"], errors="coerce")
        sub["y_good"] = -pd.to_numeric(sub["y_val"], errors="coerce")
    else:
        sub["x_good"] = pd.to_numeric(sub[x_col], errors="coerce") if x_higher_better else -pd.to_numeric(sub[x_col], errors="coerce")
        sub["y_good"] = pd.to_numeric(sub[y_col], errors="coerce") if y_higher_better else -pd.to_numeric(sub[y_col], errors="coerce")

    sub = sub.dropna(subset=["x_good", "y_good"]).copy()
    if sub.empty:
        return

    pts = sub[["x_good", "y_good"]].to_numpy(dtype=float)
    mask = _pareto_front(pts)
    sub = sub.copy()
    sub["on_front"] = mask

    model_colors = _load_model_colors_from_app_db(
        str(_REPO_ROOT / "src" / "viz" / "app_db.py"),
        logger=logging.getLogger(__name__),
    )

    # Square figures so three fit side by side.
    fig, ax = plt.subplots(figsize=(6.6, 6.6))

    # Plot all points colored by model; pareto-front ones get a bold ring.
    colors = [get_model_color(str(m), model_colors) for m in sub["model"].astype(str).tolist()]
    ax.scatter(sub["x_good"], sub["y_good"], s=320, c=colors, alpha=0.85,
               edgecolors="black", linewidths=0.6, zorder=3)

    # Bold ring on pareto-front points.
    front = sub[sub["on_front"]]
    if not front.empty:
        ax.scatter(front["x_good"], front["y_good"], s=220, facecolors="none",
                   edgecolors="black", linewidths=2.2, zorder=4)

    # Model name labels with a small offset; bold for frontier points.
    x_range = sub["x_good"].max() - sub["x_good"].min()
    y_range = sub["y_good"].max() - sub["y_good"].min()
    dx = x_range * 0.015
    dy = y_range * 0.025
    x_mid = float(sub["x_good"].mean())
    for _, row in sub.iterrows():
        name = _display_model_name_no_provider(str(row["model"]))
        weight = "bold" if row["on_front"] else "normal"
        right_side = float(row["x_good"]) > x_mid
        ha = "right" if right_side else "left"
        offset_x = -dx if right_side else dx
        ax.text(
            float(row["x_good"]) + offset_x,
            float(row["y_good"]) + dy,
            name,
            fontsize=10,
            weight=weight,
            va="bottom",
            ha=ha,
            zorder=5,
        )

    ax.set_xlabel(f"{x_col} ({'rank' if use_rank else 'raw'}; good-direction)", fontsize=13)
    ax.set_ylabel(f"{y_col} ({'rank' if use_rank else 'raw'}; good-direction)", fontsize=13)
    ax.tick_params(axis="both", labelsize=11)
    if title_fp is not None:
        ax.set_title(title, fontproperties=title_fp)
    else:
        ax.set_title(title)
    _apply_font(ax, axis_fp=axis_fp)
    ax.grid(True, linewidth=0.6, alpha=0.25)
    # Pad axes so labels next to extreme points don't clip.
    xlo, xhi = sub["x_good"].min(), sub["x_good"].max()
    ylo, yhi = sub["y_good"].min(), sub["y_good"].max()
    xpad = (xhi - xlo) * 0.18
    ypad = (yhi - ylo) * 0.12
    ax.set_xlim(xlo - xpad * 0.3, xhi + xpad)
    ax.set_ylim(ylo - ypad * 0.3, yhi + ypad)
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.12, top=0.91)
    _save_fig_svg(fig, out_base, tight=False)


def _spearman_on_intersection(a: pd.DataFrame, b: pd.DataFrame, *, key_col: str, val_col: str) -> Tuple[Optional[float], int]:
    m = a[[key_col, val_col]].merge(b[[key_col, val_col]], on=key_col, how="inner", suffixes=("_a", "_b"))
    m = m.dropna()
    n = int(len(m))
    if n < 3:
        return None, n
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rho, _p = stats.spearmanr(m[f"{val_col}_a"].to_numpy(dtype=float), m[f"{val_col}_b"].to_numpy(dtype=float))
    if rho is None or not np.isfinite(rho):
        return None, n
    return float(rho), n


def compute_pairwise_stability(df: pd.DataFrame, *, group_col: str, key_col: str, value_col: str) -> pd.DataFrame:
    groups = sorted(df[group_col].astype(str).unique().tolist())
    rows: List[Dict[str, Any]] = []
    for a, b in combinations(groups, 2):
        da = df[df[group_col].astype(str) == str(a)][[key_col, value_col]].copy()
        db = df[df[group_col].astype(str) == str(b)][[key_col, value_col]].copy()
        rho, n = _spearman_on_intersection(da, db, key_col=key_col, val_col=value_col)
        rows.append({f"{group_col}_a": str(a), f"{group_col}_b": str(b), "n": int(n), "spearman_rho": rho})
    return pd.DataFrame(rows)


def write_dataset_rank_stability_pairs(
    df_dm: pd.DataFrame,
    *,
    metrics: List[str],
    out_pairs_csv: str,
) -> None:
    rows: List[pd.DataFrame] = []
    for metric in metrics:
        if metric not in df_dm.columns:
            continue
        hb = _metric_higher_better(metric)
        sub = df_dm[["dataset", "model", metric]].copy()
        sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
        sub = sub.dropna(subset=["dataset", "model", metric]).copy()
        if sub.empty:
            continue
        sub["rank_good"] = sub.groupby("dataset")[metric].rank(method="average", ascending=(not hb))
        sub = sub.dropna(subset=["rank_good"]).copy()
        stab = compute_pairwise_stability(sub, group_col="dataset", key_col="model", value_col="rank_good")
        if stab.empty:
            continue
        stab.insert(0, "scope", "across_datasets")
        stab.insert(1, "metric", str(metric))
        rows.append(stab)

    if rows:
        out = pd.concat(rows, ignore_index=True)
        os.makedirs(osp.dirname(out_pairs_csv), exist_ok=True)
        out.to_csv(out_pairs_csv, index=False)


def write_student_rank_stability_pairs(
    db_path: str,
    *,
    datasets: Optional[List[str]],
    models: Optional[List[str]],
    out_pairs_csv: str,
    logger: logging.Logger,
) -> None:
    """Append student stability pairs into the consolidated stability_pairs.csv."""
    if not osp.exists(db_path):
        logger.warning(f"Skipping student stability: missing DB at {db_path}")
        return

    allow_models: Optional[set[str]] = None
    if models:
        allow_models = {canonical_model_name(m) for m in models}

    conn = sqlite3.connect(db_path)
    try:
        where = ""
        params: List[Any] = []
        if datasets:
            placeholders = ",".join(["?"] * len(datasets))
            where = f"WHERE LOWER(dataset) IN ({placeholders})"
            params.extend([str(d).lower() for d in datasets])

        df_bins = pd.read_sql_query(
            f"""
            SELECT LOWER(dataset) AS dataset, teacher_model, student_model, bin_center, mean_correct, hazard_prob
            FROM pu_percentage_bins
            {where}
            """,
            conn,
            params=params,
        )
        df_regs = pd.read_sql_query(
            f"""
            SELECT LOWER(dataset) AS dataset, teacher_model, student_model, regression_percentage
            FROM pu_regression_cache
            {where}
            """,
            conn,
            params=params,
        )
    finally:
        conn.close()

    if df_bins.empty:
        return

    df_bins["model"] = df_bins["teacher_model"].astype(str).map(canonical_model_name)
    df_bins["student"] = df_bins["student_model"].astype(str)
    df_bins["dataset"] = df_bins["dataset"].astype(str)
    df_bins["mean_correct"] = pd.to_numeric(df_bins["mean_correct"], errors="coerce")
    df_bins["hazard_prob"] = pd.to_numeric(df_bins["hazard_prob"], errors="coerce")
    df_bins = df_bins.dropna(subset=["dataset", "student", "model", "bin_center"]).copy()
    df_bins = _filter_excluded_models(df_bins, model_col="model")
    if allow_models is not None:
        df_bins = df_bins[df_bins["model"].astype(str).isin(allow_models)].copy()

    fotu = (
        df_bins.dropna(subset=["mean_correct"])
        .groupby(["dataset", "student", "model"], as_index=False)
        .agg(fotu=("mean_correct", "mean"))
        .copy()
    )

    def sotu_from_group(g: pd.DataFrame) -> float:
        masses = g.sort_values(by="bin_center")["hazard_prob"].fillna(0.0).to_numpy(dtype=float)
        ent = _compute_sotu_entropy_from_mass(masses)
        return float(ent) if ent is not None else float("nan")

    sotu = df_bins.groupby(["dataset", "student", "model"], as_index=False).apply(sotu_from_group)
    sotu = sotu.rename(columns={None: "sotu"})

    df_stm = fotu.merge(sotu[["dataset", "student", "model", "sotu"]], on=["dataset", "student", "model"], how="outer")

    if not df_regs.empty:
        df_regs["model"] = df_regs["teacher_model"].astype(str).map(canonical_model_name)
        df_regs["student"] = df_regs["student_model"].astype(str)
        df_regs["dataset"] = df_regs["dataset"].astype(str)
        df_regs["rr"] = pd.to_numeric(df_regs["regression_percentage"], errors="coerce") / 100.0
        df_regs = df_regs.dropna(subset=["dataset", "student", "model"]).copy()
        df_regs = _filter_excluded_models(df_regs, model_col="model")
        if allow_models is not None:
            df_regs = df_regs[df_regs["model"].astype(str).isin(allow_models)].copy()
        rr = df_regs.groupby(["dataset", "student", "model"], as_index=False).agg(rr=("rr", "mean")).copy()
        df_stm = df_stm.merge(rr, on=["dataset", "student", "model"], how="left")

    df_stm = df_stm.dropna(subset=["dataset", "student", "model"]).copy()
    if df_stm.empty:
        return

    all_rows: List[pd.DataFrame] = []
    for metric, hb in [("fotu", True), ("sotu", True), ("rr", False)]:
        if metric not in df_stm.columns:
            continue
        for ds, g in df_stm.groupby("dataset"):
            sub = g[["dataset", "student", "model", metric]].dropna().copy()
            if sub.empty:
                continue
            sub["rank_good"] = sub.groupby("student")[metric].rank(method="average", ascending=(not hb))
            stab = compute_pairwise_stability(sub, group_col="student", key_col="model", value_col="rank_good")
            if stab.empty:
                continue
            stab.insert(0, "scope", "across_students")
            stab.insert(1, "metric", metric)
            stab.insert(2, "dataset", str(ds))
            all_rows.append(stab)

    if not all_rows:
        return

    out_new = pd.concat(all_rows, ignore_index=True)
    os.makedirs(osp.dirname(out_pairs_csv), exist_ok=True)
    if osp.exists(out_pairs_csv):
        try:
            prev = pd.read_csv(out_pairs_csv)
            out_new = pd.concat([prev, out_new], ignore_index=True)
        except Exception:
            pass
    out_new.to_csv(out_pairs_csv, index=False)


def write_stability_summary_artifacts(
    stability_pairs_path: str,
    *,
    tables_dir: str,
    plots_dir: str,
    axis_fp: Optional[font_manager.FontProperties],
    title_fp: Optional[font_manager.FontProperties],
) -> None:
    if not osp.exists(stability_pairs_path):
        return

    df = pd.read_csv(stability_pairs_path)
    if df.empty:
        return

    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    df["spearman_rho"] = pd.to_numeric(df.get("spearman_rho"), errors="coerce")

    summary: List[Dict[str, Any]] = []

    ds = df[df.get("scope") == "across_datasets"].copy()
    if not ds.empty:
        ds_sum = ds.groupby(["metric"], as_index=False).agg(mean_rho=("spearman_rho", "mean"), n_pairs=("spearman_rho", "count")).copy()
        ds_sum.insert(0, "scope", "across_datasets")
        summary.extend(ds_sum.to_dict(orient="records"))

        mat = ds_sum.set_index("metric")[["mean_rho"]].sort_index()
        fig, ax = plt.subplots(figsize=(5.8, max(2.8, 0.45 * len(mat))))
        sns.heatmap(mat.astype(float), cmap="vlag", center=0.0, vmin=-1.0, vmax=1.0, square=True, linewidths=0.5, annot=True, fmt=".2f", ax=ax)
        ttl = "Rank stability across datasets (Spearman)\nmean rho over dataset-pairs"
        if title_fp is not None:
            ax.set_title(ttl, fontproperties=title_fp)
        else:
            ax.set_title(ttl)
        ax.set_xlabel("")
        ax.set_ylabel("metric")
        _apply_font(ax, axis_fp=axis_fp)
        fig.tight_layout()
        _save_fig_svg(fig, osp.join(plots_dir, "stability__across_datasets__spearman"))

    st = df[df.get("scope") == "across_students"].copy()
    if not st.empty and "dataset" in st.columns:
        st["dataset"] = st["dataset"].astype(str)
        st_sum = st.groupby(["metric", "dataset"], as_index=False).agg(mean_rho=("spearman_rho", "mean"), n_pairs=("spearman_rho", "count")).copy()
        if not st_sum.empty:
            overall = st_sum.groupby(["metric"], as_index=False).agg(mean_rho=("mean_rho", "mean"), n_datasets=("mean_rho", "count")).copy()
            overall.insert(0, "scope", "across_students")
            summary.extend(overall.to_dict(orient="records"))

            mat = st_sum.pivot(index="metric", columns="dataset", values="mean_rho").sort_index()
            fig, ax = plt.subplots(figsize=(max(6.2, 0.9 * len(mat.columns)), max(2.8, 0.45 * len(mat.index))))
            sns.heatmap(mat.astype(float), cmap="vlag", center=0.0, vmin=-1.0, vmax=1.0, square=True, linewidths=0.5, ax=ax)
            ttl = "Rank stability across students (Spearman)\nmean rho within each dataset"
            if title_fp is not None:
                ax.set_title(ttl, fontproperties=title_fp)
            else:
                ax.set_title(ttl)
            ax.set_xlabel("dataset")
            ax.set_ylabel("metric")
            _apply_font(ax, axis_fp=axis_fp)
            for tick in ax.get_xticklabels():
                tick.set_rotation(45)
                tick.set_ha("right")
            fig.tight_layout()
            _save_fig_svg(fig, osp.join(plots_dir, "stability__across_students__spearman"))

    if summary:
        _save_df_csv(pd.DataFrame(summary), osp.join(tables_dir, "stability_summary"))


def _generate_call_graph_artifacts(*, out_dir: str, logger: logging.Logger, render_svg: bool = True) -> None:
    """Best-effort intra-file call graph for this module."""
    src_path = Path(__file__).resolve()
    src = src_path.read_text(encoding="utf-8")
    mod = ast.parse(src)

    defined: set[str] = set()
    for node in mod.body:
        if isinstance(node, ast.FunctionDef):
            defined.add(node.name)

    edges: set[tuple[str, str]] = set()

    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.current: Optional[str] = None

        def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
            prev = self.current
            self.current = node.name
            self.generic_visit(node)
            self.current = prev

        def visit_Call(self, node: ast.Call) -> Any:
            if self.current is None:
                return self.generic_visit(node)
            callee: Optional[str] = None
            if isinstance(node.func, ast.Name):
                callee = node.func.id
            if callee and callee in defined:
                edges.add((self.current, callee))
            return self.generic_visit(node)

    Visitor().visit(mod)

    tables_dir = osp.join(out_dir, "tables")
    plots_dir = osp.join(out_dir, "plots")
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    pd.DataFrame({"function": sorted(defined)}).to_csv(osp.join(tables_dir, "callgraph_nodes.csv"), index=False)
    pd.DataFrame([{"caller": a, "callee": b} for a, b in sorted(edges)]).to_csv(osp.join(tables_dir, "callgraph_edges.csv"), index=False)

    dot = [
        "digraph scoring_suite_unified {",
        "  rankdir=LR;",
        "  node [shape=box, style=rounded, fontsize=10];",
    ]
    for fn in sorted(defined):
        dot.append(f"  \"{fn}\";")
    for a, b in sorted(edges):
        dot.append(f"  \"{a}\" -> \"{b}\";")
    dot.append("}")
    dot_src = "\n".join(dot) + "\n"

    if not render_svg:
        return

    try:
        if subprocess.run(["dot", "-V"], capture_output=True).returncode == 0:
            svg_path = osp.join(plots_dir, "callgraph.svg")
            subprocess.run(["dot", "-Tsvg", "-o", svg_path], input=dot_src.encode("utf-8"), check=True)
            logger.info(f"Rendered call graph SVG: {svg_path}")
        else:
            logger.warning("Graphviz 'dot' not available; wrote CSV only")
    except FileNotFoundError:
        logger.warning("Graphviz 'dot' not found on PATH; wrote CSV only")
    except Exception as e:
        logger.warning(f"Failed to render callgraph SVG: {e}")


_PAPER_SHORT_NAMES: Dict[str, str] = {
    "openai_gpt-oss-120b":                       "gpt-oss-120b",
    "openai_gpt-oss-20b":                        "gpt-oss-20b",
    "deepseek-r1-0528":                          "deep-r1-0528",
    "deepseek-ai_DeepSeek-R1-Distill-Qwen-32B":  "r1-distill",
    "mistralai_Magistral-Small-2509":            "magistral-s",
    "Qwen_Qwen3-8B":                             "qwen3-8b",
    "Qwen_Qwen3-4B":                             "qwen3-4b",
    "Qwen_QwQ-32B":                              "qwq-32b",
    "google_gemma-3-27b-it":                     "gemma-3-27b-it",
    "google_gemma-3-12b-it":                     "gemma-3-12b-it",
    "nvidia_OpenReasoning-Nemotron-32B":          "openreas-32b",
    "moonshotai_kimi-k2-thinking":               "kimi-k2",
}

_STU_SHORT: Dict[str, str] = {
    "meta_llama_llama_3_2_1b":      "Llama-1B",
    "microsoft_phi_3_mini_128k":    "Phi-3-mini",
    "microsoft_phi_3_5_mini":       "Phi-3.5",
    "allenai_olmo_3_7b_instruct":   "OLMo-3-7B",
}

_DS_LABELS: Dict[str, str] = {"math": "MATH", "gpqa": "GPQA", "lsat": "LSAT"}


def _paper_short(model: str) -> str:
    return _PAPER_SHORT_NAMES.get(str(model), str(model))


def _stu_short(student: str) -> str:
    return _STU_SHORT.get(str(student), str(student).split("_")[-1])


def _avg_rank_across_ds(df: pd.DataFrame, metric: str, higher_better: bool) -> pd.Series:
    sub = df[["dataset", "model", metric]].copy()
    sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
    sub = sub.dropna(subset=[metric])
    sub["rank"] = sub.groupby("dataset")[metric].rank(method="average", ascending=(not higher_better))
    return sub.groupby("model")["rank"].mean()


def _final_ordinal(avg_ranks: pd.Series) -> pd.Series:
    return avg_ranks.rank(method="min", ascending=True).astype(int)


def _tex_bold(s: str) -> str:
    return rf"\textbf{{{s}}}"


def _tex_ul(s: str) -> str:
    return rf"\underline{{{s}}}"


def _tex_delta(d: int) -> str:
    if d > 0:
        color, sign = "green!50!black", "+"
    elif d < 0:
        color, sign = "red!60!black", ""
    else:
        color, sign = "black!60", ""
    return rf"{{\tiny\!\textcolor{{{color}}}{{({sign}{d})}}}}"


def _decorate_rank(rank: int) -> str:
    s = str(rank)
    if rank == 1:
        return _tex_bold(s)
    if rank == 2:
        return _tex_ul(s)
    return s


def _decorate_value(fv: str, val: float, best: Optional[float], second: Optional[float]) -> str:
    if best is not None and not np.isnan(val) and abs(val - best) < 1e-9:
        return _tex_bold(fv)
    if second is not None and not np.isnan(val) and abs(val - second) < 1e-9:
        return _tex_ul(fv)
    return fv


def _best_two(series: pd.Series, higher_better: bool) -> Tuple[Optional[float], Optional[float]]:
    vals = series.dropna().sort_values(ascending=not higher_better)
    b1 = float(vals.iloc[0]) if len(vals) > 0 else None
    b2 = float(vals.iloc[1]) if len(vals) > 1 else None
    return b1, b2


def _load_per_student_tu(
    db_path: str,
    datasets: Optional[List[str]],
    paper_models_only: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (df_stm, df_rr) with per-(dataset,student,model) FOTU/SOTU/RR."""
    conn = sqlite3.connect(db_path)
    try:
        where = ""
        params: List[Any] = []
        if datasets:
            placeholders = ",".join(["?"] * len(datasets))
            where = f"WHERE LOWER(dataset) IN ({placeholders})"
            params.extend([str(d).lower() for d in datasets])

        df_bins = pd.read_sql_query(
            f"SELECT LOWER(dataset) AS dataset, teacher_model, student_model, "
            f"bin_center, mean_correct, hazard_prob FROM pu_percentage_bins {where}",
            conn,
            params=params,
        )
        df_regs = pd.read_sql_query(
            f"SELECT LOWER(dataset) AS dataset, teacher_model, student_model, "
            f"regression_percentage FROM pu_regression_cache {where}",
            conn,
            params=params,
        )
    finally:
        conn.close()

    if df_bins.empty:
        return pd.DataFrame(), pd.DataFrame()

    df_bins["model"] = df_bins["teacher_model"].astype(str).map(canonical_model_name)
    df_bins["student"] = df_bins["student_model"].astype(str)
    df_bins = _filter_excluded_models(df_bins, model_col="model")
    if paper_models_only:
        df_bins = df_bins[df_bins["model"].isin(_PAPER_SHORT_NAMES)].copy()

    fotu = (
        df_bins.dropna(subset=["mean_correct"])
        .groupby(["dataset", "student", "model"], as_index=False)
        .agg(fotu=("mean_correct", "mean"))
    )

    sotu_rows: List[Dict] = []
    for (ds, stu, mdl), g in df_bins.groupby(["dataset", "student", "model"]):
        masses = g.sort_values("bin_center")["hazard_prob"].fillna(0.0).to_numpy(dtype=float)
        ent = _compute_sotu_entropy_from_mass(masses)
        sotu_rows.append({"dataset": ds, "student": stu, "model": mdl, "sotu": float(ent) if ent is not None else float("nan")})
    sotu_df = pd.DataFrame(sotu_rows)

    df_stm = fotu.merge(sotu_df, on=["dataset", "student", "model"], how="outer")

    df_rr = pd.DataFrame()
    if not df_regs.empty:
        df_regs["model"] = df_regs["teacher_model"].astype(str).map(canonical_model_name)
        df_regs["student"] = df_regs["student_model"].astype(str)
        df_regs["dataset"] = df_regs["dataset"].astype(str)
        df_regs["rr"] = pd.to_numeric(df_regs["regression_percentage"], errors="coerce") / 100.0
        df_regs = _filter_excluded_models(df_regs, model_col="model")
        if paper_models_only:
            df_regs = df_regs[df_regs["model"].isin(_PAPER_SHORT_NAMES)].copy()
        df_rr = df_regs.groupby(["dataset", "student", "model"], as_index=False).agg(rr=("rr", "mean"))

    return df_stm, df_rr


def build_ranktable_tex(df_dm: pd.DataFrame, logger: logging.Logger) -> str:
    """Table 1: rank-wise comparison with deltas vs accuracy (ranktable.tex proxy)."""
    df = df_dm[df_dm["model"].astype(str).isin(_PAPER_SHORT_NAMES)].copy()
    if df.empty:
        logger.warning("build_ranktable_tex: no paper models in df_dm")
        return ""

    metrics_cfg = [
        ("accuracy",            True,  "accuracy"),
        ("eff_token_length",    False, "eff"),
        ("red_frac",            False, "red"),
        ("bt_steps",            False, "bt"),
        ("pu_avg_correctness",  True,  "fotu"),
        ("pu_linearity_r2",     True,  "sotu"),
    ]

    avg_ranks: Dict[str, pd.Series] = {}
    for col, hb, key in metrics_cfg:
        if col in df.columns:
            avg_ranks[key] = _avg_rank_across_ds(df, col, hb)

    if "accuracy" not in avg_ranks:
        logger.warning("build_ranktable_tex: accuracy column missing")
        return ""

    ordinal: Dict[str, pd.Series] = {k: _final_ordinal(v) for k, v in avg_ranks.items()}
    acc_ord = ordinal["accuracy"]
    acc_vals = df.groupby("model")["accuracy"].mean()
    models_sorted = acc_ord.sort_values().index.tolist()

    lines: List[str] = [
        r"\centering",
        r"\caption{Rank-wise model comparison by metric. Model (Acc) uses mean accuracy integers. "
        r"Metrics show ordinal rank (1=best) with rank change relative to Acc.\ in {\tiny tiny} parentheses. "
        r"Len.: Token Length; Red.: Redundancy; Back.: Backtracking; FOTU: first-order TU; SOTU: hazard-entropy TU. "
        r"Bold denotes \#1 rank; underline denotes \#2 rank. "
        r"See Table~\ref{tab:full_results} in the appendix for raw values.}",
        r"\begin{footnotesize}",
        r"\begin{sc}",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}l r r r r r@{}}",
        r"\toprule",
        r"Model (Acc, \%) & Len. & Red. & Back. & FOTU & SOTU \\",
        r"\midrule",
        "",
    ]

    display_metrics = [("eff", "Len"), ("red", "Red"), ("bt", "Back"), ("fotu", "FOTU"), ("sotu", "SOTU")]
    for m in models_sorted:
        acc_pct = int(round(acc_vals.get(m, 0.0) * 100))
        acc_rank = int(acc_ord.get(m, 0))
        cells = [f"{_paper_short(m)} ({acc_pct})"]
        for key, _ in display_metrics:
            if key not in ordinal or m not in ordinal[key]:
                cells.append("--")
                continue
            mrank = int(ordinal[key].get(m, 0))
            cells.append(f"{_decorate_rank(mrank)} {_tex_delta(acc_rank - mrank)} ")
        lines.append(" & ".join(cells) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{sc}",
        r"\end{footnotesize}",
        "",
    ]
    return "\n".join(lines)


def build_full_results_tex(df_dm: pd.DataFrame, datasets: List[str], logger: logging.Logger) -> str:
    """Table 2: raw-value per-dataset sections (appendix full_results proxy)."""
    df = df_dm[df_dm["model"].astype(str).isin(_PAPER_SHORT_NAMES)].copy()
    if df.empty:
        logger.warning("build_full_results_tex: no paper models in df_dm")
        return ""

    display_cols = [
        ("eff_token_length",    False),
        ("red_frac",            False),
        ("bt_steps",            False),
        ("pu_avg_correctness",  True),
        ("pu_linearity_r2",     True),
        ("pu_regression_rate",  False),
    ]

    def fmt_val(col: str, v: float) -> str:
        if col == "accuracy":
            return str(int(round(v * 100)))
        if col == "eff_token_length":
            return str(int(round(v)))
        if col == "bt_steps":
            return f"{v:.1f}"
        return f"{v * 100:.1f}\\%"

    ds_order = [d for d in ["math", "gpqa", "lsat"] if d in [x.lower() for x in datasets]]
    ncols = 7

    lines: List[str] = [
        r"\centering",
        r"\caption{Model comparison by axis. Model (Acc) uses mean accuracy integers. "
        r"Len.: Token Length; Red.: Redundancy; Back.: Backtracking; "
        r"FOTU: first-order TU; SOTU: second-order TU; Regression Rate: TU regression rate. "
        r"Bold denotes best performance; underline denotes second-best.}",
        r"\label{tab:full_results}",
        r"\begin{footnotesize}",
        r"\begin{sc}",
        r"\setlength{\tabcolsep}{2pt}",
        rf"\begin{{tabular*}}{{\columnwidth}}{{@{{\extracolsep{{\fill}}}}l r r r r r r@{{}}}}",
        r"\toprule",
        r"Model (Acc) & Len. & Red. & Back. & FOTU & SOTU & Regression Rate \\",
        r"\midrule",
    ]

    for ds in ds_order:
        sub = df[df["dataset"].astype(str).str.lower() == ds].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("accuracy", ascending=False)
        lines.append(rf"\multicolumn{{{ncols}}}{{l}}{{\textit{{{_DS_LABELS.get(ds, ds.upper())}}}}}\\ ")

        best_second: Dict[str, Tuple] = {col: _best_two(sub[col], hb) for col, hb in display_cols if col in sub.columns}

        for _, row in sub.iterrows():
            m = str(row["model"])
            acc_int = int(round(float(row.get("accuracy", 0.0)) * 100))
            cells = [f"{_paper_short(m)} ({acc_int})"]
            for col, hb in display_cols:
                v = row.get(col, float("nan"))
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    v = float("nan")
                if np.isnan(v):
                    cells.append("--")
                    continue
                fv = fmt_val(col, v)
                b1, b2 = best_second.get(col, (None, None))
                cells.append(_decorate_value(fv, v, b1, b2))
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")

    if lines and lines[-1] == r"\midrule":
        lines[-1] = r"\bottomrule"

    lines += [r"\end{tabular*}", r"\end{sc}", r"\end{footnotesize}", ""]
    return "\n".join(lines)


def build_dataset_stability_tex(df_dm: pd.DataFrame, logger: logging.Logger) -> str:
    """Table 3: dataset-level rank stability (metric rows, dataset-pair cols, mean col)."""
    metrics_cfg = [
        ("eff_token_length",    False, "Len."),
        ("red_frac",            False, "Red."),
        ("bt_steps",            False, "Back."),
        ("pu_avg_correctness",  True,  "FOTU"),
        ("pu_linearity_r2",     True,  "SOTU"),
        ("pu_regression_rate",  False, "RR"),
        ("accuracy",            True,  "Acc."),
    ]

    ds_all = sorted(df_dm["dataset"].astype(str).str.lower().unique().tolist())
    ds_pairs = list(combinations(ds_all, 2))
    if not ds_pairs:
        return ""

    pair_labels = [f"{_DS_LABELS.get(a, a.upper())}$\\times${_DS_LABELS.get(b, b.upper())}" for a, b in ds_pairs]
    col_spec = "l" + "r" * (len(ds_pairs) + 1)

    lines: List[str] = [
        r"\centering",
        r"\caption{Cross-dataset rank stability (Spearman $\rho$) per metric. "
        r"Each cell is the Spearman rank correlation of teacher model orderings across the two datasets. "
        r"Mean is averaged across dataset pairs.}",
        r"\label{tab:stability_datasets}",
        r"\begin{footnotesize}",
        r"\begin{sc}",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        "Metric & " + " & ".join(pair_labels) + r" & Mean \\",
        r"\midrule",
    ]

    for col, hb, label in metrics_cfg:
        if col not in df_dm.columns:
            continue
        sub = df_dm[["dataset", "model", col]].copy()
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
        sub = sub.dropna(subset=[col])
        sub["rank"] = sub.groupby("dataset")[col].rank(method="average", ascending=(not hb))

        rhos: List[float] = []
        cells = [label]
        for a, b in ds_pairs:
            da = sub[sub["dataset"].astype(str).str.lower() == a][["model", "rank"]]
            db_s = sub[sub["dataset"].astype(str).str.lower() == b][["model", "rank"]]
            rho, n = _spearman_on_intersection(da, db_s, key_col="model", val_col="rank")
            if rho is not None and n >= 3:
                cells.append(f"{rho:.3f}")
                rhos.append(rho)
            else:
                cells.append("--")
        mean_rho = float(np.mean(rhos)) if rhos else float("nan")
        cells.append(_tex_bold(f"{mean_rho:.3f}") if not np.isnan(mean_rho) else "--")
        lines.append(" & ".join(cells) + r" \\")

    # Aggregate (mean across metrics per column)
    lines.append(r"\midrule")
    agg_cells = [r"\textit{Mean}"]
    col_rhos: List[List[float]] = [[] for _ in ds_pairs]
    for col, hb, _ in metrics_cfg:
        if col not in df_dm.columns:
            continue
        sub = df_dm[["dataset", "model", col]].copy()
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
        sub = sub.dropna(subset=[col])
        sub["rank"] = sub.groupby("dataset")[col].rank(method="average", ascending=(not hb))
        for i, (a, b) in enumerate(ds_pairs):
            da = sub[sub["dataset"].astype(str).str.lower() == a][["model", "rank"]]
            db_s = sub[sub["dataset"].astype(str).str.lower() == b][["model", "rank"]]
            rho, n = _spearman_on_intersection(da, db_s, key_col="model", val_col="rank")
            if rho is not None and n >= 3:
                col_rhos[i].append(rho)
    all_flat = [r for rs in col_rhos for r in rs]
    for rs in col_rhos:
        agg_cells.append(f"{np.mean(rs):.3f}" if rs else "--")
    agg_cells.append(_tex_bold(f"{np.mean(all_flat):.3f}") if all_flat else "--")
    lines.append(" & ".join(agg_cells) + r" \\")

    lines += [r"\bottomrule", rf"\end{{tabular}}", r"\end{sc}", r"\end{footnotesize}", ""]
    return "\n".join(lines)


def build_student_stability_tex(
    db_path: str,
    datasets: Optional[List[str]],
    logger: logging.Logger,
    extra_students: Optional[List[str]] = None,
) -> str:
    """Table 4 (and 6): student-level rank stability.

    Rows = TU metrics (FOTU, SOTU, RR).
    Columns = datasets + Mean.
    Each cell = Spearman rho between the two student rankings on that (metric, dataset).
    extra_students: optional additional students (e.g. OLMo).
    """
    if not osp.exists(db_path):
        return ""

    df_stm, df_rr = _load_per_student_tu(db_path, datasets, paper_models_only=True)
    if df_stm.empty:
        return ""

    if not df_rr.empty:
        df_stm = df_stm.merge(df_rr, on=["dataset", "student", "model"], how="left")

    ds_order = [d for d in ["math", "gpqa", "lsat"] if datasets is None or d in [x.lower() for x in datasets]]
    metrics_cfg = [("fotu", True, "FOTU"), ("sotu", True, "SOTU"), ("rr", False, "RR")]

    all_students = sorted(df_stm["student"].unique().tolist())
    if extra_students:
        extra_present = [s for s in extra_students if s in all_students]
        if not extra_present:
            logger.warning(f"build_student_stability_tex: none of {extra_students} found in data — skipping extra students")
    stu_pairs = list(combinations(all_students, 2))
    if not stu_pairs:
        return ""

    pair_labels = [f"{_stu_short(a)} $\\times$ {_stu_short(b)}" for a, b in stu_pairs]
    ds_col_labels = [_DS_LABELS.get(d, d.upper()) for d in ds_order]
    ncols = 2 + len(ds_order) + 1  # metric + pair-label + datasets + mean

    # For each (metric, pair): per-dataset rho
    def cell_rho(metric: str, hb: bool, ds: str, sa: str, sb: str) -> Optional[float]:
        sub = df_stm[df_stm["dataset"].astype(str).str.lower() == ds][["student", "model", metric]].dropna(subset=[metric]).copy()
        if sub.empty:
            return None
        sub["rank"] = sub.groupby("student")[metric].rank(method="average", ascending=(not hb))
        da = sub[sub["student"] == sa][["model", "rank"]]
        db_s = sub[sub["student"] == sb][["model", "rank"]]
        rho, n = _spearman_on_intersection(da, db_s, key_col="model", val_col="rank")
        return rho if (rho is not None and n >= 3) else None

    col_spec = "ll" + "r" * (len(ds_order) + 1)
    lines: List[str] = [
        r"\centering",
        r"\caption{Cross-student rank stability (Spearman $\rho$) for TU metrics per dataset. "
        r"Each cell is the rank correlation of teacher model orderings between the two student models. "
        r"Mean is averaged across datasets.}",
        r"\label{tab:stability_students}",
        r"\begin{footnotesize}",
        r"\begin{sc}",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        "Metric & Pair & " + " & ".join(ds_col_labels) + r" & Mean \\",
        r"\midrule",
    ]

    all_rhos: List[float] = []
    pair_ds_rhos: Dict[Tuple, Dict[str, List[float]]] = {p: {d: [] for d in ds_order} for p in stu_pairs}

    for metric, hb, mlabel in metrics_cfg:
        if metric not in df_stm.columns:
            continue
        first_metric = True
        for pair in stu_pairs:
            sa, sb = pair
            rhos: List[float] = []
            ds_cells: List[str] = []
            for ds in ds_order:
                rho = cell_rho(metric, hb, ds, sa, sb)
                if rho is not None:
                    ds_cells.append(f"{rho:.3f}")
                    rhos.append(rho)
                    all_rhos.append(rho)
                    pair_ds_rhos[pair][ds].append(rho)
                else:
                    ds_cells.append("--")
            if not rhos:
                continue  # Skip pairs with no valid rho.
            mean_rho = float(np.mean(rhos))
            cells = [mlabel if first_metric else "", f"{_stu_short(sa)}$\\times${_stu_short(sb)}"]
            cells.extend(ds_cells)
            cells.append(_tex_bold(f"{mean_rho:.3f}"))
            lines.append(" & ".join(cells) + r" \\")
            first_metric = False
        lines.append(r"\midrule")

    # Aggregate row
    if lines and lines[-1] == r"\midrule":
        lines.pop()
    lines.append(r"\midrule")
    agg_cells = [r"\textit{Mean}", ""]
    for ds in ds_order:
        ds_rhos = [r for p in stu_pairs for r in pair_ds_rhos[p][ds]]
        agg_cells.append(f"{np.mean(ds_rhos):.3f}" if ds_rhos else "--")
    grand = float(np.mean(all_rhos)) if all_rhos else float("nan")
    agg_cells.append(_tex_bold(f"{grand:.3f}") if not np.isnan(grand) else "--")
    lines.append(" & ".join(agg_cells) + r" \\")

    lines += [r"\bottomrule", rf"\end{{tabular}}", r"\end{sc}", r"\end{footnotesize}", ""]
    return "\n".join(lines)


def build_per_student_fotu_tex(
    db_path: str,
    datasets: Optional[List[str]],
    logger: logging.Logger,
) -> str:
    """Table 5: dataset-level multirow with per-student FOTU columns (Llama, Phi) + pooled SOTU + pooled RR."""
    if not osp.exists(db_path):
        return ""

    df_stm, df_rr = _load_per_student_tu(db_path, datasets, paper_models_only=True)
    if df_stm.empty:
        return ""

    target_students = ["meta_llama_llama_3_2_1b", "microsoft_phi_3_mini_128k"]
    present_students = [s for s in target_students if s in df_stm["student"].unique()]

    # Pivot FOTU per student
    fotu_wide = (
        df_stm[df_stm["student"].isin(present_students)]
        .dropna(subset=["fotu"])
        .pivot_table(index=["dataset", "model"], columns="student", values="fotu")
        .reset_index()
    )
    fotu_wide.columns.name = None

    # Pooled SOTU and RR (mean across students)
    pooled_sotu = df_stm.groupby(["dataset", "model"])["sotu"].mean().reset_index().rename(columns={"sotu": "sotu_pooled"})
    merged = fotu_wide.merge(pooled_sotu, on=["dataset", "model"], how="left")
    if not df_rr.empty:
        pooled_rr = df_rr.groupby(["dataset", "model"])["rr"].mean().reset_index().rename(columns={"rr": "rr_pooled"})
        merged = merged.merge(pooled_rr, on=["dataset", "model"], how="left")
    else:
        merged["rr_pooled"] = float("nan")

    ds_order = [d for d in ["math", "gpqa", "lsat"] if datasets is None or d in [x.lower() for x in datasets]]
    stu_col_labels = {s: f"FOTU ({_stu_short(s)})" for s in present_students}
    ncols = 1 + len(present_students) + 2

    lines: List[str] = [
        r"\centering",
        r"\caption{Per-student FOTU by dataset and teacher model. "
        r"FOTU columns show the mean correctness-uplift AUC for each student. "
        r"SOTU and RR are pooled (averaged) across students. "
        r"Bold denotes best; underline denotes second-best within each dataset section.}",
        r"\label{tab:per_student_fotu}",
        r"\begin{footnotesize}",
        r"\begin{sc}",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\begin{{tabular}}{{{('l' + 'r' * (len(present_students) + 2))}}}",
        r"\toprule",
        "Model & " + " & ".join(stu_col_labels.get(s, s) for s in present_students) + r" & SOTU & RR \\",
        r"\midrule",
    ]

    for ds in ds_order:
        sub = merged[merged["dataset"].astype(str).str.lower() == ds].copy()
        if sub.empty:
            continue

        # Sort by mean FOTU across students
        fotu_cols = [s for s in present_students if s in sub.columns]
        sub["_fotu_mean"] = sub[fotu_cols].mean(axis=1)
        sub = sub.sort_values("_fotu_mean", ascending=False).drop(columns=["_fotu_mean"])

        lines.append(rf"\multicolumn{{{ncols}}}{{l}}{{\textit{{{_DS_LABELS.get(ds, ds.upper())}}}}}\\ ")

        bs: Dict[str, Tuple] = {}
        for col, hb in [(s, True) for s in fotu_cols] + [("sotu_pooled", True), ("rr_pooled", False)]:
            if col in sub.columns:
                bs[col] = _best_two(sub[col], hb)

        for _, row in sub.iterrows():
            m = str(row["model"])
            cells = [_paper_short(m)]
            for col in fotu_cols:
                v = row.get(col, float("nan"))
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    v = float("nan")
                if np.isnan(v):
                    cells.append("--")
                else:
                    cells.append(_decorate_value(f"{v*100:.1f}\\%", v, *bs.get(col, (None, None))))
            for col in ["sotu_pooled", "rr_pooled"]:
                v = row.get(col, float("nan"))
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    v = float("nan")
                if np.isnan(v):
                    cells.append("--")
                else:
                    cells.append(_decorate_value(f"{v*100:.1f}\\%", v, *bs.get(col, (None, None))))
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")

    if lines and lines[-1] == r"\midrule":
        lines[-1] = r"\bottomrule"

    lines += [r"\end{tabular}", r"\end{sc}", r"\end{footnotesize}", ""]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified scoring suite (DB-first; emits SVG plots + CSV tables)")
    p.add_argument("--db_path", type=str, default="outputs/traces.db", help="SQLite DB path")
    p.add_argument("--outputs_dir", type=str, default="outputs", help="Base outputs directory (for reward_model_analysis pickles)")
    p.add_argument("--out_dir", type=str, default="outputs/scores", help="Artifact output directory")
    p.add_argument(
        "--metrics_source",
        type=str,
        default="dashboard",
        choices=["dashboard", "traces", "dashboard_csv"],
        help=(
            "Which per-(dataset,model) metric semantics to use. "
            "'dashboard' calls TraceDB.get_leaderboard_rows(); "
            "'traces' recomputes from raw tables; "
            "'dashboard_csv' loads an existing per_dataset_model_aggregates__dashboard_leaderboard.csv (non-mutating, repeatable)."
        ),
    )
    p.add_argument(
        "--dashboard_csv_path",
        type=str,
        default=None,
        help="Path to an existing per_dataset_model_aggregates__dashboard_leaderboard.csv (required with --metrics_source=dashboard_csv).",
    )
    p.add_argument("--datasets", type=str, default="math,gpqa,lsat", help="Comma-separated dataset filter. Default excludes connections and barexam_qa (holdouts).")
    p.add_argument("--models", type=str, default=None, help="Optional comma-separated model filter (canonical names).")
    p.add_argument(
        "--no_model_filter",
        action="store_true",
        help="Do not apply the built-in ranking model filter; use all models (or --models if provided).",
    )

    p.add_argument(
        "--no_reward_model",
        action="store_true",
        help="Skip reward_model_analysis ingestion (RM means will be omitted from scatter metrics).",
    )
    p.add_argument("--max_rm_files", type=int, default=None, help="Optional cap on RM pickle files loaded (debug)")
    p.add_argument(
        "--rm_cols",
        type=str,
        default=None,
        help=(
            "Optional comma-separated list of rm::<name> columns to average. "
            "If omitted, averages across all available rm::* columns found in the RM pickles."
        ),
    )

    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ranking", help="Build ranking tables + bar plots")
    sub.add_parser("pareto", help="Build pareto plots")
    sub.add_parser("scatter", help="Build scatter plots")
    sub.add_parser("stability", help="Build stability artifacts")
    sub.add_parser("callgraph", help="Emit a call graph for this script")
    sub.add_parser("paper_tables", help="Generate LaTeX tables for the paper (ranktable, full_results, stability, per-student FOTU)")
    sub.add_parser("all", help="Run ranking + pareto + scatter + stability + paper_tables")

    return p.parse_args()


def build_ranking_table_from_dashboard_csv(
    csv_path: str,
    *,
    logger: logging.Logger,
    datasets: Optional[List[str]] = None,
    models: Optional[List[str]] = None,
    apply_model_filter: bool = True,
) -> pd.DataFrame:
    """Load per-(dataset, model) metrics from an existing aggregates CSV without recomputing anything.

    Expected columns in the CSV (from make_ranking_plots.py artifacts):
      dataset, model, accuracy, eff_token_length, red_frac, bt_steps,
      pu_avg_correctness, pu_linearity_r2, pu_regression_rate
    where pu_regression_rate is RR%.
    """
    if not osp.exists(csv_path):
        raise FileNotFoundError(f"dashboard_csv_path not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        return df

    # Normalize schema to match the traces-based builder.
    df = df.copy()
    df["dataset"] = df["dataset"].astype(str).str.strip().str.lower()
    df["model"] = df["model"].astype(str).map(canonical_model_name)

    # Ensure required columns exist.
    required = [
        "accuracy",
        "eff_token_length",
        "red_frac",
        "bt_steps",
        "pu_avg_correctness",
        "pu_linearity_r2",
        "pu_regression_rate",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dashboard CSV missing columns: {missing}. Have: {list(df.columns)}")

    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # In this CSV, pu_regression_rate is RR%.
    df["pu_regression_percentage"] = df["pu_regression_rate"]
    df["pu_regression_rate_pct"] = df["pu_regression_percentage"]
    df["pu_regression_rate"] = df["pu_regression_percentage"] / 100.0
    _validate_regression_rate_fraction(df["pu_regression_rate"], context="build_ranking_table_from_dashboard_csv")

    # Fields of the traces-based schema that this CSV does not have.
    df["n_traces"] = None
    df["bt_detected_rate"] = np.nan

    if datasets:
        want = {str(d).strip().lower() for d in datasets if str(d).strip()}
        df = df[df["dataset"].astype(str).isin(want)].copy()

    if models:
        allow = {canonical_model_name(str(m)) for m in models if str(m).strip()}
        if allow:
            df = df[df["model"].astype(str).isin(allow)].copy()

    if apply_model_filter:
        df = _filter_excluded_models(df, model_col="model")

    keep_cols = [
        "dataset",
        "model",
        "n_traces",
        "accuracy",
        "eff_token_length",
        "red_frac",
        "bt_steps",
        "bt_detected_rate",
        "pu_avg_correctness",
        "pu_linearity_r2",
        "pu_regression_rate",
        "pu_regression_percentage",
        "pu_regression_rate_pct",
    ]
    df = df[[c for c in keep_cols if c in df.columns]].copy()
    df = df.drop_duplicates(["dataset", "model"], keep="first")
    logger.info(f"Loaded dashboard CSV metrics: rows={len(df)} path={csv_path}")
    return df


def build_ranking_table_from_dashboard_leaderboard(
    db_path: str,
    *,
    logger: logging.Logger,
    bt_metric: str = "steps",
    datasets: Optional[List[str]] = None,
    models: Optional[List[str]] = None,
    apply_model_filter: bool = True,
) -> pd.DataFrame:
    """Build per-(dataset, model) table using dashboard cache semantics.

    Uses the same cache tables as make_ranking_plots.py. Normalized output schema matches the traces-based builder:
      dataset, model, n_traces, accuracy, eff_token_length, red_frac, bt_steps, bt_detected_rate,
      pu_avg_correctness, pu_linearity_r2, pu_regression_percentage, pu_regression_rate, pu_regression_rate_pct
    """
    try:
        from src.viz.db_backend import TraceDB
    except Exception as e:
        raise RuntimeError(f"Failed importing dashboard DB backend (TraceDB): {e}")

    db = TraceDB(Path(db_path))
    rows = db.get_leaderboard_rows()
    if not rows:
        return pd.DataFrame(
            columns=[
                "dataset",
                "model",
                "n_traces",
                "accuracy",
                "eff_token_length",
                "red_frac",
                "bt_steps",
                "bt_detected_rate",
                "pu_avg_correctness",
                "pu_linearity_r2",
                "pu_regression_percentage",
                "pu_regression_rate",
                "pu_regression_rate_pct",
            ]
        )

    by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        ds = str(r.get("dataset") or "").strip().lower()
        if not ds:
            continue
        by_ds.setdefault(ds, []).append(r)

    out_rows: List[Dict[str, Any]] = []
    for ds, ds_rows in by_ds.items():
        seen: set = set()
        for r in ds_rows:
            m_raw = str(r.get("model") or "").strip()
            m = canonical_model_name(m_raw)
            if not m:
                continue
            key = (ds, m)
            if key in seen:
                continue
            seen.add(key)

            acc = r.get("accuracy")

            eff = r.get("avg_tokens")
            if eff is None:
                eff = r.get("wl_eff_token_length")

            red = r.get("avg_redundancy")
            if red is None:
                red = r.get("wl_red_frac_0_8")

            # Backtracking metric
            bt_val = None
            if bt_metric == "rate":
                bt_val = r.get("backtracking_detected_rate")
            else:
                steps_all = r.get("wl_bt_steps_all")
                if steps_all is not None:
                    bt_val = steps_all
                else:
                    rate = r.get("backtracking_detected_rate")
                    steps_det = r.get("bt_avg_steps_detected")
                    if rate is not None and steps_det is not None:
                        try:
                            bt_val = float(rate) * float(steps_det)
                        except Exception:
                            bt_val = None
                    if bt_val is None:
                        bt_val = steps_det

            bt_rate = r.get("backtracking_detected_rate")

            # TU submetrics (cache-backed)
            pu_acc = r.get("pu_mean_accuracy")
            pu_lin_r2 = r.get("pu_r2")
            pu_reg_pct = r.get("pu_regression_percentage")

            out_rows.append(
                {
                    "dataset": ds,
                    "model": m,
                    "n_traces": None,
                    "accuracy": _safe_float(acc),
                    "eff_token_length": _safe_float(eff),
                    "red_frac": _safe_float(red),
                    "bt_steps": _safe_float(bt_val),
                    "bt_detected_rate": _safe_float(bt_rate),
                    "pu_avg_correctness": _safe_float(pu_acc),
                    "pu_linearity_r2": _safe_float(pu_lin_r2),
                    "pu_regression_percentage": _safe_float(pu_reg_pct),
                }
            )

    df = pd.DataFrame(out_rows)
    if df.empty:
        return df

    if datasets:
        want = {str(d).strip().lower() for d in datasets if str(d).strip()}
        df = df[df["dataset"].astype(str).str.lower().isin(want)].copy()

    if models:
        allow: set = set()
        for m in models:
            if not str(m).strip():
                continue
            allow.add(str(m).strip())
            allow.add(canonical_model_name(str(m)))
        if allow:
            df = df[df["model"].astype(str).isin(allow)].copy()

    if apply_model_filter:
        df = _filter_excluded_models(df, model_col="model")

    df["pu_regression_rate_pct"] = pd.to_numeric(df["pu_regression_percentage"], errors="coerce")
    df["pu_regression_rate"] = pd.to_numeric(df["pu_regression_percentage"], errors="coerce") / 100.0
    _validate_regression_rate_fraction(df["pu_regression_rate"], context="build_ranking_table_from_dashboard_leaderboard")

    logger.info(f"Built ranking table from dashboard leaderboard: rows={len(df)}")
    return df


def main() -> None:
    logger = _setup_logger()
    logger.info(f"Starting {__name__}: timestamp={datetime.now().isoformat()}, user={os.getenv('USER')}, cuda=False")

    args = parse_args()
    out_dir = str(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    if args.cmd == "callgraph":
        _generate_call_graph_artifacts(out_dir=out_dir, logger=logger, render_svg=True)
        logger.info(f"Done. Artifacts written under {out_dir}")
        return

    datasets = _parse_csv_list(args.datasets, lower=True)
    models = _parse_csv_list(args.models, lower=False)
    apply_model_filter = not bool(args.no_model_filter)

    title_fp, axis_fp = _load_fonts(logger)

    ms = str(args.metrics_source).strip().lower()
    if ms == "dashboard_csv":
        if not args.dashboard_csv_path:
            raise SystemExit("--metrics_source=dashboard_csv needs --dashboard_csv_path")
        df_dm = build_ranking_table_from_dashboard_csv(
            str(args.dashboard_csv_path),
            logger=logger,
            datasets=datasets,
            models=models,
            apply_model_filter=apply_model_filter,
        )
    elif ms == "dashboard":
        df_dm = build_ranking_table_from_dashboard_leaderboard(
            args.db_path,
            logger=logger,
            bt_metric="steps",
            datasets=datasets,
            models=models,
            apply_model_filter=apply_model_filter,
        )
    else:
        df_dm = build_ranking_table_from_db_aggregates(
            args.db_path,
            logger=logger,
            datasets=datasets,
            models=models,
            apply_model_filter=apply_model_filter,
        )

    # Optional: add reward-model aggregates (same computation as src/scripts/scatter_plots.py).
    if args.cmd in {"scatter", "all"} and (not bool(args.no_reward_model)):
        try:
            df_rm_trace = _load_rm_per_trace(str(args.outputs_dir), logger=logger, max_files=args.max_rm_files)
            df_trace_correct = _load_trace_correctness_from_db(str(args.db_path), logger=logger)

            rm_cols_all = [c for c in df_rm_trace.columns if str(c).startswith("rm::")]
            if args.rm_cols:
                rm_cols = [c.strip() for c in str(args.rm_cols).split(",") if c.strip()]
            else:
                rm_cols = rm_cols_all
            if not rm_cols:
                raise RuntimeError("No rm::* columns found in reward_model_analysis pickles")

            df_rm_uncond, df_rm_correct = _build_rm_aggregates(df_rm_trace, df_trace_correct, logger=logger, rm_cols=rm_cols)
            df_dm = df_dm.merge(df_rm_uncond, on=["dataset", "model"], how="left")
            df_dm = df_dm.merge(df_rm_correct, on=["dataset", "model"], how="left")

            # rm_mean_all12_correct: RM mean restricted to problems that every model in the DB
            # answered correctly.
            try:
                _n_models_per_qi = df_trace_correct.groupby(["dataset", "index"])["model_raw"].nunique().rename("total")
                _crct_per_qi = df_trace_correct[df_trace_correct["trace_correct"]].groupby(["dataset", "index"])["model_raw"].nunique().rename("correct")
                _qi = pd.concat([_n_models_per_qi, _crct_per_qi], axis=1).fillna(0)
                _all12 = _qi[_qi["correct"] == _qi["total"]].reset_index()[["dataset", "index"]]
                _all12["_keep"] = True
                _df_rm_a12 = df_rm_trace.merge(_all12, on=["dataset", "index"], how="inner")
                _df_rm_a12["model"] = _df_rm_a12["model_raw"].map(canonical_model_name)
                _df_rm_a12["rm_mean_2"] = _df_rm_a12[[c for c in rm_cols if c in _df_rm_a12.columns]].mean(axis=1, skipna=True)
                df_rm_a12_agg = _df_rm_a12.groupby(["dataset", "model"], as_index=False)["rm_mean_2"].mean().rename(columns={"rm_mean_2": "rm_mean_all12_correct"})
                df_dm = df_dm.merge(df_rm_a12_agg, on=["dataset", "model"], how="left")
                logger.info(f"Computed rm_mean_all12_correct: {len(df_rm_a12_agg)} rows")
            except Exception as _e:
                logger.warning(f"Could not compute rm_mean_all12_correct: {_e}")

            logger.info("Merged reward-model aggregates into dataset-model table")
        except Exception as e:
            logger.warning(f"Skipping reward-model aggregates (failed to load/compute): {e}")

    _save_df_csv(df_dm, osp.join(out_dir, "tables", "dataset_model_metrics"))

    def run_ranking() -> None:
        df_ranked, df_avg_pts = compute_rank_tables(df_dm, logger=logger)
        _save_df_csv(df_ranked, osp.join(out_dir, "tables", "rank_points__per_dataset"))
        _save_df_csv(df_avg_pts, osp.join(out_dir, "tables", "rank_points__avg_across_datasets"))

        df_raw_avg = df_dm.groupby("model", as_index=False).agg(
            accuracy=("accuracy", "mean"),
            eff=("eff_token_length", "mean"),
            red=("red_frac", "mean"),
            bt=("bt_steps", "mean"),
            fotu=("pu_avg_correctness", "mean"),
            sotu=("pu_linearity_r2", "mean"),
            rr=("pu_regression_rate", "mean"),
        )
        # Keep RR bar units stable: show percent regardless of underlying representation.
        rr_vals = pd.to_numeric(df_raw_avg["rr"], errors="coerce")
        df_raw_avg["rr_pct"] = np.where(rr_vals <= 1.5, rr_vals * 100.0, rr_vals)
        _save_df_csv(df_raw_avg, osp.join(out_dir, "tables", "raw_means__avg_across_datasets"))

        plots_dir = osp.join(out_dir, "plots", "ranking")
        os.makedirs(plots_dir, exist_ok=True)

        plot_metric_rank_bars(
            df_raw_avg,
            value_col="eff",
            higher_better=False,
            title="Efficiency (raw mean across datasets)",
            x_label="Tokens (mean; lower is better)",
            out_base=osp.join(plots_dir, "rank_bars__eff"),
            axis_fp=axis_fp,
            title_fp=title_fp,
        )
        plot_metric_rank_bars(
            df_raw_avg,
            value_col="red",
            higher_better=False,
            title="Redundancy (raw mean across datasets)",
            x_label="Redundancy (mean; lower is better)",
            out_base=osp.join(plots_dir, "rank_bars__red"),
            axis_fp=axis_fp,
            title_fp=title_fp,
        )
        plot_metric_rank_bars(
            df_raw_avg,
            value_col="bt",
            higher_better=False,
            title="Backtracking steps (raw mean across datasets)",
            x_label="Steps (mean; lower is better)",
            out_base=osp.join(plots_dir, "rank_bars__bt"),
            axis_fp=axis_fp,
            title_fp=title_fp,
        )
        plot_metric_rank_bars(
            df_raw_avg,
            value_col="fotu",
            higher_better=True,
            title="FOTU (raw mean across datasets)",
            x_label="FOTU (mean)",
            out_base=osp.join(plots_dir, "rank_bars__fotu"),
            axis_fp=axis_fp,
            title_fp=title_fp,
        )
        plot_metric_rank_bars(
            df_raw_avg,
            value_col="sotu",
            higher_better=True,
            title="SOTU (raw mean across datasets)",
            x_label="SOTU (mean)",
            out_base=osp.join(plots_dir, "rank_bars__sotu"),
            axis_fp=axis_fp,
            title_fp=title_fp,
        )
        plot_metric_rank_bars(
            df_raw_avg,
            value_col="rr_pct",
            higher_better=False,
            title="Regression rate (raw mean across datasets)",
            x_label="RR% (mean; lower is better)",
            out_base=osp.join(plots_dir, "rank_bars__rr"),
            axis_fp=axis_fp,
            title_fp=title_fp,
        )

        # Aggregated ranking: accuracy weight 0.
        weights = {"accuracy": 0.0, "tu": 1.0, "efficiency": 1.0, "redundancy": 1.0, "backtracking": 1.0}
        tu_sub = {"pu_avg_correctness": 2.0, "pu_linearity_r2": 1.0, "pu_regression_rate": 1.0}
        _df_agg, df_agg_avg = compute_aggregated_ranking(df_dm, weights=weights, tu_subweights=tu_sub)
        _save_df_csv(df_agg_avg, osp.join(out_dir, "tables", "agg_ranking__avg_across_datasets"))
        plot_aggregated_ranking_stacked(df_agg_avg, out_base=osp.join(plots_dir, "agg_ranking__stacked"), axis_fp=axis_fp, title_fp=title_fp)

        # Six-panel metric bars (SVG).
        try:
            model_colors = _load_model_colors_from_app_db(
                str(_REPO_ROOT / "src" / "viz" / "app_db.py"),
                logger=logger,
            )
            df_pan_ds, df_pan_agg = _build_metric_panel_tables_from_df_dm(df_dm=df_dm, logger=logger, datasets=datasets)
            if not df_pan_ds.empty:
                _save_df_csv(df_pan_ds, osp.join(out_dir, "tables", "ranking_metric_panels__per_dataset"))
            if not df_pan_agg.empty:
                _save_df_csv(df_pan_agg, osp.join(out_dir, "tables", "ranking_metric_panels__pooled"))
            plot_ranking_metric_panels_svg(
                df_pan_ds,
                df_pan_agg,
                model_colors=model_colors,
                out_base=osp.join(plots_dir, "metric_panels__ranking_6panel"),
                title_fp=title_fp,
                axis_fp=axis_fp,
                datasets=datasets,
            )
        except Exception as e:
            logger.warning(f"Skipping ranking metric panels (failed): {e}")

    def run_scatter() -> None:
        metrics = [
            "accuracy",
            "eff_token_length",
            "red_frac",
            "bt_steps",
            "pu_avg_correctness",
            "pu_linearity_r2",
            "pu_regression_rate",
            "content_combo",
        ]
        if "rm_mean_all12_correct" in df_dm.columns:
            metrics.append("rm_mean_all12_correct")
        pairs = sorted(list(combinations(metrics, 2)))

        # Per-dataset.
        for ds, g in df_dm.groupby("dataset"):
            gd = g.groupby("model", as_index=False).mean(numeric_only=True)
            gd = _add_tu_combo(gd)
            gd = _add_content_combo(gd)
            gd["dataset"] = str(ds)
            for a, b in pairs:
                if a not in gd.columns or b not in gd.columns:
                    continue
                x_name, y_name = _order_pair_for_scatter(a, b)
                _scatter_single(
                    gd,
                    x_col=x_name,
                    y_col=y_name,
                    x_higher_better=_metric_higher_better(x_name),
                    y_higher_better=_metric_higher_better(y_name),
                    title=f"{ds}: {x_name} vs {y_name} (good-direction)",
                    out_base=osp.join(out_dir, "plots", "scatter", "by_dataset", str(ds), f"scatter__{x_name}__vs__{y_name}"),
                    axis_fp=axis_fp,
                    title_fp=title_fp,
                )

        # Pooled: all datasets on the same plot (per-(dataset, model) points; no averaging across datasets).
        gp = df_dm.groupby(["dataset", "model"], as_index=False).mean(numeric_only=True)
        gp = _add_tu_combo(gp)
        gp = _add_content_combo(gp)

        # Pooled plots with FOTU on the x-axis,
        # independent of the axis-ordering rules used for the full sweep.
        for y_col, short in [
            ("accuracy", "accuracy"),
            ("pu_linearity_r2", "sotu"),
        ]:
            if "pu_avg_correctness" in gp.columns and y_col in gp.columns:
                _scatter_single(
                    gp,
                    x_col="pu_avg_correctness",
                    y_col=y_col,
                    x_higher_better=_metric_higher_better("pu_avg_correctness"),
                    y_higher_better=_metric_higher_better(y_col),
                    title=f"All datasets: pu_avg_correctness vs {y_col} (good-direction)",
                    out_base=osp.join(out_dir, "plots", "scatter", "all_datasets", "key", f"scatter__fotu__vs__{short}"),
                    axis_fp=axis_fp,
                    title_fp=title_fp,
                )

        if "pu_avg_correctness" in gp.columns and "rm_mean_all12_correct" in gp.columns:
            _scatter_single(
                gp,
                x_col="pu_avg_correctness",
                y_col="rm_mean_all12_correct",
                x_higher_better=_metric_higher_better("pu_avg_correctness"),
                y_higher_better=_metric_higher_better("rm_mean_all12_correct"),
                title="All datasets: pu_avg_correctness vs rm_mean_all12_correct (good-direction)",
                out_base=osp.join(out_dir, "plots", "scatter", "all_datasets", "key", "scatter__fotu__vs__rm_all12_correct"),
                axis_fp=axis_fp,
                title_fp=title_fp,
            )

        # Dedicated sweep: every metric vs RM mean (all-12-correct subset).
        rm_cols = [c for c in ["rm_mean_all12_correct"] if c in gp.columns]
        if rm_cols:
            for rm_col in rm_cols:
                for m in metrics:
                    if m == rm_col:
                        continue
                    if m not in gp.columns:
                        continue
                    x_name, y_name = _order_pair_for_scatter(m, rm_col)
                    _scatter_single(
                        gp,
                        x_col=x_name,
                        y_col=y_name,
                        x_higher_better=_metric_higher_better(x_name),
                        y_higher_better=_metric_higher_better(y_name),
                        title=f"All datasets: {x_name} vs {y_name} (good-direction)",
                        out_base=osp.join(out_dir, "plots", "scatter", "all_datasets", "vs_reward_model", f"scatter__{x_name}__vs__{y_name}"),
                        axis_fp=axis_fp,
                        title_fp=title_fp,
                    )

        for a, b in pairs:
            if a not in gp.columns or b not in gp.columns:
                continue
            x_name, y_name = _order_pair_for_scatter(a, b)
            _scatter_single(
                gp,
                x_col=x_name,
                y_col=y_name,
                x_higher_better=_metric_higher_better(x_name),
                y_higher_better=_metric_higher_better(y_name),
                title=f"All datasets: {x_name} vs {y_name} (good-direction)",
                out_base=osp.join(out_dir, "plots", "scatter", "all_datasets", f"scatter__{x_name}__vs__{y_name}"),
                axis_fp=axis_fp,
                title_fp=title_fp,
            )

        # Global (mean across datasets per model).
        gm = df_dm.groupby("model", as_index=False).mean(numeric_only=True)
        gm = _add_tu_combo(gm)
        gm = _add_content_combo(gm)
        gm["dataset"] = "global"
        for a, b in pairs:
            if a not in gm.columns or b not in gm.columns:
                continue
            x_name, y_name = _order_pair_for_scatter(a, b)
            _scatter_single(
                gm,
                x_col=x_name,
                y_col=y_name,
                x_higher_better=_metric_higher_better(x_name),
                y_higher_better=_metric_higher_better(y_name),
                title=f"Global mean: {x_name} vs {y_name} (good-direction)",
                out_base=osp.join(out_dir, "plots", "scatter", "global", f"scatter__{x_name}__vs__{y_name}"),
                axis_fp=axis_fp,
                title_fp=title_fp,
            )

    def run_pareto() -> None:
        metrics = [
            "accuracy",
            "eff_token_length",
            "red_frac",
            "bt_steps",
            "pu_avg_correctness",
            "pu_linearity_r2",
            "pu_regression_rate",
            "tu_combo",
            "content_combo",
        ]
        pairs = sorted(list(combinations(metrics, 2)))

        for ds, g in df_dm.groupby("dataset"):
            gd = g.groupby("model", as_index=False).mean(numeric_only=True)
            gd = _add_tu_combo(gd)
            gd = _add_content_combo(gd)
            gd["dataset"] = str(ds)
            for a, b in pairs:
                if a not in gd.columns or b not in gd.columns:
                    continue
                _plot_pareto_single(
                    gd,
                    x_col=a,
                    y_col=b,
                    x_higher_better=_metric_higher_better(a),
                    y_higher_better=_metric_higher_better(b),
                    title=f"{ds}: Pareto ({a}, {b}) raw",
                    out_base=osp.join(out_dir, "plots", "pareto", "by_dataset", str(ds), "raw", f"pareto__{a}__vs__{b}"),
                    axis_fp=axis_fp,
                    title_fp=title_fp,
                    use_rank=False,
                )
                _plot_pareto_single(
                    gd,
                    x_col=a,
                    y_col=b,
                    x_higher_better=_metric_higher_better(a),
                    y_higher_better=_metric_higher_better(b),
                    title=f"{ds}: Pareto ({a}, {b}) rank",
                    out_base=osp.join(out_dir, "plots", "pareto", "by_dataset", str(ds), "rank", f"pareto__{a}__vs__{b}"),
                    axis_fp=axis_fp,
                    title_fp=title_fp,
                    use_rank=True,
                )

        gm = df_dm.groupby("model", as_index=False).mean(numeric_only=True)
        gm = _add_tu_combo(gm)
        gm = _add_content_combo(gm)
        gm["dataset"] = "global"
        for a, b in pairs:
            if a not in gm.columns or b not in gm.columns:
                continue
            _plot_pareto_single(
                gm,
                x_col=a,
                y_col=b,
                x_higher_better=_metric_higher_better(a),
                y_higher_better=_metric_higher_better(b),
                title=f"Global mean: Pareto ({a}, {b}) raw",
                out_base=osp.join(out_dir, "plots", "pareto", "global", "raw", f"pareto__{a}__vs__{b}"),
                axis_fp=axis_fp,
                title_fp=title_fp,
                use_rank=False,
            )
            _plot_pareto_single(
                gm,
                x_col=a,
                y_col=b,
                x_higher_better=_metric_higher_better(a),
                y_higher_better=_metric_higher_better(b),
                title=f"Global mean: Pareto ({a}, {b}) rank",
                out_base=osp.join(out_dir, "plots", "pareto", "global", "rank", f"pareto__{a}__vs__{b}"),
                axis_fp=axis_fp,
                title_fp=title_fp,
                use_rank=True,
            )

    def run_stability() -> None:
        stab_dir = osp.join(out_dir, "tables", "stability")
        plot_dir = osp.join(out_dir, "plots", "stability")
        os.makedirs(stab_dir, exist_ok=True)
        os.makedirs(plot_dir, exist_ok=True)

        stab_pairs = osp.join(stab_dir, "stability_pairs.csv")
        if osp.exists(stab_pairs):
            os.remove(stab_pairs)

        write_dataset_rank_stability_pairs(
            df_dm,
            metrics=["accuracy", "eff_token_length", "red_frac", "bt_steps", "pu_avg_correctness", "pu_linearity_r2", "pu_regression_rate"],
            out_pairs_csv=stab_pairs,
        )
        write_student_rank_stability_pairs(
            args.db_path,
            datasets=datasets,
            models=models,
            out_pairs_csv=stab_pairs,
            logger=logger,
        )
        write_stability_summary_artifacts(stab_pairs, tables_dir=stab_dir, plots_dir=plot_dir, axis_fp=axis_fp, title_fp=title_fp)

    def run_paper_tables() -> None:
        paper_dir = osp.join(out_dir, "tables", "paper")
        os.makedirs(paper_dir, exist_ok=True)

        def _write(fname: str, content: str) -> None:
            if not content:
                logger.warning(f"Skipping {fname}: empty content")
                return
            path = osp.join(paper_dir, fname)
            with open(path, "w") as f:
                f.write(content)
            logger.info(f"Wrote paper table: {path}")

        _write("ranktable.tex",          build_ranktable_tex(df_dm, logger))
        _write("full_results.tex",       build_full_results_tex(df_dm, datasets or ["math", "gpqa", "lsat"], logger))
        _write("stability_datasets.tex", build_dataset_stability_tex(df_dm, logger))
        _write("stability_students.tex", build_student_stability_tex(args.db_path, datasets, logger))
        # Student stability with OLMo is not produced here (needs pu_*_olmo tables).
        _write("per_student_fotu.tex",   build_per_student_fotu_tex(args.db_path, datasets, logger))
        logger.info(f"Paper tables written to {paper_dir}")

    def run_callgraph() -> None:
        _generate_call_graph_artifacts(out_dir=out_dir, logger=logger, render_svg=True)

    if args.cmd in {"ranking", "all"}:
        run_ranking()
    if args.cmd in {"scatter", "all"}:
        run_scatter()
    if args.cmd in {"pareto", "all"}:
        run_pareto()
    if args.cmd in {"stability", "all"}:
        run_stability()
    if args.cmd in {"paper_tables", "all"}:
        run_paper_tables()
    if args.cmd in {"callgraph"}:
        run_callgraph()

    logger.info(f"Done. Artifacts written under {out_dir}")


if __name__ == "__main__":
    main()
