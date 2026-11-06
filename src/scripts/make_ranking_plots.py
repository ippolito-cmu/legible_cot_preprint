"""Build teacher-model leaderboard plots and rank tables from outputs/traces.db and reward-model pickles.

Covers per-metric bar panels (length, redundancy, backtracking, FOTU/SOTU/RR), rank-point leaderboards,
rank tables, reward-model correlation heatmaps, Pareto scatters and redundancy-threshold analyses.
Writes PNG/PDF/SVG figures and CSV/JSON/LaTeX tables. Run from the repo root after `source .venv/bin/activate`.

Usage: python src/scripts/make_ranking_plots.py --db_path outputs/traces.db --out_dir <dir>
"""

import argparse
import csv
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
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Allow running as a script from the repo root.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd

import matplotlib

# Headless backend; keep the matplotlib cache local.
os.makedirs("file_logs", exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", osp.join("file_logs", "mpl_config"))
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
import seaborn as sns



def _setup_logger() -> logging.Logger:
    os.makedirs("file_logs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = osp.join("file_logs", f"ranking_plots_{timestamp}.log")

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


def _apply_fonts(ax: plt.Axes, *, title: str, title_fp: Optional[font_manager.FontProperties], axis_fp: Optional[font_manager.FontProperties]) -> None:
    # Prefer Ubuntu (regular, non-bold) for titles if available.
    if axis_fp is not None:
        ax.set_title(title, fontproperties=axis_fp, fontsize=16)
    elif title_fp is not None:
        ax.set_title(title, fontproperties=title_fp, fontsize=16)
    else:
        ax.set_title(title, fontsize=16)

    if axis_fp is not None:
        for t in ax.get_xticklabels():
            t.set_fontproperties(axis_fp)
        for t in ax.get_yticklabels():
            t.set_fontproperties(axis_fp)
        ax.xaxis.label.set_fontproperties(axis_fp)
        ax.yaxis.label.set_fontproperties(axis_fp)

        leg = ax.get_legend()
        if leg is not None:
            try:
                for t in leg.get_texts():
                    t.set_fontproperties(axis_fp)
                lt = leg.get_title()
                if lt is not None:
                    lt.set_fontproperties(axis_fp)
            except Exception:
                pass


def _save_fig(
    fig: plt.Figure,
    out_base: str,
    *,
    dpi: int = 250,
    tight: bool = True,
    rasterize_svg: bool = False,
) -> None:
    os.makedirs(osp.dirname(out_base), exist_ok=True)
    bbox = "tight" if tight else None

    # PNG: always raster.
    fig.savefig(out_base + ".png", dpi=dpi, bbox_inches=bbox)

    # PDF: keep vector unless the caller intentionally rasterizes artists.
    fig.savefig(out_base + ".pdf", bbox_inches=bbox)

    # SVG: optionally rasterize patches/collections, since some viewers render hatches poorly.
    svg_kwargs: Dict[str, Any] = {}
    prev_fonttype = matplotlib.rcParams.get("svg.fonttype", "path")
    try:
        matplotlib.rcParams["svg.fonttype"] = "path"

        changed: List[Tuple[Any, bool]] = []
        if rasterize_svg:
            for ax in fig.axes:
                for artist in list(getattr(ax, "patches", [])) + list(getattr(ax, "collections", [])):
                    try:
                        changed.append((artist, bool(artist.get_rasterized())))
                        artist.set_rasterized(True)
                    except Exception:
                        pass

        fig.savefig(out_base + ".svg", bbox_inches=bbox, **svg_kwargs)
    finally:
        try:
            matplotlib.rcParams["svg.fonttype"] = prev_fonttype
        except Exception:
            pass
        for artist, prev in locals().get("changed", []):
            try:
                artist.set_rasterized(prev)
            except Exception:
                pass

    plt.close(fig)


def _sync_tree(src_dir: str, dst_dir: str) -> None:
    """Copy all files from src_dir into dst_dir (overwrite only, never delete)."""
    if not src_dir or not dst_dir:
        return
    if not osp.isdir(src_dir):
        return
    for root, _dirs, files in os.walk(src_dir):
        rel = osp.relpath(root, src_dir)
        out_root = dst_dir if rel in (".", "") else osp.join(dst_dir, rel)
        os.makedirs(out_root, exist_ok=True)
        for fn in files:
            src_path = osp.join(root, fn)
            dst_path = osp.join(out_root, fn)
            try:
                shutil.copy2(src_path, dst_path)
            except Exception:
                # Best-effort copy; the originals remain in the output dir.
                pass


def _paper_short_name(model: str) -> str:
    """Short model label used in rank tables (lossy by design)."""
    s = _display_model_name_no_provider(model)
    s = s.replace("_", "-").replace(" ", "-")
    s = s.replace("--", "-")
    low = s.lower()

    low = low.replace("deepseek-r1-0528", "deep-r1-0528")
    low = low.replace("deepseek-ai-deepseek-r1-0528", "deep-r1-0528")

    if "r1-distill" in low:
        return "r1-distill"

    if "openreasoning" in low and "32b" in low:
        return "openreas-32b"

    if "nemotron" in low and "nano" in low:
        return "llama-nano"

    if low.startswith("magistral"):
        return "magistral-s" if "small" in low else low

    if "gpt-oss-120b" in low:
        return "gpt-oss-120b"
    if "gpt-oss-20b" in low:
        return "gpt-oss-20b"

    if "qwq" in low and "32b" in low:
        return "qwq-32b"

    if low.startswith("gemma"):
        return low

    if low.startswith("qwen3"):
        return low

    return low


def write_rank_comparison_table_tex(
    df_dm: pd.DataFrame,
    df_rm_dm: Optional[pd.DataFrame] = None,
    *,
    out_tex_path: str,
    logger: logging.Logger,
) -> None:
    """Write the LaTeX rank comparison table over all metrics.

    Rows are sorted by mean accuracy. Each column shows the model's rank (1 = best) and its
    color-coded difference from the accuracy rank; bold marks #1 and underline #2.
    """
    if df_dm.empty:
        logger.warning("Rank comparison table skipped: empty df_dm")
        return

    needed = [
        "dataset",
        "model",
        "accuracy",
        "eff_token_length",
        "red_frac",
        "bt_steps",
        "pu_avg_correctness",
        "pu_linearity_r2",
        "pu_regression_rate",
    ]
    missing = [c for c in needed if c not in df_dm.columns]
    if missing:
        logger.warning(f"Rank comparison table skipped: missing columns={missing}")
        return

    # Optional RM mean across datasets (averaged across available rm::* columns).
    rm_mean_by_model: Optional[pd.DataFrame] = None
    if df_rm_dm is not None and not df_rm_dm.empty:
        rm_cols = [c for c in df_rm_dm.columns if str(c).startswith("rm::")]
        if rm_cols and "model" in df_rm_dm.columns:
            tmp = df_rm_dm.copy()
            tmp["rm_mean_raw"] = tmp[rm_cols].mean(axis=1, skipna=True)
            rm_mean_by_model = tmp.groupby("model", as_index=False).agg(rm_mean_raw=("rm_mean_raw", "mean")).copy()

    # Model-level means across datasets.
    g = (
        df_dm.groupby("model", as_index=False)
        .agg(
            acc=("accuracy", "mean"),
            eff=("eff_token_length", "mean"),
            red=("red_frac", "mean"),
            bt=("bt_steps", "mean"),
            fotu=("pu_avg_correctness", "mean"),
            sotu=("pu_linearity_r2", "mean"),
            rr=("pu_regression_rate", "mean"),
        )
        .copy()
    )
    if g.empty:
        logger.warning("Rank comparison table skipped: empty model-aggregate")
        return

    if rm_mean_by_model is not None and not rm_mean_by_model.empty:
        g = g.merge(rm_mean_by_model, on="model", how="left")
    else:
        g["rm_mean_raw"] = np.nan

    # Convert to ranks (1=best).
    g["rank_acc"] = g["acc"].rank(ascending=False, method="min", na_option="bottom")
    g["rank_eff"] = g["eff"].rank(ascending=True, method="min", na_option="bottom")
    g["rank_red"] = g["red"].rank(ascending=True, method="min", na_option="bottom")
    g["rank_bt"] = g["bt"].rank(ascending=True, method="min", na_option="bottom")
    g["rank_fotu"] = g["fotu"].rank(ascending=False, method="min", na_option="bottom")
    g["rank_sotu"] = g["sotu"].rank(ascending=False, method="min", na_option="bottom")
    g["rank_rr"] = g["rr"].rank(ascending=True, method="min", na_option="bottom")
    g["rank_rm"] = g["rm_mean_raw"].rank(ascending=False, method="min", na_option="bottom")

    # Sort rows by accuracy (descending), then FOTU.
    g = g.sort_values(["acc", "fotu"], ascending=[False, False], na_position="last").copy()
    g["acc_pct"] = (100.0 * pd.to_numeric(g["acc"], errors="coerce")).round().astype("Int64")

    def _delta_tex(delta: int) -> str:
        if delta == 0:
            return r"{\tiny\!\textcolor{black!60}{(0)}}"
        sign = "+" if delta > 0 else ""
        if delta > 0:
            return r"{\tiny\!\textcolor{green!50!black}{(" + sign + str(int(delta)) + ")}}"
        return r"{\tiny\!\textcolor{red!60!black}{(" + sign + str(int(delta)) + ")}}"

    def fmt_rank(*, rank_val: int, delta: int) -> str:
        # bold for #1, underline for #2
        if rank_val == 1:
            rtxt = r"\\textbf{1}"
        elif rank_val == 2:
            rtxt = r"\\underline{2}"
        else:
            rtxt = str(int(rank_val))
        return f"{rtxt} {_delta_tex(delta)}"

    # Assemble rows.
    lines: List[str] = []
    header = r"""\\centering
\\caption{Rank-wise model comparison by axis. Model (Acc) uses mean accuracy integers. Metrics show ordinal rank (1=best) with rank change relative to Acc. in {\\tiny tiny} parentheses. Eff.: Efficiency; Red.: Redundancy; Back.: Backtracking; FOTU: first-order TU; SOTU: hazard-entropy TU; RR: TU regression rate; RM: mean reward-model score. Bold denotes \\#1 rank; underline denotes \\#2 rank.}
\\begin{footnotesize}
\\begin{sc}
\\setlength{\\tabcolsep}{2pt}
\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}l r r r r r r r@{}}
\\toprule
Model (Acc, \\%) & Eff. & Red. & Back. & FOTU & SOTU & RR & RM \\\\
\\midrule
"""
    footer = r"""\\bottomrule
\\end{tabular*}
\\end{sc}
\\end{footnotesize}
"""

    lines.append(header)
    for _, r in g.iterrows():
        model = str(r["model"])
        name = _paper_short_name(model)

        acc_rank = int(r["rank_acc"]) if pd.notna(r["rank_acc"]) else 0

        eff_rank = int(r["rank_eff"]) if pd.notna(r["rank_eff"]) else 0
        red_rank = int(r["rank_red"]) if pd.notna(r["rank_red"]) else 0
        bt_rank = int(r["rank_bt"]) if pd.notna(r["rank_bt"]) else 0
        fotu_rank = int(r["rank_fotu"]) if pd.notna(r["rank_fotu"]) else 0
        sotu_rank = int(r["rank_sotu"]) if pd.notna(r["rank_sotu"]) else 0
        rr_rank = int(r["rank_rr"]) if pd.notna(r["rank_rr"]) else 0
        rm_rank = int(r["rank_rm"]) if pd.notna(r["rank_rm"]) else 0

        eff_delta = acc_rank - eff_rank
        red_delta = acc_rank - red_rank
        bt_delta = acc_rank - bt_rank
        fotu_delta = acc_rank - fotu_rank
        sotu_delta = acc_rank - sotu_rank
        rr_delta = acc_rank - rr_rank
        rm_delta = acc_rank - rm_rank

        acc_pct = r.get("acc_pct")
        acc_txt = "" if pd.isna(acc_pct) else str(int(acc_pct))

        row = (
            f"{name} ({acc_txt})"
            + " & "
            + fmt_rank(rank_val=eff_rank, delta=eff_delta)
            + "  & "
            + fmt_rank(rank_val=red_rank, delta=red_delta)
            + "  & "
            + fmt_rank(rank_val=bt_rank, delta=bt_delta)
            + "  & "
            + fmt_rank(rank_val=fotu_rank, delta=fotu_delta)
            + "  & "
            + fmt_rank(rank_val=sotu_rank, delta=sotu_delta)
            + "  & "
            + fmt_rank(rank_val=rr_rank, delta=rr_delta)
            + "  & "
            + fmt_rank(rank_val=rm_rank, delta=rm_delta)
            + r" \\\\"
        )
        lines.append(row)

    lines.append(footer)

    os.makedirs(osp.dirname(out_tex_path), exist_ok=True)
    with open(out_tex_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    logger.info(f"Wrote paper rank comparison table to {out_tex_path}")


def write_tu_sotu_rm_ranktable(
    df_dm: pd.DataFrame,
    df_rm_dm: pd.DataFrame,
    *,
    out_dir: str,
    logger: logging.Logger,
) -> None:
    """Write ranktable__tu_sotu_rm.{csv,tex}: FOTU, SOTU (pu_linearity_r2) and mean RM score ranks vs accuracy rank."""
    if df_dm.empty:
        logger.warning("TU/SOTU/RM ranktable skipped: empty df_dm")
        return

    need_dm = ["dataset", "model", "accuracy", "pu_avg_correctness", "pu_linearity_r2"]
    missing = [c for c in need_dm if c not in df_dm.columns]
    if missing:
        logger.warning(f"TU/SOTU/RM ranktable skipped: missing df_dm columns={missing}")
        return

    # Aggregate leaderboard metrics across datasets (model-level summary).
    g = (
        df_dm.groupby("model", as_index=False)
        .agg(
            acc=("accuracy", "mean"),
            fotu=("pu_avg_correctness", "mean"),
            sotu=("pu_linearity_r2", "mean"),
        )
        .copy()
    )

    # Compute RM mean (if available).
    rm_cols = [c for c in df_rm_dm.columns if str(c).startswith("rm::")]
    if not df_rm_dm.empty and rm_cols:
        df_rm_use = df_rm_dm[["dataset", "model"] + rm_cols].copy()
        df_rm_use["rm_mean_raw"] = df_rm_use[rm_cols].mean(axis=1, skipna=True)
        g_rm = df_rm_use.groupby("model", as_index=False).agg(rm_mean_raw=("rm_mean_raw", "mean")).copy()
        g = g.merge(g_rm, on="model", how="left")
    else:
        g["rm_mean_raw"] = np.nan

    # Drop models excluded from the reported rankings.
    g = g[~g["model"].astype(str).map(_is_excluded_model)].copy()
    if g.empty:
        logger.warning("TU/SOTU/RM ranktable skipped: empty after model filtering")
        return

    # Ranks (1 = best); ties share the lowest rank.
    g["rank_acc"] = g["acc"].rank(ascending=False, method="min", na_option="bottom")
    g["rank_fotu"] = g["fotu"].rank(ascending=False, method="min", na_option="bottom")
    g["rank_sotu"] = g["sotu"].rank(ascending=False, method="min", na_option="bottom")
    g["rank_rm"] = g["rm_mean_raw"].rank(ascending=False, method="min", na_option="bottom")

    # Sort rows by accuracy (descending), then FOTU.
    g = g.sort_values(["acc", "fotu"], ascending=[False, False], na_position="last").copy()
    g["acc_pct"] = (100.0 * pd.to_numeric(g["acc"], errors="coerce")).round().astype("Int64")

    def fmt_rank(rank_val: int, delta: int) -> str:
        if rank_val == 1:
            rtxt = r"\\textbf{1}"
        elif rank_val == 2:
            rtxt = r"\\underline{2}"
        else:
            rtxt = str(int(rank_val))
        if delta == 0:
            d = r"{\\tiny\\!(0)}"
        else:
            sign = "+" if delta > 0 else ""
            d = r"{\\tiny\\!(" + sign + str(int(delta)) + ")}" 
        return f"{rtxt} {d}"

    out_csv = osp.join(out_dir, "ranktable__tu_sotu_rm.csv")
    os.makedirs(out_dir, exist_ok=True)
    g_out = g[["model", "acc", "acc_pct", "fotu", "sotu", "rm_mean_raw", "rank_acc", "rank_fotu", "rank_sotu", "rank_rm"]].copy()
    g_out.to_csv(out_csv, index=False)

    header = r"""\\centering
\\caption{Rank-wise comparison for transfer-utility and reward-model signals. Model (Acc) uses mean accuracy integers. Columns show ordinal rank (1=best) with rank change relative to Acc. in {\\tiny tiny} parentheses. FOTU: first-order transfer utility; SOTU: second-order hazard-entropy transfer utility; RM: mean raw reward-model score (averaged across available RMs). Bold denotes \\#1 rank; underline denotes \\#2 rank.}
\\begin{footnotesize}
\\begin{sc}
\\setlength{\\tabcolsep}{2pt}
\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}l r r r@{}}
\\toprule
Model (Acc, \\%) & FOTU & SOTU & RM \\\\
\\midrule
"""
    footer = r"""\\bottomrule
\\end{tabular*}
\\end{sc}
\\end{footnotesize}
"""

    lines: List[str] = [header]
    for _, r in g.iterrows():
        model = str(r["model"])
        name = _paper_short_name(model)

        acc_rank = int(r["rank_acc"]) if pd.notna(r["rank_acc"]) else 0
        fotu_rank = int(r["rank_fotu"]) if pd.notna(r["rank_fotu"]) else 0
        sotu_rank = int(r["rank_sotu"]) if pd.notna(r["rank_sotu"]) else 0
        rm_rank = int(r["rank_rm"]) if pd.notna(r["rank_rm"]) else 0

        acc_pct = r.get("acc_pct")
        acc_txt = "" if pd.isna(acc_pct) else str(int(acc_pct))

        lines.append(
            f"{name} ({acc_txt})"
            + " & "
            + fmt_rank(fotu_rank, acc_rank - fotu_rank)
            + " & "
            + fmt_rank(sotu_rank, acc_rank - sotu_rank)
            + " & "
            + fmt_rank(rm_rank, acc_rank - rm_rank)
            + r" \\\\" 
        )

    lines.append(footer)
    out_tex = osp.join(out_dir, "ranktable__tu_sotu_rm.tex")
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")

    logger.info(f"Wrote TU/SOTU/RM ranktable CSV: {out_csv}")
    logger.info(f"Wrote TU/SOTU/RM ranktable TeX: {out_tex}")


def compute_legibility_residuals(
    df_dm_trace: pd.DataFrame,
    *,
    tu_col: str = "pu_avg_correctness",
    acc_col: str = "accuracy",
    fit_within_dataset: bool = True,
    min_points_per_fit: int = 5,
    logger: Optional[logging.Logger] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Residualize TU on accuracy (TU ~ accuracy), by default with one linear fit per dataset.

    Returns (per-(dataset, model) residuals, per-model mean residuals).
    """
    df = df_dm_trace.copy()
    if df.empty:
        return df, pd.DataFrame(columns=["model", "tu_residual_mean", "tu_pred_mean", "tu_mean", "acc_mean"])  # type: ignore

    for c in ["dataset", "model", tu_col, acc_col]:
        if c not in df.columns:
            raise ValueError(f"compute_legibility_residuals: missing column {c}")

    df["_tu"] = pd.to_numeric(df[tu_col], errors="coerce")
    df["_acc"] = pd.to_numeric(df[acc_col], errors="coerce")
    df = df.dropna(subset=["_tu", "_acc"]).copy()
    if df.empty:
        return df, pd.DataFrame(columns=["model", "tu_residual_mean", "tu_pred_mean", "tu_mean", "acc_mean"])  # type: ignore

    def _fit_and_predict(sub: pd.DataFrame) -> pd.DataFrame:
        sub = sub.copy()
        x = sub["_acc"].to_numpy(dtype=float)
        y = sub["_tu"].to_numpy(dtype=float)
        if len(sub) < int(min_points_per_fit):
            # Too few points: predict the mean.
            yhat = np.full_like(y, y.mean() if len(y) else np.nan)
            sub["tu_fit_slope"] = np.nan
            sub["tu_fit_intercept"] = np.nan
            sub["tu_fit_r2"] = np.nan
        else:
            slope, intercept = np.polyfit(x, y, deg=1)
            yhat = slope * x + intercept
            ss_res = float(np.sum((y - yhat) ** 2))
            ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
            r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else np.nan
            sub["tu_fit_slope"] = float(slope)
            sub["tu_fit_intercept"] = float(intercept)
            sub["tu_fit_r2"] = r2
        sub["tu_pred"] = yhat
        sub["tu_residual"] = sub["_tu"] - sub["tu_pred"]
        return sub

    if fit_within_dataset:
        df_fit = df.groupby("dataset", group_keys=False).apply(_fit_and_predict)
        # Logging summary per dataset.
        if logger is not None:
            dsum = (
                df_fit.groupby("dataset", as_index=False)
                .agg(n=("model", "count"), r2=("tu_fit_r2", "mean"), slope=("tu_fit_slope", "mean"))
                .sort_values("dataset")
            )
            for _, r in dsum.iterrows():
                logger.info(f"Legibility residual fit: dataset={r['dataset']} n={int(r['n'])} mean_r2={_safe_float(r['r2'])} mean_slope={_safe_float(r['slope'])}")
    else:
        df_fit = _fit_and_predict(df)
        if logger is not None:
            r2 = _safe_float(df_fit["tu_fit_r2"].iloc[0])
            slope = _safe_float(df_fit["tu_fit_slope"].iloc[0])
            logger.info(f"Legibility residual fit: global n={len(df_fit)} r2={r2} slope={slope}")

    keep = [
        "dataset",
        "model",
        acc_col,
        tu_col,
        "tu_pred",
        "tu_residual",
        "tu_fit_slope",
        "tu_fit_intercept",
        "tu_fit_r2",
    ]
    df_resid = df_fit[keep].copy()
    df_resid = df_resid.rename(columns={acc_col: "accuracy", tu_col: "tu"})

    df_model = (
        df_resid.groupby("model", as_index=False)
        .agg(
            tu_residual_mean=("tu_residual", "mean"),
            tu_pred_mean=("tu_pred", "mean"),
            tu_mean=("tu", "mean"),
            acc_mean=("accuracy", "mean"),
        )
        .copy()
    )
    df_model["rank__tu_residual_mean"] = df_model["tu_residual_mean"].rank(ascending=False, method="min", na_option="bottom")
    return df_resid, df_model


def _safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, (bool,)):
        return float(int(x))
    if isinstance(x, (int, float, np.integer, np.floating)):
        try:
            fx = float(x)
        except Exception:
            return None
        if math.isnan(fx) or not math.isfinite(fx):
            return None
        return fx
    return None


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


def _dataset_max_score(dataset: str) -> float:
    return 4.0 if dataset.lower() == "connections" else 1.0


def _read_pickle(path: str) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def _deterministic_hsl(name: str) -> str:
    # md5 rather than hash(), which is randomized per process.
    import hashlib

    h = hashlib.md5(name.encode("utf-8", errors="replace")).hexdigest()
    hue = int(h[:6], 16) % 360
    light = 35 + (int(h[6:8], 16) % 15)
    return f"hsl({hue}, 80%, {light}%)"


def canonical_model_name(model: str) -> str:
    """Canonicalize model names for joins: '/' -> '_' and merge known DeepSeek aliases."""
    m = str(model or "").strip()
    if not m:
        return m
    m = m.replace("/", "_")

    low = m.lower()
    if "deepseek" in low and "r1-0528" in low:
        return "deepseek-ai_deepseek-r1-0528"

    return m


def canonical_model_name_widget(model: str) -> str:
    """Canonicalization used to group leaderboard rows: names kept as-is except known aliases."""
    m = str(model or "").strip()
    if not m:
        return m
    if m in ("deepseek-ai_deepseek-r1-0528", "deepseek-r1-0528"):
        return "deepseek-r1-0528"
    return m


def build_ranking_table_from_dashboard_leaderboard(
    db_path: str,
    *,
    logger: logging.Logger,
    bt_metric: str = "steps",
) -> pd.DataFrame:
    """Build the per-(dataset, model) ranking table from TraceDB.get_leaderboard_rows().

    Columns: dataset, model, accuracy, eff_token_length, red_frac, bt_steps,
    pu_avg_correctness, pu_linearity_r2, pu_regression_rate.
    """
    try:
        from src.viz.db_backend import TraceDB
    except Exception as e:
        raise RuntimeError(f"Failed importing dashboard DB backend (TraceDB): {e}")

    db = TraceDB(db_path)
    rows = db.get_leaderboard_rows()
    if not rows:
        return pd.DataFrame(
            columns=[
                "dataset",
                "model",
                "accuracy",
                "eff_token_length",
                "red_frac",
                "bt_steps",
                "pu_avg_correctness",
                "pu_linearity_r2",
                "pu_regression_rate",
            ]
        )

    # Within a dataset, keep the first row for each canonical model name.
    by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        ds = str(r.get("dataset") or "")
        by_ds.setdefault(ds, []).append(r)

    out_rows: List[Dict[str, Any]] = []
    for ds, ds_rows in by_ds.items():
        seen: set = set()
        for r in ds_rows:
            m_raw = str(r.get("model") or "")
            m = canonical_model_name_widget(m_raw)
            if not m:
                continue
            key = (ds, m)
            if key in seen:
                continue
            seen.add(key)

            # Fall back to alternate leaderboard fields when the primary one is missing.
            acc = r.get("accuracy")
            eff = r.get("avg_tokens")
            if eff is None:
                eff = r.get("wl_eff_token_length")

            red = r.get("avg_redundancy")
            if red is None:
                red = r.get("wl_red_frac_0_8")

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

            # TU metrics from the pre-computed cache.
            pu_acc = r.get("pu_mean_accuracy")
            pu_lin_r2 = r.get("pu_r2")
            pu_reg = r.get("pu_regression_percentage")

            out_rows.append(
                {
                    "dataset": ds,
                    "model": m,
                    "accuracy": _safe_float(acc),
                    "eff_token_length": _safe_float(eff),
                    "red_frac": _safe_float(red),
                    "bt_steps": _safe_float(bt_val),
                    "pu_avg_correctness": _safe_float(pu_acc),
                    "pu_linearity_r2": _safe_float(pu_lin_r2),
                    "pu_regression_rate": _safe_float(pu_reg),
                }
            )

    df = pd.DataFrame(out_rows)
    logger.info(f"Built ranking table from dashboard leaderboard: rows={len(df)}")
    return df


def _hsl_to_hex(hsl: str) -> Optional[str]:
    """Convert CSS-like 'hsl(h, s%, l%)' to '#RRGGBB' for matplotlib."""
    s = hsl.strip().lower()
    if not s.startswith("hsl(") or not s.endswith(")"):
        return None
    try:
        inner = s[len("hsl(") : -1]
        parts = [p.strip() for p in inner.split(",")]
        if len(parts) != 3:
            return None
        h = float(parts[0]) % 360.0
        sp = float(parts[1].rstrip("%")) / 100.0
        lp = float(parts[2].rstrip("%")) / 100.0
        import colorsys

        r, g, b = colorsys.hls_to_rgb(h / 360.0, lp, sp)
        return "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))
    except Exception:
        return None


def _load_model_colors_from_app_db(app_db_path: str, *, logger: logging.Logger) -> Dict[str, str]:
    """Read the MODEL_COLORS dict literal from a Python file without importing it."""
    import ast

    try:
        txt = Path(app_db_path).read_text()
        mod = ast.parse(txt)
    except Exception as e:
        logger.warning(f"Failed to parse {app_db_path} for MODEL_COLORS: {e}")
        return {}

    for node in mod.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "MODEL_COLORS":
                    try:
                        val = ast.literal_eval(node.value)
                        if isinstance(val, dict):
                            return {str(k): str(v) for k, v in val.items()}
                    except Exception as e:
                        logger.warning(f"Failed to literal-eval MODEL_COLORS: {e}")
                        return {}
    return {}


def get_model_color(model: str, model_colors: Dict[str, str]) -> str:
    model = canonical_model_name(model)
    if model in model_colors:
        c = model_colors[model]
        return _hsl_to_hex(c) or c
    norm = model.replace("/", "_")
    if norm in model_colors:
        c = model_colors[norm]
        return _hsl_to_hex(c) or c
    alt = model.replace("_", "/")
    if alt in model_colors:
        c = model_colors[alt]
        return _hsl_to_hex(c) or c
    return _hsl_to_hex(_deterministic_hsl(model)) or "#777777"


def _is_excluded_model(model: str) -> bool:
    """Return True for models excluded from the reported rankings (baselines, incomplete-coverage teachers)."""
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
    """Drop models excluded from the reported rankings."""
    if df.empty or model_col not in df.columns:
        return df
    return df[~df[model_col].astype(str).map(_is_excluded_model)].copy()


def _ranking_model_order_from_efficiency(df_metrics_agg: pd.DataFrame) -> List[str]:
    """Model order for the 6-panel plot: ascending mean token length, shared by all panels."""
    if df_metrics_agg.empty:
        return []
    if "eff_token_length" not in df_metrics_agg.columns:
        return df_metrics_agg["model"].astype(str).tolist()

    sub = df_metrics_agg[["model", "eff_token_length"]].copy()
    sub["eff_token_length"] = pd.to_numeric(sub["eff_token_length"], errors="coerce")
    sub = sub.sort_values("eff_token_length", ascending=True, na_position="last")
    return sub["model"].astype(str).tolist()


def _ranking_format_value(metric_key: str, v: Optional[float]) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if metric_key == "eff_token_length":
        return f"{float(v):.0f}"
    if metric_key == "bt_steps":
        return f"{float(v):.2f}"
    if metric_key in {"red_frac", "pu_avg_correctness", "pu_linearity_mse", "pu_linearity_r2"}:
        return f"{100.0 * float(v):.1f}%"
    if metric_key in {"pu_regression_rate"}:
        # Cached regression metric is already a percentage in [0, 100].
        return f"{float(v):.1f}%"
    if metric_key in {"pu_regression_count"}:
        return f"{float(v):.2f}"
    return f"{float(v):.3g}"


def _ranking_transform(metric_key: str, series: pd.Series) -> pd.Series:
    """Transform raw metric columns for plotting; keep underlying tables raw."""
    s = pd.to_numeric(series, errors="coerce")
    if metric_key in {"red_frac", "pu_avg_correctness", "pu_linearity_mse", "pu_linearity_r2"}:
        return 100.0 * s
    if metric_key in {"pu_regression_rate"}:
        # Cached regression metric is already a percentage.
        return s
    return s


def _write_tables_csv_tex(df: pd.DataFrame, *, out_dir: str, base_name: str) -> None:
    """Write a table as CSV, TeX and JSON."""
    _write_tables(df, out_dir=out_dir, base_name=base_name)


def plot_ranking_metrics_sixpack_row(
    df_metrics_by_ds: pd.DataFrame,
    df_metrics_agg: pd.DataFrame,
    *,
    model_colors: Dict[str, str],
    out_path_base: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
) -> None:
    """One row of 6 bar panels for the raw metrics, stacked by dataset (hatched), with a shared model order."""
    if df_metrics_by_ds.empty or df_metrics_agg.empty:
        return

    order = _ranking_model_order_from_efficiency(df_metrics_agg)
    if not order:
        return

    # Build y positions.
    models = [m for m in order if m in set(df_metrics_agg["model"].astype(str).tolist())]
    n = len(models)
    if n == 0:
        return
    y = np.arange(n)

    # Dataset hatches.
    ds_order = ["math", "gpqa", "connections"]
    ds_hatch = {"math": "", "gpqa": "", "connections": ""}

    # Panel definitions.
    panels: List[Tuple[str, str]] = [
        ("eff_token_length", r"Efficiency ($\\downarrow$)"),
        ("red_frac", r"Redundancy ($\\downarrow$)"),
        ("bt_steps", r"Backtracking ($\\downarrow$)"),
        ("pu_avg_correctness", r"First-Order TU ($\\uparrow$)"),
        ("pu_linearity_r2", r"Second-Order TU Hazard Entropy ($\\uparrow$)"),
        ("pu_regression_rate", r"Regression Rate ($\\downarrow$)"),
    ]

    # Full text width; height scales with the number of models.
    fig_h = max(2.8, 0.22 * n + 0.9)
    fig, axes = plt.subplots(
        nrows=1,
        ncols=6,
        figsize=(7.0, fig_h),
        sharey=True,
        gridspec_kw={"wspace": 0.05},
    )

    # Common styling.
    for ax in axes:
        ax.grid(axis="x", alpha=0.0)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.set_xticks([])
        for spine in ("top", "right", "bottom"):
            ax.spines[spine].set_visible(False)

    # Y labels only on first axis.
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([_display_model_name_compact(m) for m in models])
    axes[0].tick_params(axis="y", labelsize=7)
    for ax in axes[1:]:
        ax.set_yticks(y)
        ax.set_yticklabels([])
        ax.tick_params(axis="y", left=False)

    # Draw each panel.
    for ax, (metric_key, title) in zip(axes, panels):
        # Denominator per model: number of datasets with non-null value.
        denom = (
            df_metrics_by_ds[df_metrics_by_ds["model"].astype(str).isin(models)]
            .groupby("model")[metric_key]
            .apply(lambda s: int(pd.to_numeric(s, errors="coerce").notna().sum()))
            .reindex(models)
            .fillna(0)
            .astype(int)
        )
        denom = denom.replace(0, 1)

        left = np.zeros(n, dtype=float)
        for ds in ds_order:
            g = df_metrics_by_ds[(df_metrics_by_ds["dataset"] == ds) & (df_metrics_by_ds["model"].astype(str).isin(models))].copy()
            if g.empty:
                vals = pd.Series([0.0] * n, index=models)
            else:
                g = g.set_index(g["model"].astype(str))
                vals = pd.to_numeric(g.reindex(models)[metric_key], errors="coerce").fillna(0.0)
            vals_plot = _ranking_transform(metric_key, vals) / denom.astype(float)

            bar_colors = [get_model_color(m, model_colors) for m in models]
            ax.barh(
                y,
                vals_plot.to_numpy(dtype=float),
                left=left,
                color=bar_colors,
                alpha=0.9,
                edgecolor="#555555",
                linewidth=0.3,
                hatch=ds_hatch.get(ds, ""),
                height=0.78,
            )
            left = left + vals_plot.to_numpy(dtype=float)

        # Titles with mathtext arrows.
        ax.set_title(title, fontsize=8)

        # Annotate totals (using aggregate table, raw -> formatted).
        totals = df_metrics_agg.set_index(df_metrics_agg["model"].astype(str)).reindex(models)[metric_key]
        totals_num = pd.to_numeric(totals, errors="coerce")
        totals_plot = _ranking_transform(metric_key, totals_num)

        arr = totals_plot.to_numpy(dtype=float)
        finite = arr[np.isfinite(arr)]
        xmax = float(np.nanmax(finite)) if finite.size else 1.0
        xmin = float(np.nanmin(finite)) if finite.size else 0.0
        span = max(xmax - xmin, 1e-6)
        # Zoom the FOTU axis so differences are visible.
        if metric_key == "pu_avg_correctness" and finite.size:
            lo = max(0.0, xmin - 0.12 * span)
            hi = xmax + 0.30 * span
            ax.set_xlim(lo, hi)
        else:
            ax.set_xlim(0.0, xmax * 1.22 if xmax > 0 else 1.0)
        for yi, m in enumerate(models):
            raw_v = totals_num.iloc[yi]
            txt = _ranking_format_value(metric_key, float(raw_v) if pd.notna(raw_v) else None)
            if not txt:
                continue
            ax.text(
                float(totals_plot.iloc[yi]) + xmax * 0.02,
                yi,
                txt,
                va="center",
                ha="left",
                fontsize=7,
                fontproperties=axis_fp,
                color="#222222",
            )

    # Group headers (no overall suptitle).
    fig.text(0.17, 0.99, r"Content-Based Axes ($\\downarrow$ better)", ha="center", va="top", fontsize=9)
    fig.text(0.83, 0.99, "Transfer Utility", ha="center", va="top", fontsize=9)

    # Legend for dataset hatches centered near the divider.
    try:
        from matplotlib.patches import Patch

        handles = [
            Patch(facecolor="#BBBBBB", edgecolor="#555555", hatch=ds_hatch["math"], label="Math"),
            Patch(facecolor="#BBBBBB", edgecolor="#555555", hatch=ds_hatch["gpqa"], label="GPQA"),
            Patch(facecolor="#BBBBBB", edgecolor="#555555", hatch=ds_hatch["connections"], label="Connections"),
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.985), ncol=3, frameon=False, fontsize=8)
    except Exception:
        pass

    # Vertical divider line between panel groups.
    try:
        from matplotlib.lines import Line2D

        fig.canvas.draw()
        x_div = 0.5 * (axes[2].get_position().x1 + axes[3].get_position().x0)
        y0 = min(ax.get_position().y0 for ax in axes)
        y1 = max(ax.get_position().y1 for ax in axes)
        fig.add_artist(Line2D([x_div, x_div], [y0, y1], transform=fig.transFigure, color="#999999", linewidth=2.4))
    except Exception:
        pass

    # Keep some breathing room for header+legend.
    fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.94])
    _save_fig(fig, out_path_base)


def _display_model_name_no_provider(model: str) -> str:
    """Short display name for plots: drop provider prefix like 'google/' or 'google_'."""
    m = str(model or "").strip()
    if not m:
        return m

    # Prefer splitting on '/' when present.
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
    }
    if "_" in m:
        prefix, rest = m.split("_", 1)
        if prefix.lower() in providers and rest:
            return rest
    return m


def _display_model_name_compact(model: str) -> str:
    """Compact display label: provider stripped + underscores -> dashes."""
    s = _display_model_name_no_provider(model)
    return s.replace("_", "-")


def _rank_within_dataset(df: pd.DataFrame, *, value_col: str, higher_better: bool) -> pd.Series:
    # average rank; best rank = 1
    ascending = not higher_better
    return df.groupby("dataset")[value_col].rank(method="average", ascending=ascending)


def _rank_points_from_rank(rank: pd.Series, n: pd.Series) -> pd.Series:
    # Convert rank in [1..n] to points in [0..1] (best=1).
    denom = (n - 1).clip(lower=1)
    return 1.0 - (rank - 1.0) / denom


def _rank_points_within_dataset(df: pd.DataFrame, *, value_col: str, higher_better: bool) -> pd.Series:
    """Rank within each dataset (average rank for ties) and map to points in [0, 1] (best = 1, missing = 0)."""
    ranks = _rank_within_dataset(df, value_col=value_col, higher_better=higher_better)
    n_non_missing = df.groupby("dataset")[value_col].transform(lambda s: float(s.notna().sum()))
    pts = _rank_points_from_rank(ranks, n_non_missing)
    # Missing values should be 0 points.
    return pts.fillna(0.0)


def _normalize_positive_weights(weights: Dict[str, float]) -> Dict[str, float]:
    """Normalize a dict of weights to sum to 1, clamping negatives to 0."""
    cleaned = {k: max(0.0, float(v)) for k, v in weights.items()}
    s = float(sum(cleaned.values()))
    if s <= 0:
        return {k: 0.0 for k in cleaned.keys()}
    return {k: float(v / s) for k, v in cleaned.items()}



@dataclass
class PerTraceTables:
    traces: pd.DataFrame
    rm: pd.DataFrame
    pu: pd.DataFrame
    redundancy: pd.DataFrame


def load_core_trace_table(db_path: str, *, logger: logging.Logger) -> pd.DataFrame:
    """Load per-trace core metrics from DB (excluding heavy blobs)."""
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

    df["model"] = df["model"].map(canonical_model_name)
    df["trace_correct"] = (df["teacher_score"].fillna(0.0) > 0.5).astype(float)
    df["bt_steps"] = df["bt_steps"].fillna(0.0)
    logger.info(f"Loaded core trace table: rows={len(df)}")
    return df


def load_rm_tables(outputs_dir: str, *, logger: logging.Logger, max_files: Optional[int] = None) -> pd.DataFrame:
    """Load per-trace RM scores from outputs/reward_model_analysis.

    Output columns: dataset, model, trace_index, rm::<rm_name>...
    """
    # max_files=0 skips RM loading.
    if max_files is not None and int(max_files) == 0:
        logger.info("Skipping RM loading (max_files=0)")
        return pd.DataFrame(columns=["dataset", "model", "trace_index"])  # type: ignore

    rows: List[Dict[str, Any]] = []
    paths = sorted(glob.glob(osp.join(outputs_dir, "reward_model_analysis", "*", "*", "reward_model_*.pkl")))
    logger.info(f"Loading reward_model_analysis from {len(paths)} files")

    count = 0
    for p in paths:
        dataset = osp.basename(osp.dirname(osp.dirname(p)))
        teacher_dir = osp.basename(osp.dirname(p))
        rm_file = osp.basename(p)
        rm_safe = rm_file.removeprefix("reward_model_").removesuffix(".pkl")

        def normalize_teacher_model(raw: str) -> str:
            """Canonicalize a teacher name, adding the missing `deepseek-ai/` prefix where needed."""
            s = str(raw).strip()
            low = s.lower()
            if "deepseek-ai" not in low and "/" not in s and low.startswith("deepseek"):
                s = "deepseek-ai/" + s
            return canonical_model_name(s)

        obj = _read_pickle(p)
        data = obj.get("data", []) if isinstance(obj, dict) else []
        if not isinstance(data, list):
            continue

        for d in data:
            if not isinstance(d, dict):
                continue
            idx = d.get("index")
            # Teacher comes from the payload or the folder name; a `model` field, if present, names the RM.
            teacher_raw = d.get("teacher_model") or d.get("teacher") or teacher_dir
            rm_reward = d.get("rm_reward", d.get("reward", d.get("score")))
            if not isinstance(idx, (int, np.integer)):
                continue
            val = _safe_float(rm_reward)
            if val is None:
                continue
            rows.append(
                {
                    "dataset": dataset,
                    "model": normalize_teacher_model(str(teacher_raw)),
                    "trace_index": int(idx),
                    f"rm::{rm_safe}": float(val),
                }
            )

        count += 1
        if max_files is not None and count >= max_files:
            break

    if not rows:
        logger.warning("No RM rows loaded")
        return pd.DataFrame(columns=["dataset", "model", "trace_index"])

    df = pd.DataFrame(rows)
    df = df.groupby(["dataset", "model", "trace_index"], as_index=False).mean(numeric_only=True)
    logger.info(f"Loaded RM table: rows={len(df)}, cols={len(df.columns)}")
    return df


def _iter_pu_tables(conn: sqlite3.Connection) -> List[Tuple[str, str, str]]:
    # Returns (table_name, dataset, student_short) tuples.
    cur = conn.cursor()
    cur.execute("""
        SELECT name FROM sqlite_master
        WHERE type='table' AND name LIKE 'pu_%'
                    AND name NOT IN (
                                'pu_percentage_bins',
                                'pu_absolute_bins',
                                'pu_regression_cache',
                                'pu_trace_metrics',
                                'wishlist_metric_cache'
                    )
          AND name NOT LIKE 'pu_%_bins'
        ORDER BY name
    """)
    tables = []
    for r in cur.fetchall():
        name = r[0]
        parts = name.split("_", 2)
        if len(parts) < 3:
            continue
        dataset = parts[1]
        student_short = parts[2]
        tables.append((name, dataset, student_short))
    return tables


def load_pu_per_trace(
    db_path: str,
    *,
    logger: logging.Logger,
    pu_student: str,
    max_traces_per_table: Optional[int] = None,
    return_student_rows: bool = False,
) -> pd.DataFrame:
    """Compute per-trace TU metrics from the per-student PU tables.

    - pu_avg_correctness: mean correctness over all PU rows
    - pu_linearity_mse / pu_linearity_r2: MSE and R^2 of a linear fit to the per-step mean score curve
    - pu_regression_rate / pu_regression_count: correct-to-incorrect transitions on the per-step curve

    pu_student='phi' uses only the Phi-3-mini student; 'both' averages students per trace unless
    return_student_rows is set. Leaderboard SOTU (hazard entropy) comes from the cache instead.
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        tables = _iter_pu_tables(conn)
        if not tables:
            logger.warning("No PU split tables found")
            return pd.DataFrame(
                columns=[
                    "dataset",
                    "model",
                    "trace_index",
                    "pu_avg_correctness",
                    "pu_linearity_mse",
                    "pu_linearity_r2",
                    "pu_regression_rate",
                    "pu_regression_count",
                ]
            )  # type: ignore

        want_students: Optional[set] = None
        if pu_student == "phi":
            want_students = {"microsoft_phi_3_mini_128k"}
        elif pu_student == "both":
            want_students = None
        else:
            raise ValueError(f"Unknown pu_student: {pu_student}")

        per_key: Dict[Tuple[str, str, int, str], Dict[str, Any]] = {}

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
            max_score: float,
        ) -> None:
            """Compute metrics for one (dataset, model, trace_index, student) trace."""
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
            linearity_r2 = None
            if len(xs) >= 2:
                coeff = np.polyfit(np.asarray(xs, dtype=float), np.asarray(y_norm, dtype=float), deg=1)
                yhat = coeff[0] * np.asarray(xs, dtype=float) + coeff[1]
                linearity_mse = float(np.mean((np.asarray(y_norm, dtype=float) - yhat) ** 2))
                # Linear-fit R^2 of the per-step curve.
                y_arr = np.asarray(y_norm, dtype=float)
                ss_res = float(np.sum((y_arr - yhat) ** 2))
                ss_tot = float(np.sum((y_arr - float(np.mean(y_arr))) ** 2))
                if ss_tot > 0:
                    linearity_r2 = float(1.0 - (ss_res / ss_tot))

            # A regression is a step where mean correctness falls from >= 0.5 to < 0.5.
            regressions = 0
            transitions = 0
            if len(y_correct) >= 2:
                for a, b in zip(y_correct[:-1], y_correct[1:]):
                    transitions += 1
                    if a >= 0.5 and b < 0.5:
                        regressions += 1
            regression_rate = float(regressions / transitions) if transitions > 0 else None
            regression_count = float(regressions) if transitions > 0 else None

            k = (dataset, model, int(trace_index), student_short)
            per_key[k] = {
                "dataset": dataset,
                "model": model,
                "trace_index": int(trace_index),
                "student": student_short,
                "pu_avg_correctness": avg_correct,
                "pu_linearity_mse": linearity_mse,
                "pu_linearity_r2": linearity_r2,
                "pu_regression_rate": regression_rate,
                "pu_regression_count": regression_count,
            }

        def _dataset_models(dataset: str) -> List[str]:
            curm = conn.cursor()
            curm.execute(
                """
                SELECT DISTINCT model
                FROM traces
                WHERE dataset = ?
                ORDER BY model
                """,
                (dataset,),
            )
            return [canonical_model_name(r[0]) for r in curm.fetchall() if r and r[0] is not None]

        for (table, dataset, student_short) in tables:
            if want_students is not None and student_short not in want_students:
                continue

            max_score = _dataset_max_score(dataset)
            models_seen: set = set()

            if max_traces_per_table is None:
                # Order matches the table index, avoiding a sort.
                cur = conn.cursor()
                cur.execute(
                    f"""
                    SELECT teacher_model, trace_index, num_steps, score
                    FROM {table}
                    ORDER BY teacher_model, trace_index, num_steps
                    """
                )

                current: Optional[Tuple[str, int]] = None
                total_correct = 0.0
                total_n = 0
                step_sum_norm: Dict[int, float] = {}
                step_sum_correct: Dict[int, float] = {}
                step_n: Dict[int, int] = {}
                for row in cur:
                    model = canonical_model_name(str(row["teacher_model"]))
                    tidx = int(row["trace_index"])
                    step = int(row["num_steps"])
                    score = _safe_float(row["score"])
                    if score is None:
                        continue
                    models_seen.add(model)

                    key = (model, tidx)
                    if current is None:
                        current = key
                    if key != current:
                        flush_trace(
                            dataset=dataset,
                            student_short=student_short,
                            model=current[0],
                            trace_index=current[1],
                            total_correct=total_correct,
                            total_n=total_n,
                            step_sum_norm=step_sum_norm,
                            step_sum_correct=step_sum_correct,
                            step_n=step_n,
                            max_score=max_score,
                        )
                        total_correct = 0.0
                        total_n = 0
                        step_sum_norm = {}
                        step_sum_correct = {}
                        step_n = {}
                        current = key

                    total_n += 1
                    total_correct += float(1.0 if score > 0 else 0.0)
                    step_sum_norm[step] = float(step_sum_norm.get(step, 0.0) + (float(score) / max_score))
                    step_sum_correct[step] = float(step_sum_correct.get(step, 0.0) + (1.0 if score > 0 else 0.0))
                    step_n[step] = int(step_n.get(step, 0) + 1)

                if current is not None:
                    flush_trace(
                        dataset=dataset,
                        student_short=student_short,
                        model=current[0],
                        trace_index=current[1],
                        total_correct=total_correct,
                        total_n=total_n,
                        step_sum_norm=step_sum_norm,
                        step_sum_correct=step_sum_correct,
                        step_n=step_n,
                        max_score=max_score,
                    )

            else:
                # Capped run: take the first few traces per model.
                models = _dataset_models(dataset)
                if not models:
                    models = []
                per_model = int(math.ceil(float(max_traces_per_table) / max(1, len(models))))

                cur = conn.cursor()
                for model in models:
                    cur.execute(
                        f"""
                        SELECT trace_index
                        FROM {table}
                        WHERE teacher_model = ?
                        GROUP BY trace_index
                        ORDER BY trace_index
                        LIMIT ?
                        """,
                        (model, per_model),
                    )
                    idxs = [int(r[0]) for r in cur.fetchall()]
                    if not idxs:
                        continue
                    models_seen.add(model)

                    placeholders = ",".join(["?"] * len(idxs))
                    cur.execute(
                        f"""
                        SELECT teacher_model, trace_index, num_steps, score
                        FROM {table}
                        WHERE teacher_model = ? AND trace_index IN ({placeholders})
                        ORDER BY trace_index, num_steps
                        """,
                        tuple([model] + idxs),
                    )

                    current_idx: Optional[int] = None
                    total_correct = 0.0
                    total_n = 0
                    step_sum_norm: Dict[int, float] = {}
                    step_sum_correct: Dict[int, float] = {}
                    step_n: Dict[int, int] = {}
                    for row in cur:
                        tidx = int(row["trace_index"])
                        step = int(row["num_steps"])
                        score = _safe_float(row["score"])
                        if score is None:
                            continue
                        if current_idx is None:
                            current_idx = tidx
                        if tidx != current_idx:
                            flush_trace(
                                dataset=dataset,
                                student_short=student_short,
                                model=model,
                                trace_index=current_idx,
                                total_correct=total_correct,
                                total_n=total_n,
                                step_sum_norm=step_sum_norm,
                                step_sum_correct=step_sum_correct,
                                step_n=step_n,
                                max_score=max_score,
                            )
                            total_correct = 0.0
                            total_n = 0
                            step_sum_norm = {}
                            step_sum_correct = {}
                            step_n = {}
                            current_idx = tidx

                        total_n += 1
                        total_correct += float(1.0 if score > 0 else 0.0)
                        step_sum_norm[step] = float(step_sum_norm.get(step, 0.0) + (float(score) / max_score))
                        step_sum_correct[step] = float(step_sum_correct.get(step, 0.0) + (1.0 if score > 0 else 0.0))
                        step_n[step] = int(step_n.get(step, 0) + 1)

                    if current_idx is not None:
                        flush_trace(
                            dataset=dataset,
                            student_short=student_short,
                            model=model,
                            trace_index=current_idx,
                            total_correct=total_correct,
                            total_n=total_n,
                            step_sum_norm=step_sum_norm,
                            step_sum_correct=step_sum_correct,
                            step_n=step_n,
                            max_score=max_score,
                        )

            n_traces = len([k for k in per_key.keys() if k[0] == dataset and k[3] == student_short])
            if max_traces_per_table is not None:
                logger.info(
                    f"Processed PU table {table}: traces_capped={max_traces_per_table} traces={n_traces} models_seen~={len(models_seen)}"
                )
            else:
                logger.info(f"Processed PU table {table}: traces={n_traces}")

        if not per_key:
            logger.warning("No PU rows computed")
            return pd.DataFrame(
                columns=[
                    "dataset",
                    "model",
                    "trace_index",
                    "pu_avg_correctness",
                    "pu_linearity_mse",
                    "pu_linearity_r2",
                    "pu_regression_rate",
                    "pu_regression_count",
                ]
            )  # type: ignore

        df_student = pd.DataFrame(list(per_key.values()))
        if return_student_rows:
            return df_student

        if pu_student == "phi":
            df = df_student.drop(columns=["student"], errors="ignore")
            return df

        # Average across students (one row per trace).
        df = df_student.groupby(["dataset", "model", "trace_index"], as_index=False).mean(numeric_only=True)
        return df

    finally:
        conn.close()


def load_redundancy_fraction(
    db_path: str,
    *,
    logger: logging.Logger,
    threshold: float,
) -> pd.DataFrame:
    """Compute redundancy fraction per trace from redundancy_per_step blobs."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT dataset, model, trace_index, redundancy_per_step, redundancy_score
            FROM redundancy_metrics
            """
        )
        rows: List[Dict[str, Any]] = []
        n = 0
        for r in cur:
            blob = r["redundancy_per_step"]
            fallback_score = _safe_float(r["redundancy_score"])
            try:
                if blob is None:
                    raise ValueError("missing per-step blob")
                txt = zlib.decompress(blob).decode("utf-8")
                arr = json.loads(txt)
                if not isinstance(arr, list) or len(arr) == 0:
                    frac = None
                    src = "per_step"
                else:
                    vals = [float(x) for x in arr if _safe_float(x) is not None]
                    if not vals:
                        frac = None
                        src = "per_step"
                    else:
                        frac = float(sum(1 for v in vals if v >= threshold) / len(vals))
                        src = "per_step"
            except Exception:
                # Fall back to the stored redundancy_score, which may use a different threshold.
                frac = float(fallback_score) if fallback_score is not None else None
                src = "score" if fallback_score is not None else "missing"

            rows.append(
                {
                    "dataset": str(r["dataset"]),
                    "model": canonical_model_name(str(r["model"])),
                    "trace_index": int(r["trace_index"]),
                    "red_frac": frac,
                    "red_frac_source": src,
                }
            )
            n += 1
            if n % 20000 == 0:
                logger.info(f"  redundancy rows processed: {n}")

        df = pd.DataFrame(rows)
        logger.info(f"Loaded redundancy fractions: rows={len(df)}")
        return df
    finally:
        conn.close()


def load_redundancy_elbow(
    db_path: str,
    *,
    logger: logging.Logger,
    thresholds: Sequence[float],
) -> pd.DataFrame:
    """Compute mean redundancy fraction across all traces for multiple thresholds."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        cur.execute("SELECT dataset, model, trace_index, redundancy_per_step FROM redundancy_metrics")

        # Prepare accumulators: (dataset, threshold) -> (sum_frac, n)
        acc: Dict[Tuple[str, float], Tuple[float, int]] = {}

        n = 0
        for r in cur:
            blob = r["redundancy_per_step"]
            if blob is None:
                continue
            try:
                txt = zlib.decompress(blob).decode("utf-8")
                arr = json.loads(txt)
                if not isinstance(arr, list) or len(arr) == 0:
                    continue
                vals = [float(x) for x in arr if _safe_float(x) is not None]
                if not vals:
                    continue
            except Exception:
                continue

            dataset = str(r["dataset"])
            denom = len(vals)
            vals_sorted = sorted(vals)

            for th in thresholds:
                # Count values >= th by binary search.
                import bisect

                idx = bisect.bisect_left(vals_sorted, th)
                frac = float((denom - idx) / denom)
                s, k = acc.get((dataset, float(th)), (0.0, 0))
                acc[(dataset, float(th))] = (s + frac, k + 1)

            n += 1
            if n % 20000 == 0:
                logger.info(f"  elbow rows processed: {n}")

        rows = []
        for (ds, th), (s, k) in acc.items():
            rows.append({"dataset": ds, "threshold": float(th), "mean_red_frac": float(s / k) if k else None, "n": int(k)})

        df = pd.DataFrame(rows)
        return df
    finally:
        conn.close()


def load_redundancy_elbow_by_model(
    db_path: str,
    *,
    logger: logging.Logger,
    thresholds: Sequence[float],
) -> pd.DataFrame:
    """Compute mean redundancy fraction across all traces for multiple thresholds, grouped by model.

    Returns columns: model, threshold, mean_red_frac, n
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        cur.execute("SELECT model, redundancy_per_step FROM redundancy_metrics")

        # Prepare accumulators: (model, threshold) -> (sum_frac, n)
        acc: Dict[Tuple[str, float], Tuple[float, int]] = {}

        n = 0
        for r in cur:
            blob = r["redundancy_per_step"]
            if blob is None:
                continue
            try:
                txt = zlib.decompress(blob).decode("utf-8")
                arr = json.loads(txt)
                if not isinstance(arr, list) or len(arr) == 0:
                    continue
                vals = [float(x) for x in arr if _safe_float(x) is not None]
                if not vals:
                    continue
            except Exception:
                continue

            model = canonical_model_name(str(r["model"]))
            denom = len(vals)
            vals_sorted = sorted(vals)

            import bisect

            for th in thresholds:
                idx = bisect.bisect_left(vals_sorted, th)
                frac = float((denom - idx) / denom)
                s, k = acc.get((model, float(th)), (0.0, 0))
                acc[(model, float(th))] = (s + frac, k + 1)

            n += 1
            if n % 20000 == 0:
                logger.info(f"  elbow-by-model rows processed: {n}")

        rows = []
        for (m, th), (s, k) in acc.items():
            rows.append({"model": m, "threshold": float(th), "mean_red_frac": float(s / k) if k else None, "n": int(k)})

        return pd.DataFrame(rows)
    finally:
        conn.close()


def build_dataset_model_aggregates(df_trace: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-trace table to per (dataset, model) means."""
    agg = (
        df_trace.groupby(["dataset", "model"], as_index=False)
        .agg(
            n_traces=("trace_index", "count"),
            accuracy=("trace_correct", "mean"),
            eff_token_length=("token_count", "mean"),
            red_frac=("red_frac", "mean"),
            bt_steps=("bt_steps", "mean"),
            pu_avg_correctness=("pu_avg_correctness", "mean"),
            pu_linearity_mse=("pu_linearity_mse", "mean"),
            pu_linearity_r2=("pu_linearity_r2", "mean"),
            pu_regression_rate=("pu_regression_rate", "mean"),
            pu_regression_count=("pu_regression_count", "mean"),
        )
        .copy()
    )
    return agg


def compute_rank_tables(
    df_dm: pd.DataFrame,
    *,
    logger: logging.Logger,
    metrics: Dict[str, Dict[str, Any]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-dataset ranks and rank-points, and per-model rank-points averaged across datasets."""
    df = df_dm.copy()

    for key, cfg in metrics.items():
        col = str(cfg["col"])
        hb = bool(cfg["higher_better"])
        df[f"rank__{key}"] = _rank_within_dataset(df, value_col=col, higher_better=hb)
        df[f"pts__{key}"] = _rank_points_within_dataset(df, value_col=col, higher_better=hb)

    avg = df.groupby("model", as_index=False).agg(**{f"avg_pts__{k}": (f"pts__{k}", "mean") for k in metrics.keys()})

    # Global rank per metric from the averaged points.
    for key in metrics.keys():
        c = f"avg_pts__{key}"
        avg[f"rank__avg_pts__{key}"] = avg[c].rank(ascending=False, method="average", na_option="bottom")

    logger.info(f"Computed rank tables (points-based): per-dataset rows={len(df)}, avg rows={len(avg)}")
    return df, avg


def compute_aggregated_ranking(
    df_dm: pd.DataFrame,
    *,
    logger: logging.Logger,
    weights: Dict[str, float],
    pu_subweights: Dict[str, float],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute the weighted rank-points leaderboard score.

    Within each dataset, every metric becomes rank-points (best = 1, missing = 0); TU points are a
    weighted sum of its submetrics, and the dataset score is a weighted sum over categories (weights
    normalized globally). A model's overall score is the mean of its per-dataset scores.
    """
    df = df_dm.copy()

    pu_subs = {
        "pu_avg_correctness": {"col": "pu_avg_correctness", "higher_better": True},
        "pu_linearity_r2": {"col": "pu_linearity_r2", "higher_better": True},
        "pu_regression_rate": {"col": "pu_regression_rate", "higher_better": False},
    }


    for name, cfg in pu_subs.items():
        df[f"pts__{name}"] = _rank_points_within_dataset(df, value_col=str(cfg["col"]), higher_better=bool(cfg["higher_better"]))

    # TU points: globally normalized subweights; missing submetrics score 0.
    pu_w_norm = _normalize_positive_weights(pu_subweights)
    df["pu_score"] = (
        pu_w_norm.get("pu_avg_correctness", 0.0) * df["pts__pu_avg_correctness"]
        + pu_w_norm.get("pu_linearity_r2", 0.0) * df["pts__pu_linearity_r2"]
        + pu_w_norm.get("pu_regression_rate", 0.0) * df["pts__pu_regression_rate"]
    )

    df["eff_score"] = _rank_points_within_dataset(df, value_col="eff_token_length", higher_better=False)
    df["red_score"] = _rank_points_within_dataset(df, value_col="red_frac", higher_better=False)
    df["bt_score"] = _rank_points_within_dataset(df, value_col="bt_steps", higher_better=False)
    df["acc_score"] = _rank_points_within_dataset(df, value_col="accuracy", higher_better=True)

    # Category weights are normalized once, not per row.
    w_norm = _normalize_positive_weights(
        {
            "accuracy": weights.get("accuracy", 0.0),
            "pu": weights.get("pu", 0.0),
            "efficiency": weights.get("efficiency", 0.0),
            "redundancy": weights.get("redundancy", 0.0),
            "backtracking": weights.get("backtracking", 0.0),
        }
    )

    df["contrib__acc"] = float(w_norm.get("accuracy", 0.0)) * df["acc_score"]
    df["contrib__pu"] = float(w_norm.get("pu", 0.0)) * df["pu_score"]
    df["contrib__eff"] = float(w_norm.get("efficiency", 0.0)) * df["eff_score"]
    df["contrib__red"] = float(w_norm.get("redundancy", 0.0)) * df["red_score"]
    df["contrib__bt"] = float(w_norm.get("backtracking", 0.0)) * df["bt_score"]

    df["agg_score"] = df[["contrib__acc", "contrib__pu", "contrib__eff", "contrib__red", "contrib__bt"]].sum(axis=1)

    # Per-dataset rank, for inspection only.
    df["rank__agg"] = _rank_within_dataset(df, value_col="agg_score", higher_better=True)

    avg = df.groupby("model", as_index=False).agg(
        agg_score_mean=("agg_score", "mean"),
        pu_score_mean=("pu_score", "mean"),
        tu_first_order_score_mean=("pts__pu_avg_correctness", "mean"),
        tu_second_order_score_mean=("pts__pu_linearity_r2", "mean"),
        tu_regression_score_mean=("pts__pu_regression_rate", "mean"),
        eff_score_mean=("eff_score", "mean"),
        red_score_mean=("red_score", "mean"),
        bt_score_mean=("bt_score", "mean"),
        acc_score_mean=("acc_score", "mean"),
        contrib__pu_mean=("contrib__pu", "mean"),
        contrib__eff_mean=("contrib__eff", "mean"),
        contrib__red_mean=("contrib__red", "mean"),
        contrib__bt_mean=("contrib__bt", "mean"),
        contrib__acc_mean=("contrib__acc", "mean"),
    )

    # Overall rank: higher agg_score_mean is better.
    avg["avg_rank__agg"] = avg["agg_score_mean"].rank(ascending=False, method="average", na_option="bottom")

    logger.info(f"Computed aggregated ranking (widget-matched): rows={len(df)}, avg rows={len(avg)}")
    return df, avg


def kendalls_tau_rank_stability(df_dm: pd.DataFrame, *, metric_col: str, higher_better: bool) -> pd.DataFrame:
    """Compute Kendall's tau between each dataset's ranking and the cross-dataset average ranking."""
    from scipy.stats import kendalltau

    df = df_dm.copy()

    # Per-dataset ranks
    df["rank_ds"] = _rank_within_dataset(df, value_col=metric_col, higher_better=higher_better)

    # Average rank across datasets (reference)
    ref = df.groupby("model", as_index=False).agg(ref_rank=("rank_ds", "mean"))

    out_rows = []
    for ds, g in df.groupby("dataset"):
        sub = g.merge(ref, on="model", how="inner")
        # Align on common models
        if len(sub) < 3:
            tau = None
        else:
            tau = float(kendalltau(sub["rank_ds"].to_numpy(), sub["ref_rank"].to_numpy()).correlation)
        out_rows.append({"dataset": ds, "kendall_tau": tau, "n_models": int(len(sub))})

    return pd.DataFrame(out_rows).sort_values("kendall_tau", ascending=False, na_position="last")



def plot_scatter_pu_vs_rm(
    df_dm: pd.DataFrame,
    df_rm_dm: pd.DataFrame,
    *,
    model_colors: Dict[str, str],
    out_dir: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
    logger: logging.Logger,
) -> None:
    pu_metrics = [
        ("pu_avg_correctness", "PU Avg Correct"),
        ("pu_linearity_r2", "PU SOTU (Hazard Entropy)"),
        ("pu_regression_rate", "PU Regression Rate"),
    ]

    rm_cols = [c for c in df_rm_dm.columns if c.startswith("rm::")]
    if not rm_cols:
        logger.warning("No RM columns found for scatter plots")
        return

    marker_by_ds = {"math": "o", "gpqa": "s", "connections": "^"}

    merged = df_dm.merge(df_rm_dm, on=["dataset", "model"], how="inner")
    # Correct traces only.
    merged = merged[merged["accuracy"] == 1.0].copy()

    for rm in rm_cols:
        for pu_col, pu_label in pu_metrics:
            sub = merged[["dataset", "model", pu_col, rm]].dropna()
            if len(sub) < 5:
                continue

            fig, ax = plt.subplots(figsize=(10.5, 7.5))

            for ds, g in sub.groupby("dataset"):
                m = marker_by_ds.get(str(ds).lower(), "o")
                xs = g[rm].to_numpy(dtype=float)
                ys = g[pu_col].to_numpy(dtype=float)
                colors = [get_model_color(str(mm), model_colors) for mm in g["model"].tolist()]
                ax.scatter(xs, ys, c=colors, marker=m, s=55, edgecolors="black", linewidths=0.3, alpha=0.9, label=str(ds))

            ax.set_xlabel(rm)
            ax.set_ylabel(pu_label)
            _apply_fonts(ax, title=f"{pu_label} vs {rm}", title_fp=title_fp, axis_fp=axis_fp)
            ax.grid(True, alpha=0.25)
            ax.legend(title="Dataset", frameon=True)

            out_base = osp.join(out_dir, "scatter_pu_vs_rm", f"scatter__{pu_col}__{rm.replace('::','__')}")
            _save_fig(fig, out_base)


def compute_rm_rank_points(df_rm_dm: pd.DataFrame, *, logger: logging.Logger) -> pd.DataFrame:
    """Per-model reward-model rank-points (higher RM is better), averaged across datasets."""
    rm_cols = [c for c in df_rm_dm.columns if c.startswith("rm::")]
    if not rm_cols or df_rm_dm.empty:
        return pd.DataFrame(columns=["model"])  # type: ignore

    parts: List[pd.DataFrame] = []
    for rm_col in rm_cols:
        tmp = df_rm_dm[["dataset", "model", rm_col]].dropna(subset=[rm_col]).copy()
        if tmp.empty:
            continue
        tmp["pts"] = _rank_points_within_dataset(tmp, value_col=rm_col, higher_better=True)
        safe = rm_col.replace("rm::", "")
        parts.append(tmp[["dataset", "model", "pts"]].rename(columns={"pts": f"rm_pts__{safe}"}))

    if not parts:
        return pd.DataFrame(columns=["model"])  # type: ignore

    # Merge per-dataset points cols together
    merged = parts[0]
    for p in parts[1:]:
        merged = merged.merge(p, on=["dataset", "model"], how="outer")

    agg_dict = {c: (c, "mean") for c in merged.columns if c.startswith("rm_pts__")}
    df_avg = merged.groupby("model", as_index=False).agg(**{k.replace("rm_pts__", "rm_score_mean__"): v for k, v in agg_dict.items()})

    logger.info(f"Computed RM rank-points means: models={len(df_avg)}, metrics={len(agg_dict)}")
    return df_avg


def plot_rm_correlations(
    df_agg_avg: pd.DataFrame,
    df_rm_scores: pd.DataFrame,
    *,
    out_dir: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
    logger: logging.Logger,
) -> pd.DataFrame:
    """Correlate RM rank-points with leaderboard components; writes a CSV/JSON table and a bar plot."""
    if df_rm_scores.empty:
        logger.warning("No RM score means available for correlation plots")
        return pd.DataFrame()

    df = df_agg_avg.merge(df_rm_scores, on="model", how="left")
    rm_cols = [c for c in df.columns if c.startswith("rm_score_mean__")]
    if not rm_cols:
        return pd.DataFrame()

    try:
        from scipy.stats import pearsonr, spearmanr
    except Exception:
        pearsonr = None  # type: ignore
        spearmanr = None  # type: ignore

    targets = [
        ("overall", "agg_score_mean"),
        ("pu", "pu_score_mean"),
        ("eff", "eff_score_mean"),
        ("bt", "bt_score_mean"),
        ("red", "red_score_mean"),
        ("acc", "acc_score_mean"),
    ]

    rows: List[Dict[str, Any]] = []
    for rm in rm_cols:
        for tname, tcol in targets:
            sub = df[[rm, tcol]].dropna()
            n = int(len(sub))
            if n < 3:
                continue
            x = sub[rm].astype(float).to_numpy()
            y = sub[tcol].astype(float).to_numpy()
            if spearmanr is not None:
                sr = spearmanr(x, y).correlation
            else:
                sr = float(pd.Series(x).corr(pd.Series(y), method="spearman"))
            if pearsonr is not None:
                pr = pearsonr(x, y).statistic
            else:
                pr = float(pd.Series(x).corr(pd.Series(y), method="pearson"))
            rows.append(
                {
                    "rm_metric": rm,
                    "target": tname,
                    "n_models": n,
                    "spearman_r": float(sr) if sr is not None else None,
                    "pearson_r": float(pr) if pr is not None else None,
                    "r2": _linear_r2(x, y),
                }
            )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    os.makedirs(out_dir, exist_ok=True)
    out.to_csv(osp.join(out_dir, "rm_correlations.csv"), index=False)
    with open(osp.join(out_dir, "rm_correlations.json"), "w") as f:
        json.dump(out.to_dict(orient="records"), f, indent=2)

    sub = out[out["target"] == "overall"].dropna(subset=["spearman_r"]).copy()
    if not sub.empty:
        sub = sub.sort_values("spearman_r", ascending=True)
        fig, ax = plt.subplots(figsize=(11, max(4.5, 0.35 * len(sub))))
        ax.barh(sub["rm_metric"].str.replace("rm_score_mean__", ""), sub["spearman_r"], color="#72B7B2", alpha=0.9)
        ax.set_xlabel("Spearman correlation with Overall")
        _apply_fonts(ax, title="Reward Model Correlation vs Overall", title_fp=title_fp, axis_fp=axis_fp)
        ax.grid(axis="x", alpha=0.2)
        _save_fig(fig, osp.join(out_dir, "rm_corr__spearman_vs_overall"))

    return out


def plot_metric_rank_bars(
    df_avg_ranks: pd.DataFrame,
    *,
    metric_key: str,
    title: str,
    model_colors: Dict[str, str],
    out_path_base: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
) -> None:
    col = f"avg_pts__{metric_key}"
    sub = df_avg_ranks[["model", col]].dropna().copy()
    if sub.empty:
        return

    sub = sub[~sub["model"].astype(str).map(_is_excluded_model)].copy()
    if sub.empty:
        return

    # Higher points are better
    sub = sub.sort_values(col, ascending=False)

    # Single-column width; height scales with the number of models.
    fig, ax = plt.subplots(figsize=(3.25, max(2.2, 0.22 * len(sub) + 0.8)))
    y = np.arange(len(sub))
    bar_colors = [get_model_color(str(m), model_colors) for m in sub["model"].tolist()]
    ax.barh(
        y,
        sub[col].to_numpy(),
        color=bar_colors,
        alpha=0.9,
        edgecolor="white",
        linewidth=0.7,
    )
    ax.set_yticks(y)
    ax.set_yticklabels([_display_model_name_no_provider(str(m)) for m in sub["model"].tolist()])
    ax.invert_yaxis()
    ax.set_xlabel("Avg rank-points")
    ax.tick_params(axis="y", labelsize=7)
    ax.tick_params(axis="x", labelsize=7)
    _apply_fonts(ax, title=title, title_fp=title_fp, axis_fp=axis_fp)
    ax.grid(axis="x", alpha=0.2)

    _save_fig(fig, out_path_base)


def _build_metric_panel_tables(
    *,
    df_dm_trace: pd.DataFrame,
    df_dm_pu: pd.DataFrame,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build long-form per-dataset and pooled tables for the 6-panel plot.

    Pooled rows include per-dataset segment lengths that sum to pooled_mean.
    """
    # Content metrics (length, backtracking, redundancy) come from per-trace aggregates;
    # TU metrics (FOTU, SOTU, RR) come from the pre-computed leaderboard cache.
    cols_needed = [
        "dataset",
        "model",
        "n_traces",
        "eff_token_length",
        "bt_steps",
        "red_frac",
    ]
    dm_t = df_dm_trace[[c for c in cols_needed if c in df_dm_trace.columns]].copy()
    if dm_t.empty:
        return pd.DataFrame(), pd.DataFrame()

    pu_cols = [
        "dataset",
        "model",
        "pu_avg_correctness",
        "pu_linearity_r2",
        "pu_regression_rate",
    ]
    dm_pu = df_dm_pu[[c for c in pu_cols if c in df_dm_pu.columns]].copy()
    if dm_pu.empty:
        logger.warning("Metric panels: df_dm_pu missing TU columns; falling back to df_dm_trace TU columns (may drift from cache-backed TU)")
        dm_pu = df_dm_trace[[c for c in ["dataset", "model", "pu_avg_correctness", "pu_linearity_r2", "pu_regression_rate"] if c in df_dm_trace.columns]].copy()

    # Attach n_traces for panel annotations/weighting.
    if "n_traces" not in dm_pu.columns and "n_traces" in dm_t.columns:
        dm_pu = dm_pu.merge(dm_t[["dataset", "model", "n_traces"]], on=["dataset", "model"], how="left")
    if "n_traces" not in dm_pu.columns:
        dm_pu["n_traces"] = 0

    # Long per-dataset stats
    ds_rows: List[Dict[str, Any]] = []

    def add_ds_rows(df: pd.DataFrame, mapping: Dict[str, str]) -> None:
        for metric_key, col in mapping.items():
            if col not in df.columns:
                continue
            sub = df[["dataset", "model", "n_traces", col]].copy()
            sub = sub.rename(columns={col: "mean_value"})
            sub["metric_key"] = metric_key
            ds_rows.extend(sub.to_dict(orient="records"))

    # Content metrics from per-trace aggregates.
    add_ds_rows(
        dm_t,
        {
            "eff_token_length": "eff_token_length",
            "bt_steps": "bt_steps",
            "red_frac": "red_frac",
        },
    )

    add_ds_rows(
        dm_pu,
        {
            "pu_avg_correctness": "pu_avg_correctness",
            "pu_linearity_r2": "pu_linearity_r2",
            "pu_regression_rate": "pu_regression_rate",
        },
    )

    df_ds = pd.DataFrame(ds_rows)
    if df_ds.empty:
        return df_ds, pd.DataFrame()

    df_ds["n_traces"] = pd.to_numeric(df_ds["n_traces"], errors="coerce").fillna(0).astype(int)
    df_ds["mean_value"] = pd.to_numeric(df_ds["mean_value"], errors="coerce")

    # Range check on regression rates.
    reg = df_ds[df_ds["metric_key"] == "pu_regression_rate"]["mean_value"]
    if reg.empty or pd.to_numeric(reg, errors="coerce").notna().sum() == 0:
        logger.warning("Ranking TU regressions are missing (pu_regression_rate all-null) in per-trace aggregates")

    # Aggregate pooled means per model, per metric
    agg_rows: List[Dict[str, Any]] = []
    datasets = ["math", "gpqa", "connections"]
    for metric_key, g in df_ds.groupby("metric_key"):
        for model, gg in g.groupby("model"):
            # Keep only known datasets
            gg2 = gg[gg["dataset"].astype(str).isin(datasets)].copy()
            if gg2.empty:
                continue
            n_total = int(gg2["n_traces"].sum())
            if n_total <= 0:
                continue

            pooled = float((gg2["mean_value"] * gg2["n_traces"]).sum() / n_total)

            # Segment contributions: mean_ds * weight_ds, sum equals pooled.
            seg = {ds: 0.0 for ds in datasets}
            for _, r in gg2.iterrows():
                ds = str(r["dataset"])
                n = int(r["n_traces"])
                mv = r["mean_value"]
                if ds in seg and mv is not None and not (isinstance(mv, float) and np.isnan(mv)):
                    seg[ds] = float(mv) * (float(n) / float(n_total))

            agg_rows.append(
                {
                    "metric_key": metric_key,
                    "model": model,
                    "pooled_mean": pooled,
                    "n_total": n_total,
                    "segment_math": float(seg.get("math", 0.0)),
                    "segment_gpqa": float(seg.get("gpqa", 0.0)),
                    "segment_connections": float(seg.get("connections", 0.0)),
                }
            )

    df_agg = pd.DataFrame(agg_rows)
    return df_ds, df_agg


def plot_ranking_metric_panels(
    df_ds: pd.DataFrame,
    df_agg: pd.DataFrame,
    *,
    model_colors: Dict[str, str],
    out_path_base: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
) -> None:
    """Plot one row of 6 horizontal bar panels with dataset-hatched segments and a shared model order (by token length)."""
    if df_ds.empty or df_agg.empty:
        return
    from matplotlib.patches import Patch

    cfgs = [
        # (metric_key, title, higher_better, format_kind, plot_scale)
        ("eff_token_length", r"Token length ($\downarrow$)", False, "int", 1.0),
        ("bt_steps", r"# backtracks ($\downarrow$)", False, "float2", 1.0),
        ("red_frac", r"% redundancies ($\downarrow$)", False, "pct1", 100.0),
        ("pu_avg_correctness", r"First-Order TU ($\uparrow$)", True, "pct1", 100.0),
        ("pu_linearity_r2", r"Second-Order TU Hazard Entropy ($\uparrow$)", True, "pct1", 100.0),
        ("pu_regression_rate", r"Regression rate ($\downarrow$)", False, "pct1", 100.0),
    ]

    hatch_by_ds = {"math": None, "gpqa": None, "connections": None}
    ds_order = ["math", "gpqa", "connections"]

    # Fixed model ordering from efficiency (lower is better).
    base = df_agg[df_agg["metric_key"] == "eff_token_length"].copy()
    if base.empty:
        return
    base = base.sort_values("pooled_mean", ascending=True)
    models = base["model"].astype(str).tolist()
    if not models:
        return

    n_models = len(models)

    def format_value(v: float, kind: str) -> str:
        if kind == "int":
            return f"{int(round(float(v)))}"
        if kind == "float2":
            return f"{float(v):.2f}"
        if kind == "pct1":
            return f"{100.0 * float(v):.1f}%"
        return f"{float(v):.3f}"

    y = np.arange(n_models)
    fig_h = max(2.35, 0.18 * n_models + 0.60)
    fig_w = 12.6
    fig, axes = plt.subplots(
        nrows=1,
        ncols=6,
        figsize=(fig_w, fig_h),
        gridspec_kw={"wspace": 0.14},
        sharex=False,
        # sharey=False: with shared y, hiding labels on other panels also clears the left panel in SVG.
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
            vals = pd.to_numeric(sub_agg[seg_col], errors="coerce").fillna(0.0).to_numpy(dtype=float) * float(scale)
            colors = [get_model_color(m, model_colors) for m in models]
            ax.barh(
                y,
                vals,
                left=left,
                color=colors,
                alpha=0.9,
                edgecolor="white",
                linewidth=0.7,
                hatch=hatch_by_ds.get(ds),
            )
            left = left + vals

        ax.set_yticks(y)
        if i == 0:
            # Provider-truncated labels on the far-left panel only.
            ax.set_yticklabels([_display_model_name_no_provider(m) for m in models])
            ax.tick_params(axis="y", labelsize=7, labelleft=True, left=True)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", left=False, labelleft=False)

        # Match y-limits/ticks across panels for alignment.
        ax.set_ylim(-0.5, float(n_models) - 0.5)

        ax.invert_yaxis()

        ax.set_xlabel("")
        ax.set_xticks([])
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.grid(False)

        # Box each subplot for readability.
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
            spine.set_edgecolor("#444444")

        # Value annotations (total pooled)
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

        _apply_fonts(ax, title="", title_fp=title_fp, axis_fp=axis_fp)
        ax.set_title(title, fontsize=8, pad=6, fontproperties=axis_fp)

    # Keep spacing consistent; avoid bbox_inches="tight" which changes geometry.
    # Leave enough room for model labels on the far-left panel.
    fig.subplots_adjust(left=0.26, right=0.995, bottom=0.08, top=0.90, wspace=0.14)
    _save_fig(fig, out_path_base, tight=False, rasterize_svg=True)

    # No standalone legend exports.


def plot_aggregated_ranking_stacked(
    df_agg_avg: pd.DataFrame,
    *,
    weights: Dict[str, float],
    out_path_base: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
) -> None:
    sub = df_agg_avg.dropna(subset=["avg_rank__agg"]).copy()
    if sub.empty:
        return

    sub = sub[~sub["model"].astype(str).map(_is_excluded_model)].copy()
    if sub.empty:
        return

    sub = sub.sort_values("avg_rank__agg", ascending=True)

    # Contributions are already weighted by globally-normalized category weights.
    cats = [
        ("TU", "contrib__pu_mean", "///"),
        ("Efficiency", "contrib__eff_mean", "\\\\"),
        ("Backtracking", "contrib__bt_mean", "xxx"),
        ("Redundancy", "contrib__red_mean", "..."),
        ("Accuracy", "contrib__acc_mean", "++"),
    ]

    # Same short labels as the rank tables.
    labels = [_paper_short_name(str(m)) for m in sub["model"].tolist()]
    y = np.arange(len(sub))

    # Single-column width; height scales with the number of models.
    fig, ax = plt.subplots(figsize=(3.25, max(2.6, 0.26 * len(sub) + 1.0)))
    left = np.zeros(len(sub), dtype=float)

    # Keep each model's color consistent; differentiate categories by hatch.
    project_root = Path(__file__).resolve().parent.parent.parent
    app_db_path = str(project_root / "src" / "viz" / "app_db.py")
    model_color_map = _load_model_colors_from_app_db(app_db_path, logger=logging.getLogger(__name__))
    model_colors = [get_model_color(m, model_color_map) for m in sub["model"].tolist()]

    for name, col, hatch in cats:
        vals = sub[col].fillna(0.0).to_numpy(dtype=float)
        ax.barh(
            y,
            vals,
            left=left,
            color=model_colors,
            alpha=0.9,
            edgecolor="white",
            linewidth=0.8,
            hatch=hatch,
            label=name,
        )
        left = left + vals

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Avg weighted contrib")
    ax.tick_params(axis="y", labelsize=7)
    ax.tick_params(axis="x", labelsize=7)
    _apply_fonts(ax, title="overall rankings", title_fp=title_fp, axis_fp=axis_fp)
    ax.grid(axis="x", alpha=0.2)
    # No in-plot legend.

    _save_fig(fig, out_path_base, rasterize_svg=True)


def plot_rank_progression_bump(
    df_dm: pd.DataFrame,
    df_agg_avg: pd.DataFrame,
    *,
    top_k: int,
    out_path_base: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
    model_colors: Dict[str, str],
) -> None:
    """Bump chart of each model's global rank per category (from rank-points averaged across datasets)."""

    cats: List[Tuple[str, str]] = [
        ("Accuracy", "acc_score_mean"),
        ("First-Order TU", "tu_first_order_score_mean"),
        ("Second-Order TU", "tu_second_order_score_mean"),
        ("Regression rate", "tu_regression_score_mean"),
    ]

    # If RM rank-points were computed, include them as intermediate waypoints.
    rm_cols = [c for c in df_agg_avg.columns if c.startswith("rm_score_mean__")]
    for c in sorted(rm_cols):
        short = c.replace("rm_score_mean__", "RM:")
        cats.append((short, c))

    cats.extend(
        [
            ("Efficiency", "eff_score_mean"),
            ("Backtracking", "bt_score_mean"),
            ("Redundancy", "red_score_mean"),
            ("Overall", "agg_score_mean"),
        ]
    )
    # Plot and label all models.
    all_models = (
        df_agg_avg.dropna(subset=["avg_rank__agg"]).sort_values("avg_rank__agg", ascending=True)["model"].tolist()
    )
    label_models = set(all_models)

    # Global ranks for each category, computed over all models.
    df_all = df_agg_avg.copy()
    for cname, col in cats:
        if col not in df_all.columns:
            df_all[col] = np.nan
        df_all[f"rank__{cname}"] = df_all[col].fillna(0.0).rank(ascending=False, method="average", na_option="bottom")

    df_lines = df_all[df_all["model"].isin(all_models)].copy()
    if df_lines.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(cats))

    for _, r in df_lines.iterrows():
        y = [float(r[f"rank__{c[0]}"]) for c in cats]
        color = get_model_color(str(r["model"]), model_colors)
        ax.plot(x, y, marker="o", linewidth=1.6, alpha=0.9, color=color)
        if str(r["model"]) in label_models:
            ax.text(
                x[-1] + 0.05,
                y[-1],
                _display_model_name_compact(str(r["model"])),
                va="center",
                fontsize=9,
                fontproperties=axis_fp,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats])
    ax.set_ylabel("Global Rank (lower is better)")
    ax.invert_yaxis()
    _apply_fonts(ax, title="Rank progression (all models)", title_fp=title_fp, axis_fp=axis_fp)
    ax.grid(True, alpha=0.2)

    _save_fig(fig, out_path_base)


def plot_rank_progression_by_dataset(
    df_dm: pd.DataFrame,
    df_agg_avg: pd.DataFrame,
    *,
    top_k: int,
    metric_key: str,
    out_path_base: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
    model_colors: Dict[str, str],
) -> None:
    """Plot each model's rank across datasets using rank-points (missing values score 0)."""
    # Plot ALL models; only label Top-K for readability.
    all_models = (
        df_agg_avg.dropna(subset=["avg_rank__agg"]).sort_values("avg_rank__agg", ascending=True)["model"].tolist()
    )
    label_models = set(all_models[: max(int(top_k), 0)])

    # Compute rank-points per dataset (missing -> 0)
    datasets = sorted(df_dm["dataset"].unique())
    rows = []
    for m in all_models:
        subm = df_dm[df_dm["model"] == m].copy()
        row = {"model": m}
        for ds in datasets:
            ds_sub = subm[subm["dataset"] == ds]
            if len(ds_sub) > 0 and metric_key in ds_sub.columns:
                higher_better_map = {
                    "accuracy": True,
                    "eff_token_length": False,
                    "bt_steps": False,
                    "red_frac": False,
                    "pu_avg_correctness": True,
                    "pu_linearity_mse": False,
                    "pu_regression_rate": False,
                    "agg_score": True,
                }
                higher_better = bool(higher_better_map.get(metric_key, False))
                ds_full = df_dm[df_dm["dataset"] == ds].copy()
                ds_full["pts"] = _rank_points_within_dataset(ds_full, value_col=metric_key, higher_better=higher_better)
                model_pts = float(ds_full[ds_full["model"] == m]["pts"].iloc[0]) if len(ds_full[ds_full["model"] == m]) > 0 else 0.0
                row[ds] = model_pts
            else:
                row[ds] = 0.0
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(datasets))

    for _, r in df.iterrows():
        y = [float(r.get(ds, 0.0) or 0.0) for ds in datasets]
        color = get_model_color(str(r["model"]), model_colors)
        ax.plot(x, y, marker="o", linewidth=1.6, alpha=0.9, color=color)
        if str(r["model"]) in label_models:
            ax.text(x[-1] + 0.05, y[-1], _display_model_name_compact(str(r["model"])), va="center", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel("Rank-points within dataset (higher is better)")
    _apply_fonts(ax, title=f"Rank progression across datasets (metric={metric_key})", title_fp=title_fp, axis_fp=axis_fp)
    ax.grid(True, alpha=0.2)

    _save_fig(fig, out_path_base)


def plot_rank_progression_pu_students(
    db_path: str,
    df_agg_avg: pd.DataFrame,
    *,
    top_k: int,
    out_path_base: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
    model_colors: Dict[str, str],
    logger: logging.Logger,
) -> None:
    """Plot each teacher's TU rank under each student (rank-points of mean score, averaged across datasets)."""
    import sqlite3

    # Plot ALL models; only label Top-K for readability.
    all_models = (
        df_agg_avg.dropna(subset=["avg_rank__agg"]).sort_values("avg_rank__agg", ascending=True)["model"].tolist()
    )
    label_models = set(all_models[: max(int(top_k), 0)])
    if not all_models:
        return

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT name FROM sqlite_master
            WHERE type='table' AND name LIKE 'pu_%'
              AND name NOT LIKE 'pu_%_bins'
            """
        )
        pu_tables = [r["name"] for r in cursor.fetchall()]

        students = set()
        for tbl in pu_tables:
            parts = tbl.split("_")
            if len(parts) >= 3:
                students.add("_".join(parts[2:]))

        phi_students = [s for s in students if "phi" in s.lower()]
        llama_students = [s for s in students if "llama" in s.lower() and "meta" in s.lower()]

        selected_students: List[str] = []
        if phi_students:
            selected_students.append(phi_students[0])
        if llama_students:
            selected_students.append(llama_students[0])

        if len(selected_students) < 2:
            logger.warning(f"Could not find two students (phi/llama) in PU tables. Found: {students}")
            return

        logger.info(f"Plotting PU rank progression for students: {selected_students}")

        ds_rows: List[Dict[str, Any]] = []
        for dataset in ["math", "gpqa", "connections"]:
            for student in selected_students:
                table_name = f"pu_{dataset}_{student}"
                if table_name not in pu_tables:
                    continue
                cursor.execute(
                    f"""
                    SELECT teacher_model, AVG(score) as mean_score
                    FROM {table_name}
                    GROUP BY teacher_model
                    """
                )
                for r in cursor.fetchall():
                    m = canonical_model_name(str(r["teacher_model"]))
                    if m not in all_models:
                        continue
                    ds_rows.append(
                        {
                            "dataset": dataset,
                            "student": student,
                            "model": m,
                            "mean_score": float(r["mean_score"]) if r["mean_score"] is not None else None,
                        }
                    )

    finally:
        conn.close()

    df_ds = pd.DataFrame(ds_rows)
    if df_ds.empty:
        return

    # Compute rank-points within each (dataset, student)
    pts_parts: List[pd.DataFrame] = []
    for (dataset, student), g in df_ds.groupby(["dataset", "student"], as_index=False):
        gg = g.copy()
        gg["pts"] = _rank_points_within_dataset(gg.assign(dataset=f"{dataset}::{student}"), value_col="mean_score", higher_better=True)
        pts_parts.append(gg[["dataset", "student", "model", "pts"]])
    df_pts = pd.concat(pts_parts, ignore_index=True) if pts_parts else pd.DataFrame()
    if df_pts.empty:
        return

    # Average points across datasets for each (model, student)
    df_student_scores = df_pts.groupby(["model", "student"], as_index=False).agg(pu_points_mean=("pts", "mean"))

    # Global rank per student (higher points are better; missing -> 0 points)
    df_wide = df_student_scores.pivot(index="model", columns="student", values="pu_points_mean").reset_index()
    for student in selected_students:
        if student in df_wide.columns:
            df_wide[f"rank_{student}"] = df_wide[student].fillna(0.0).rank(ascending=False, method="average", na_option="bottom")
        else:
            df_wide[f"rank_{student}"] = np.nan

    fig, ax = plt.subplots(figsize=(10, 7))
    x = np.arange(len(selected_students))

    for _, r in df_wide.iterrows():
        y = [r.get(f"rank_{s}") for s in selected_students]
        if all(v is None or np.isnan(v) for v in y):
            continue
        color = get_model_color(str(r["model"]), model_colors)
        ax.plot(x, y, marker="o", linewidth=1.6, alpha=0.35, color=color)
        if str(r["model"]) in label_models:
            ax.text(x[-1] + 0.05, y[-1], _display_model_name_compact(str(r["model"])), va="center", fontsize=9)

    ax.set_xticks(x)
    short_labels = []
    for s in selected_students:
        if "phi" in s.lower():
            short_labels.append("Phi")
        elif "llama" in s.lower():
            short_labels.append("Llama")
        else:
            short_labels.append(s.replace("_", " ").title())
    ax.set_xticklabels(short_labels)
    ax.set_ylabel("Global PU Rank (rank-points, lower is better)")
    ax.invert_yaxis()
    _apply_fonts(ax, title="PU Rank Progression by Student (All Models)", title_fp=title_fp, axis_fp=axis_fp)
    ax.grid(True, alpha=0.2)

    _save_fig(fig, out_path_base)


def plot_redundancy_elbow(
    df_elbow: pd.DataFrame,
    *,
    out_path_base: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
) -> None:
    if df_elbow.empty:
        return

    fig, ax = plt.subplots(figsize=(10.5, 7))
    for ds, g in df_elbow.groupby("dataset"):
        g = g.sort_values("threshold")
        ax.plot(g["threshold"], g["mean_red_frac"], marker="o", linewidth=2, label=str(ds))

    ax.set_xlabel("Redundancy Threshold")
    ax.set_ylabel("Mean Redundant Fraction")
    _apply_fonts(ax, title="Redundancy Elbow (Mean Redundant Fraction vs Threshold)", title_fp=title_fp, axis_fp=axis_fp)
    ax.grid(True, alpha=0.2)
    ax.legend(title="Dataset", frameon=True)

    _save_fig(fig, out_path_base)


def plot_redundancy_elbow_by_model(
    df_elbow: pd.DataFrame,
    *,
    model_colors: Dict[str, str],
    out_path_base: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
    label_all_models: bool = True,
) -> None:
    if df_elbow.empty:
        return

    fig, ax = plt.subplots(figsize=(11.5, 7.5))
    for model, g in df_elbow.groupby("model"):
        g = g.sort_values("threshold")
        color = get_model_color(str(model), model_colors)
        ax.plot(g["threshold"], g["mean_red_frac"], marker="o", linewidth=1.8, alpha=0.65, color=color)

        if label_all_models:
            try:
                x_last = float(g["threshold"].iloc[-1])
                y_last = float(g["mean_red_frac"].iloc[-1])
                ax.text(
                    x_last + 0.02,
                    y_last,
                    _display_model_name_compact(str(model)),
                    va="center",
                    fontsize=9,
                    fontproperties=axis_fp,
                    color=color,
                )
            except Exception:
                pass

    ax.set_xlabel("Redundancy Threshold")
    ax.set_ylabel("Mean Redundant Fraction")
    ax.set_xlim(0.0, 1.10)
    _apply_fonts(ax, title="Redundancy Elbow by Model (Mean Redundant Fraction vs Threshold)", title_fp=title_fp, axis_fp=axis_fp)
    ax.grid(True, alpha=0.2)

    _save_fig(fig, out_path_base)


def _redundancy_elbow_to_ranks(
    df_elbow_by_model: pd.DataFrame,
    *,
    higher_better: bool,
) -> pd.DataFrame:
    """Convert redundancy elbow values (model, threshold, mean_red_frac) into per-threshold ranks (1 = best)."""
    if df_elbow_by_model.empty:
        return pd.DataFrame(columns=["model", "threshold", "rank"])  # type: ignore

    need = {"model", "threshold", "mean_red_frac"}
    if not need.issubset(set(df_elbow_by_model.columns)):
        return pd.DataFrame(columns=["model", "threshold", "rank"])  # type: ignore

    df = df_elbow_by_model.dropna(subset=["mean_red_frac", "threshold", "model"]).copy()
    if df.empty:
        return pd.DataFrame(columns=["model", "threshold", "rank"])  # type: ignore

    # Wide: models x thresholds.
    wide = df.pivot(index="model", columns="threshold", values="mean_red_frac")
    if wide.empty:
        return pd.DataFrame(columns=["model", "threshold", "rank"])  # type: ignore

    ranks = wide.copy()
    for th in ranks.columns:
        s = ranks[th]
        # 1 = best.
        ranks[th] = s.rank(ascending=not higher_better, method="average", na_option="bottom")

    out = ranks.reset_index().melt(id_vars=["model"], var_name="threshold", value_name="rank")
    out["threshold"] = pd.to_numeric(out["threshold"], errors="coerce")
    out["rank"] = pd.to_numeric(out["rank"], errors="coerce")
    out = out.dropna(subset=["threshold", "rank"]).copy()
    return out


def compute_rank_stability_over_threshold(
    df_rank: pd.DataFrame,
    *,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Kendall tau and mean absolute rank change between adjacent thresholds."""
    if df_rank.empty:
        return pd.DataFrame(
            columns=["threshold_left", "threshold_right", "kendall_tau", "mean_abs_rank_delta", "n_models"]
        )  # type: ignore

    try:
        from scipy.stats import kendalltau
    except Exception:
        kendalltau = None  # type: ignore

    df = df_rank.dropna(subset=["model", "threshold", "rank"]).copy()
    df["threshold"] = pd.to_numeric(df["threshold"], errors="coerce")
    df["rank"] = pd.to_numeric(df["rank"], errors="coerce")
    df = df.dropna(subset=["threshold", "rank"]).copy()
    if df.empty:
        return pd.DataFrame(
            columns=["threshold_left", "threshold_right", "kendall_tau", "mean_abs_rank_delta", "n_models"]
        )  # type: ignore

    wide = df.pivot(index="model", columns="threshold", values="rank")
    thresholds = sorted([float(x) for x in wide.columns if _safe_float(x) is not None])
    if len(thresholds) < 2:
        return pd.DataFrame(
            columns=["threshold_left", "threshold_right", "kendall_tau", "mean_abs_rank_delta", "n_models"]
        )  # type: ignore

    rows: List[Dict[str, Any]] = []
    for a, b in zip(thresholds[:-1], thresholds[1:]):
        ra = wide[a]
        rb = wide[b]
        sub = pd.concat([ra, rb], axis=1, keys=["a", "b"]).dropna()
        n = int(len(sub))
        if n <= 0:
            continue

        mean_abs = float(np.mean(np.abs(sub["a"].to_numpy(dtype=float) - sub["b"].to_numpy(dtype=float))))
        if kendalltau is not None and n >= 3:
            try:
                tau = float(kendalltau(sub["a"].to_numpy(dtype=float), sub["b"].to_numpy(dtype=float)).correlation)
            except Exception:
                tau = None
        else:
            tau = None

        rows.append(
            {
                "threshold_left": float(a),
                "threshold_right": float(b),
                "kendall_tau": tau,
                "mean_abs_rank_delta": mean_abs,
                "n_models": n,
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    logger.info(
        "Redundancy elbow rank stability: segments=%d, mean(mean_abs_rank_delta)=%.3f",
        len(out),
        float(out["mean_abs_rank_delta"].mean()),
    )
    return out


def summarize_stable_threshold_ranges(
    df_stability: pd.DataFrame,
    *,
    max_mean_abs_rank_delta: float,
    min_kendall_tau: Optional[float],
) -> pd.DataFrame:
    """Return contiguous threshold ranges where ranking changes are minimal."""
    if df_stability.empty:
        return pd.DataFrame(columns=["threshold_start", "threshold_end", "n_segments"])  # type: ignore

    df = df_stability.sort_values(["threshold_left", "threshold_right"]).copy()
    ok = df["mean_abs_rank_delta"].astype(float) <= float(max_mean_abs_rank_delta)
    if min_kendall_tau is not None:
        ok = ok & df["kendall_tau"].notna() & (df["kendall_tau"].astype(float) >= float(min_kendall_tau))
    df["stable"] = ok

    ranges: List[Dict[str, Any]] = []
    cur_start = None
    cur_end = None
    cur_n = 0
    for _, r in df.iterrows():
        stable = bool(r.get("stable"))
        left = float(r["threshold_left"])
        right = float(r["threshold_right"])
        if stable:
            if cur_start is None:
                cur_start = left
                cur_end = right
                cur_n = 1
            else:
                # Extend if contiguous.
                if cur_end is not None and abs(left - float(cur_end)) < 1e-9:
                    cur_end = right
                    cur_n += 1
                else:
                    ranges.append({"threshold_start": float(cur_start), "threshold_end": float(cur_end), "n_segments": int(cur_n)})
                    cur_start = left
                    cur_end = right
                    cur_n = 1
        else:
            if cur_start is not None:
                ranges.append({"threshold_start": float(cur_start), "threshold_end": float(cur_end), "n_segments": int(cur_n)})
                cur_start = None
                cur_end = None
                cur_n = 0

    if cur_start is not None:
        ranges.append({"threshold_start": float(cur_start), "threshold_end": float(cur_end), "n_segments": int(cur_n)})

    return pd.DataFrame(ranges)


def plot_redundancy_elbow_rankwise(
    df_elbow_by_model: pd.DataFrame,
    *,
    model_colors: Dict[str, str],
    out_path_base: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
    label_all_models: bool = False,
) -> None:
    """Rankwise redundancy elbow: x=threshold, y=rank by mean_red_frac (lower better)."""
    df_rank = _redundancy_elbow_to_ranks(df_elbow_by_model, higher_better=False)
    if df_rank.empty:
        return

    fig, ax = plt.subplots(figsize=(11.5, 7.5))
    for model, g in df_rank.groupby("model"):
        g = g.sort_values("threshold")
        color = get_model_color(str(model), model_colors)
        ax.plot(g["threshold"], g["rank"], marker="o", linewidth=1.6, alpha=0.65, color=color)

        if label_all_models:
            try:
                x_last = float(g["threshold"].iloc[-1])
                y_last = float(g["rank"].iloc[-1])
                ax.text(
                    x_last + 0.02,
                    y_last,
                    _display_model_name_compact(str(model)),
                    va="center",
                    fontsize=9,
                    fontproperties=axis_fp,
                    color=color,
                )
            except Exception:
                pass

    ax.set_xlabel("Redundancy Threshold")
    ax.set_ylabel("Rank by Mean Redundant Fraction (1=best)")
    ax.set_xlim(0.0, 1.10)
    ax.invert_yaxis()
    _apply_fonts(ax, title="Redundancy Elbow (Rankwise)", title_fp=title_fp, axis_fp=axis_fp)
    ax.grid(True, alpha=0.2)

    _save_fig(fig, out_path_base)


def plot_metric_violins(
    df_trace: pd.DataFrame,
    *,
    metric: str,
    label: str,
    out_path_base: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
) -> None:
    sub = df_trace[["dataset", "model", metric]].dropna().copy()
    if sub.empty:
        return

    sub["model_disp"] = sub["model"].astype(str).map(_display_model_name_compact)

    # Keep models with enough rows
    counts = sub.groupby(["dataset", "model"], as_index=False).size()
    keep_models = set(counts.groupby("model")["size"].sum().sort_values(ascending=False).head(30).index.tolist())
    sub = sub[sub["model"].isin(keep_models)]

    fig, ax = plt.subplots(figsize=(16, 7.5))
    sns.violinplot(
        data=sub,
        x="model_disp",
        y=metric,
        hue="dataset",
        dodge=True,
        cut=0,
        inner="quartile",
        linewidth=0.7,
        ax=ax,
    )

    ax.set_xlabel("Model")
    ax.set_ylabel(label)
    ax.tick_params(axis="x", rotation=60)
    _apply_fonts(ax, title=f"Dataset-Level Divergence: {label}", title_fp=title_fp, axis_fp=axis_fp)
    ax.grid(axis="y", alpha=0.15)
    # loc='best' is slow on dense plots.
    ax.legend(title="Dataset", frameon=True, ncols=3, loc="upper right")
    fig.tight_layout()

    _save_fig(fig, out_path_base)


def plot_kendall_tau_bars(
    df_tau: pd.DataFrame,
    *,
    metric_label: str,
    out_path_base: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
) -> None:
    if df_tau.empty:
        return

    sub = df_tau.dropna(subset=["kendall_tau"]).copy()
    if sub.empty:
        return

    sub = sub.sort_values("kendall_tau", ascending=True)
    fig, ax = plt.subplots(figsize=(10.5, 6))
    ax.barh(sub["dataset"], sub["kendall_tau"], color="#9C755F", alpha=0.85)
    ax.set_xlabel("Kendall's τ vs cross-dataset ranking")
    _apply_fonts(ax, title=f"Dataset-Level Rank Stability: {metric_label}", title_fp=title_fp, axis_fp=axis_fp)
    ax.grid(axis="x", alpha=0.2)

    _save_fig(fig, out_path_base)


def _pareto_frontier_mask_2d(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    maximize_x: bool = True,
    maximize_y: bool = True,
) -> pd.Series:
    """Boolean mask of points on the 2D Pareto frontier (non-dominated points)."""
    sub = df[[x_col, y_col]].copy()
    valid = sub[x_col].notna() & sub[y_col].notna()
    mask = pd.Series(False, index=df.index)
    if valid.sum() == 0:
        return mask

    idxs = df.index[valid].tolist()
    xs = df.loc[idxs, x_col].astype(float).to_numpy()
    ys = df.loc[idxs, y_col].astype(float).to_numpy()

    def better_or_equal(a: float, b: float, *, maximize: bool) -> bool:
        return a >= b if maximize else a <= b

    def strictly_better(a: float, b: float, *, maximize: bool) -> bool:
        return a > b if maximize else a < b

    frontier = np.ones(len(idxs), dtype=bool)
    for i in range(len(idxs)):
        if not frontier[i]:
            continue
        xi, yi = xs[i], ys[i]
        for j in range(len(idxs)):
            if i == j:
                continue
            xj, yj = xs[j], ys[j]
            if better_or_equal(xj, xi, maximize=maximize_x) and better_or_equal(yj, yi, maximize=maximize_y):
                if strictly_better(xj, xi, maximize=maximize_x) or strictly_better(yj, yi, maximize=maximize_y):
                    frontier[i] = False
                    break

    mask.loc[idxs] = frontier
    return mask


def plot_pareto_scatter(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    title: str,
    x_label: str,
    y_label: str,
    out_path_base: str,
    model_colors: Dict[str, str],
    label_top_k: int = 12,
    label_all_models: bool = False,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
) -> None:
    cols = ["model", x_col, y_col]
    has_rank = "avg_rank__agg" in df.columns
    if has_rank:
        cols.append("avg_rank__agg")

    sub = df[cols].dropna(subset=[x_col, y_col]).copy()
    if sub.empty:
        return

    # If overall rank is available, label best overall models. Otherwise, label by y then x.
    if has_rank:
        sub = sub.sort_values("avg_rank__agg", ascending=True, na_position="last")
    else:
        sub = sub.sort_values([y_col, x_col], ascending=[False, False], na_position="last")

    label_models = set(sub["model"].tolist()) if label_all_models else set(sub["model"].head(max(int(label_top_k), 0)).tolist())

    sub["pareto"] = _pareto_frontier_mask_2d(sub, x_col=x_col, y_col=y_col, maximize_x=True, maximize_y=True)

    # Wider to allow an outside legend.
    fig, ax = plt.subplots(figsize=(7.8, 7.4))

    colors = [get_model_color(str(m), model_colors) for m in sub["model"].tolist()]
    ax.scatter(
        sub[x_col].astype(float).to_numpy(),
        sub[y_col].astype(float).to_numpy(),
        c=colors,
        s=155,
        alpha=0.85,
        edgecolors="black",
        linewidths=0.35,
    )

    # Pareto frontier overlay
    frontier = sub[sub["pareto"]].copy()
    if not frontier.empty:
        frontier = frontier.sort_values(x_col, ascending=True)
        ax.plot(
            frontier[x_col].astype(float).to_numpy(),
            frontier[y_col].astype(float).to_numpy(),
            color="black",
            linewidth=3.0,
            alpha=0.75,
            label="Pareto frontier",
        )
        ax.scatter(
            frontier[x_col].astype(float).to_numpy(),
            frontier[y_col].astype(float).to_numpy(),
            s=235,
            facecolors="none",
            edgecolors="black",
            linewidths=1.6,
            alpha=0.9,
        )

    for _, r in sub.iterrows():
        if str(r["model"]) in label_models:
            ax.text(
                float(r[x_col]) + 0.005,
                float(r[y_col]) + 0.005,
                _display_model_name_compact(str(r["model"])),
                fontsize=11.0 if label_all_models else 12.0,
                alpha=0.85 if label_all_models else 0.9,
                fontproperties=axis_fp,
            )

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    _apply_fonts(ax, title=title, title_fp=title_fp, axis_fp=axis_fp)
    ax.grid(True, alpha=0.2)
    if not frontier.empty:
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0.0,
            frameon=False,
        )

    _save_fig(fig, out_path_base)


def plot_rm_tu_correlation_heatmap(
    df_core_trace: pd.DataFrame,
    df_rm_trace: pd.DataFrame,
    df_pu_trace: pd.DataFrame,
    *,
    out_path_base: str,
    title_fp: Optional[font_manager.FontProperties],
    axis_fp: Optional[font_manager.FontProperties],
    logger: logging.Logger,
) -> None:
    """Heatmap of Spearman rho between two reward models and FOTU, SOTU and RR, on all traces and on correct traces.

    A sidecar CSV also records Pearson r, linear R^2 and n.
    """
    if df_rm_trace.empty or df_pu_trace.empty or df_core_trace.empty:
        logger.warning("Skipping RM heatmap: missing core/RM/PU trace tables")
        return

    rm_cols = [c for c in df_rm_trace.columns if str(c).startswith("rm::")]
    if len(rm_cols) < 2:
        logger.warning(f"Skipping RM heatmap: need >=2 RM columns, found {len(rm_cols)}")
        return

    # Prefer a stable, named ordering when the canonical two RM columns are present.
    preferred = [
        "rm::Skywork_Skywork-Reward-V2-Llama-3.1-8B",
        "rm::allenai_Llama-3.1-8B-Instruct-RM-RB2",
    ]
    if all(c in rm_cols for c in preferred):
        rm_use = preferred
    else:
        rm_use = sorted(rm_cols)[:2]
        logger.warning(
            "RM heatmap is selecting RM1/RM2 by sorted column names. rm_use=%s. "
            "If you expect specific RMs, ensure those columns exist in reward_model_analysis.",
            rm_use,
        )

    # Join per-trace tables.
    core = df_core_trace[["dataset", "model", "trace_index", "teacher_score"]].copy()
    merged = core.merge(df_pu_trace, on=["dataset", "model", "trace_index"], how="inner")
    merged = merged.merge(df_rm_trace[["dataset", "model", "trace_index"] + rm_use], on=["dataset", "model", "trace_index"], how="left")
    if merged.empty:
        logger.warning("Skipping RM heatmap: merged table is empty")
        return

    # Correct means teacher_score > 0.5 (also covers Connections 0-4 scores).
    merged["trace_correct"] = (pd.to_numeric(merged["teacher_score"], errors="coerce").fillna(0.0) > 0.5)

    # Log coverage, e.g. when RM input is capped by --max_rm_files.
    n_total = int(len(merged))
    n_correct = int(merged["trace_correct"].sum())
    if len(df_core_trace) > 0 and n_total < 0.9 * len(df_core_trace):
        logger.warning(
            "RM heatmap is using a subset of traces (merged=%d vs core=%d). "
            "This commonly happens when --max_pu_traces_per_table is set; correlations may not match full-table outputs.",
            n_total,
            int(len(df_core_trace)),
        )
    logger.info(
        "RM heatmap merge coverage: n=%d, datasets=%d, models=%d, correct_rate=%.3f, rm_cols=%s",
        n_total,
        int(merged["dataset"].nunique()),
        int(merged["model"].nunique()),
        (n_correct / max(n_total, 1)),
        rm_use,
    )

    # Warn when coverage is too small for stable correlations.
    if merged["model"].nunique() < 3 or merged["dataset"].nunique() < 2:
        logger.warning(
            "RM heatmap is being computed on a very small slice (datasets=%d, models=%d). "
            "If you used --max_rm_files, rerun without it for paper numbers.",
            int(merged["dataset"].nunique()),
            int(merged["model"].nunique()),
        )

    metrics = [
        ("pu_avg_correctness", "TU"),
        ("pu_linearity_r2", r"TU SOTU"),
        ("pu_regression_rate", "REG"),
    ]

    def corr_stats(df: pd.DataFrame, *, x: str, y: str) -> Tuple[float, float, Optional[float], int]:
        sub = df[[x, y]].dropna()
        n = int(len(sub))
        if n < 4:
            return float("nan"), float("nan"), None, n
        xs = sub[x].astype(float).to_numpy()
        ys = sub[y].astype(float).to_numpy()
        pr = float(pd.Series(xs).corr(pd.Series(ys), method="pearson"))
        sr = float(pd.Series(xs).corr(pd.Series(ys), method="spearman"))
        r2 = _linear_r2(xs, ys)
        return pr, sr, r2, n

    rows: List[List[float]] = []
    row_labels: List[str] = []
    sidecar_rows: List[Dict[str, Any]] = []
    for mcol, mlab in metrics:
        row_labels.append(mlab)
        pr1, sr1, r2_1, n1 = corr_stats(merged, x=rm_use[0], y=mcol)
        pr2, sr2, r2_2, n2 = corr_stats(merged, x=rm_use[1], y=mcol)

        # Plot Spearman rho.
        rows.append([sr1, sr2])

        sidecar_rows.append(
            {
                "condition": "all",
                "rm": "RM1",
                "rm_col": rm_use[0],
                "metric": mlab,
                "metric_col": mcol,
                "n": n1,
                "spearman_rho": sr1,
                "pearson_r": pr1,
                "r2": r2_1,
            }
        )
        sidecar_rows.append(
            {
                "condition": "all",
                "rm": "RM2",
                "rm_col": rm_use[1],
                "metric": mlab,
                "metric_col": mcol,
                "n": n2,
                "spearman_rho": sr2,
                "pearson_r": pr2,
                "r2": r2_2,
            }
        )

    # Separator row
    row_labels.append("")
    rows.append([float("nan"), float("nan")])

    # Conditioned on correctness
    merged_c = merged[merged["trace_correct"]].copy()
    for mcol, mlab in metrics:
        row_labels.append(mlab)
        pr1, sr1, r2_1, n1 = corr_stats(merged_c, x=rm_use[0], y=mcol)
        pr2, sr2, r2_2, n2 = corr_stats(merged_c, x=rm_use[1], y=mcol)

        rows.append([sr1, sr2])

        sidecar_rows.append(
            {
                "condition": "correct_only",
                "rm": "RM1",
                "rm_col": rm_use[0],
                "metric": mlab,
                "metric_col": mcol,
                "n": n1,
                "spearman_rho": sr1,
                "pearson_r": pr1,
                "r2": r2_1,
            }
        )
        sidecar_rows.append(
            {
                "condition": "correct_only",
                "rm": "RM2",
                "rm_col": rm_use[1],
                "metric": mlab,
                "metric_col": mcol,
                "n": n2,
                "spearman_rho": sr2,
                "pearson_r": pr2,
                "r2": r2_2,
            }
        )

    mat = np.asarray(rows, dtype=float)
    df_hm = pd.DataFrame(mat, index=row_labels, columns=["RM1", "RM2"])

    # Machine-readable sidecar.
    try:
        os.makedirs(osp.dirname(out_path_base), exist_ok=True)
        sidecar_path = osp.abspath(out_path_base + "__values.csv")
        pd.DataFrame(sidecar_rows).to_csv(sidecar_path, index=False)
        logger.info(f"Wrote RM heatmap sidecar CSV: {sidecar_path}")
    except Exception as e:
        logger.warning(f"Failed writing RM heatmap sidecar CSV: {e}")

    fig, ax = plt.subplots(figsize=(3.25, 5.9))
    sns.heatmap(
        df_hm,
        ax=ax,
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        annot=True,
        fmt=".2f",
        linewidths=0.6,
        linecolor="#444444",
        cbar=False,
        square=False,
        mask=~np.isfinite(mat),
    )

    # Arrow + label between sections (axes-fraction coords).
    ax.annotate(
        "",
        xy=(0.5, 0.44),
        xytext=(0.5, 0.56),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4),
    )
    ax.text(
        0.55,
        0.50,
        "(condition on correct)",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=8.0,
        fontproperties=axis_fp,
        color="black",
    )

    ax.set_xlabel("")
    ax.set_ylabel("")
    _apply_fonts(ax, title="RM correlations with TU metrics (Spearman)", title_fp=title_fp, axis_fp=axis_fp)

    # Small subtitle with sample size/coverage.
    ax.text(
        0.0,
        1.02,
        f"n={n_total}  datasets={int(merged['dataset'].nunique())}  models={int(merged['model'].nunique())}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.5,
        fontproperties=axis_fp,
        color="#333333",
    )

    # Slightly tighter padding for column layout.
    fig.tight_layout(pad=0.4)
    _save_fig(fig, out_path_base)


def _rank_points_within_group(df: pd.DataFrame, *, group_cols: List[str], value_col: str, higher_better: bool) -> pd.Series:
    """Rank-points within an arbitrary grouping (e.g., [dataset, student])."""
    ascending = not higher_better
    rank = df.groupby(group_cols)[value_col].rank(method="average", ascending=ascending)
    n = df.groupby(group_cols)[value_col].transform(lambda s: float(pd.to_numeric(s, errors="coerce").notna().sum()))
    denom = (n - 1).clip(lower=1)
    pts = 1.0 - (rank - 1.0) / denom
    return pts.fillna(0.0)


def _rank_within_group(df: pd.DataFrame, *, group_cols: List[str], value_col: str, higher_better: bool) -> pd.Series:
    ascending = not higher_better
    return df.groupby(group_cols)[value_col].rank(method="average", ascending=ascending)


def write_ranking_detail_tables(
    df_agg_dm: pd.DataFrame,
    *,
    db_path: str,
    out_dir: str,
    max_pu_traces_per_table: Optional[int],
    weights: Dict[str, float],
    pu_subweights: Dict[str, float],
    logger: logging.Logger,
) -> None:
    """Write detailed leaderboard CSVs per (dataset, model) and per (dataset, model, student) for TU."""
    os.makedirs(out_dir, exist_ok=True)

    if not df_agg_dm.empty:
        df = df_agg_dm.copy()
        # Add explicit ranks for raw submetrics (points already exist as *_score or pts__*).
        df["rank__pu_avg_correctness"] = _rank_within_dataset(df, value_col="pu_avg_correctness", higher_better=True)
        if "pu_linearity_r2" in df.columns:
            df["rank__pu_linearity_r2"] = _rank_within_dataset(df, value_col="pu_linearity_r2", higher_better=True)
        else:
            df["rank__pu_linearity_r2"] = np.nan
        df["rank__pu_regression_rate"] = _rank_within_dataset(df, value_col="pu_regression_rate", higher_better=False)
        df["rank__eff_token_length"] = _rank_within_dataset(df, value_col="eff_token_length", higher_better=False)
        df["rank__red_frac"] = _rank_within_dataset(df, value_col="red_frac", higher_better=False)
        df["rank__bt_steps"] = _rank_within_dataset(df, value_col="bt_steps", higher_better=False)
        df["rank__accuracy"] = _rank_within_dataset(df, value_col="accuracy", higher_better=True)

        # Also expose points for non-PU raw metrics under consistent names.
        df["pts__accuracy"] = df["acc_score"]
        df["pts__eff_token_length"] = df["eff_score"]
        df["pts__red_frac"] = df["red_score"]
        df["pts__bt_steps"] = df["bt_score"]

        df.to_csv(osp.join(out_dir, "ranking_leaderboard_details__dataset_model.csv"), index=False)
        logger.info(f"Wrote ranking dataset/model detail table: rows={len(df)}")

    # PU per-student breakdown.
    try:
        df_pu_student = load_pu_per_trace(
            db_path,
            logger=logger,
            pu_student="both",
            max_traces_per_table=max_pu_traces_per_table,
            return_student_rows=True,
        )
    except Exception as e:
        logger.warning(f"Failed loading per-student PU rows for tables: {e}")
        return

    if df_pu_student.empty or "student" not in df_pu_student.columns:
        logger.warning("No per-student PU rows available for dataset/model/student table")
        return

    # Aggregate to dataset/model/student means.
    pu_cols = ["pu_avg_correctness", "pu_linearity_r2", "pu_regression_rate"]
    g = df_pu_student.groupby(["dataset", "model", "student"], as_index=False).agg(
        n_traces=("trace_index", "nunique"),
        pu_avg_correctness=("pu_avg_correctness", "mean"),
        pu_linearity_r2=("pu_linearity_r2", "mean"),
        pu_regression_rate=("pu_regression_rate", "mean"),
    )

    # Ranks/points within (dataset, student).
    group_cols = ["dataset", "student"]
    g["rank__pu_avg_correctness"] = _rank_within_group(g, group_cols=group_cols, value_col="pu_avg_correctness", higher_better=True)
    g["rank__pu_linearity_r2"] = _rank_within_group(g, group_cols=group_cols, value_col="pu_linearity_r2", higher_better=True)
    g["rank__pu_regression_rate"] = _rank_within_group(g, group_cols=group_cols, value_col="pu_regression_rate", higher_better=False)

    g["pts__pu_avg_correctness"] = _rank_points_within_group(g, group_cols=group_cols, value_col="pu_avg_correctness", higher_better=True)
    g["pts__pu_linearity_r2"] = _rank_points_within_group(g, group_cols=group_cols, value_col="pu_linearity_r2", higher_better=True)
    g["pts__pu_regression_rate"] = _rank_points_within_group(g, group_cols=group_cols, value_col="pu_regression_rate", higher_better=False)

    pu_w_norm = _normalize_positive_weights(pu_subweights)
    g["pu_score"] = (
        float(pu_w_norm.get("pu_avg_correctness", 0.0)) * g["pts__pu_avg_correctness"]
        + float(pu_w_norm.get("pu_linearity_r2", 0.0)) * g["pts__pu_linearity_r2"]
        + float(pu_w_norm.get("pu_regression_rate", 0.0)) * g["pts__pu_regression_rate"]
    )
    w_norm = _normalize_positive_weights(
        {
            "accuracy": weights.get("accuracy", 0.0),
            "pu": weights.get("pu", 0.0),
            "efficiency": weights.get("efficiency", 0.0),
            "redundancy": weights.get("redundancy", 0.0),
            "backtracking": weights.get("backtracking", 0.0),
        }
    )
    g["contrib__pu"] = float(w_norm.get("pu", 0.0)) * g["pu_score"]

    g.to_csv(osp.join(out_dir, "ranking_pu_details__dataset_model_student.csv"), index=False)
    logger.info(f"Wrote ranking dataset/model/student PU detail table: rows={len(g)}")



def _write_tables(
    df: pd.DataFrame,
    *,
    out_dir: str,
    base_name: str,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    csv_path = osp.join(out_dir, base_name + ".csv")
    json_path = osp.join(out_dir, base_name + ".json")
    tex_path = osp.join(out_dir, base_name + ".tex")

    df.to_csv(csv_path, index=False)
    with open(json_path, "w") as f:
        json.dump(df.to_dict(orient="records"), f, indent=2)

    try:
        with open(tex_path, "w") as f:
            f.write(df.to_latex(index=False, escape=True))
    except Exception:
        # Very wide frames get CSV/JSON only.
        pass



def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate ranking plots from traces.db + reward_model_analysis")
    p.add_argument("--db_path", type=str, default="outputs/traces.db")
    p.add_argument("--outputs_dir", type=str, default="outputs")
    p.add_argument("--out_dir", type=str, default="outputs/ranking_plots")
    p.add_argument(
        "--no_timestamp_subdir",
        action="store_true",
        help="If set, write directly into --out_dir/{plots,tables} without creating an extra timestamp subfolder.",
    )
    p.add_argument(
        "--paper_imports_dir",
        type=str,
        default=None,
        help="If set, copy (sync) generated plots/tables into <paper_imports_dir>/{plots,tables} with stable paths for LaTeX includes.",
    )
    p.add_argument(
        "--paper_ranktable_path",
        type=str,
        default=None,
        help="If set, write the paper-style rank comparison table (Table 1) to this .tex path.",
    )

    p.add_argument("--pu_student", type=str, choices=["phi", "both"], default="both", help="Use PU from phi student only or average across students")
    p.add_argument("--redundancy_threshold", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=12)

    p.add_argument("--w_accuracy", type=float, default=0.0)
    # Default leaderboard category weights.
    p.add_argument("--w_pu", type=float, default=0.50)
    p.add_argument("--w_efficiency", type=float, default=0.17)
    p.add_argument("--w_backtracking", type=float, default=0.17)
    p.add_argument("--w_redundancy", type=float, default=0.16)

    # Default TU submetric weights.
    p.add_argument("--w_pu_avg_correct", type=float, default=0.50)
    p.add_argument(
        "--w_pu_linearity_r2",
        type=float,
        default=None,
        help="Weight for second-order TU SOTU (hazard entropy, higher better). If omitted, falls back to --w_pu_linearity_mse for backward compatibility.",
    )
    p.add_argument(
        "--w_pu_linearity_mse",
        type=float,
        default=0.25,
        help="DEPRECATED (legacy). Previously weighted MSE (lower better); now used only as a fallback if --w_pu_linearity_r2 is not set.",
    )
    p.add_argument("--w_pu_regressions", type=float, default=0.25)

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_rm_files", type=int, default=None, help="Max number of RM pickle files to load (0 disables RM loading)")
    p.add_argument(
        "--max_pu_traces_per_table",
        dest="max_pu_traces_per_table",
        type=int,
        default=None,
        help="Optional cap on PU traces per PU table (caps (teacher_model, trace_index) groups, split evenly across teachers so every teacher keeps traces)",
    )
    p.add_argument(
        "--max_pu_rows_per_table",
        dest="max_pu_traces_per_table",
        type=int,
        default=None,
        help="DEPRECATED alias for --max_pu_traces_per_table",
    )

    return p.parse_args()


def main() -> None:
    logger = _setup_logger()
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    logger.info(f"Starting {__name__}: timestamp={datetime.now().isoformat()}, user={os.getenv('USER')}, cuda=False")
    logger.info(f"db_path={args.db_path}, outputs_dir={args.outputs_dir}, out_dir={args.out_dir}")

    out_root = args.out_dir if args.no_timestamp_subdir else osp.join(args.out_dir, datetime.now().strftime("%Y%m%d_%H%M%S"))
    plots_dir = osp.join(out_root, "plots")
    tables_dir = osp.join(out_root, "tables")

    title_fp, axis_fp = _load_fonts(logger)

    # Colors
    project_root = Path(__file__).resolve().parent.parent.parent
    app_db_path = str(project_root / "src" / "viz" / "app_db.py")
    model_colors = _load_model_colors_from_app_db(app_db_path, logger=logger)

    df_core = load_core_trace_table(args.db_path, logger=logger)

    df_pu = load_pu_per_trace(args.db_path, logger=logger, pu_student=args.pu_student, max_traces_per_table=args.max_pu_traces_per_table)

    df_red = load_redundancy_fraction(args.db_path, logger=logger, threshold=float(args.redundancy_threshold))

    df_trace = df_core.merge(df_pu, on=["dataset", "model", "trace_index"], how="left")
    df_trace = df_trace.merge(df_red, on=["dataset", "model", "trace_index"], how="left")
    df_trace = _filter_excluded_models(df_trace, model_col="model")

    # RM table is not model-filtered, so correlations use all teachers (as in analyze_metric_correlations.py).
    df_rm_raw = load_rm_tables(args.outputs_dir, logger=logger, max_files=args.max_rm_files)
    df_rm = _filter_excluded_models(df_rm_raw, model_col="model")

    # Aggregate RM to (dataset, model)
    rm_cols = [c for c in df_rm.columns if c.startswith("rm::")]
    if rm_cols:
        df_rm_dm = df_rm.groupby(["dataset", "model"], as_index=False).mean(numeric_only=True)
    else:
        df_rm_dm = pd.DataFrame(columns=["dataset", "model"])  # type: ignore
    df_rm_dm = _filter_excluded_models(df_rm_dm, model_col="model")

    # RM rank-points, comparable with the other rank-point means.
    df_rm_scores = compute_rm_rank_points(df_rm_dm, logger=logger)
    df_rm_scores = _filter_excluded_models(df_rm_scores, model_col="model")

    # Aggregate to per (dataset, model)
    df_dm_trace = build_dataset_model_aggregates(df_trace)

    # TU residual after regressing on accuracy.
    df_leg_resid_dm, df_leg_resid_model = compute_legibility_residuals(
        df_dm_trace,
        tu_col="pu_avg_correctness",
        acc_col="accuracy",
        fit_within_dataset=True,
        min_points_per_fit=5,
        logger=logger,
    )

    # Ranking table from the TraceDB leaderboard; TU values here come from the pre-computed cache.
    df_dm = build_ranking_table_from_dashboard_leaderboard(args.db_path, logger=logger, bt_metric="steps")
    # Canonicalize for consistent joins with per-trace aggregates.
    if not df_dm.empty and "model" in df_dm.columns:
        df_dm["model"] = df_dm["model"].map(canonical_model_name)
    df_dm = _filter_excluded_models(df_dm, model_col="model")

    # Save raw tables
    _write_tables(df_trace, out_dir=tables_dir, base_name=f"per_trace_metrics__pu_{args.pu_student}__thr_{args.redundancy_threshold:.2f}")
    _write_tables(df_dm_trace, out_dir=tables_dir, base_name="per_dataset_model_aggregates__from_traces")
    if not df_leg_resid_dm.empty:
        _write_tables(df_leg_resid_dm, out_dir=tables_dir, base_name="legibility_residuals__per_dataset_model")
    if not df_leg_resid_model.empty:
        _write_tables(df_leg_resid_model, out_dir=tables_dir, base_name="legibility_residuals__per_model_mean")
    _write_tables(df_dm, out_dir=tables_dir, base_name="per_dataset_model_aggregates__dashboard_leaderboard")
    if not df_rm.empty:
        _write_tables(df_rm, out_dir=tables_dir, base_name="per_trace_reward_model_scores")
    if not df_rm_dm.empty:
        _write_tables(df_rm_dm, out_dir=tables_dir, base_name="per_dataset_model_reward_model_means")

    # Rank table over all metrics (Eff/Red/Back/FOTU/SOTU/RR/RM).
    write_rank_comparison_table_tex(df_dm, df_rm_dm, out_tex_path=osp.join(tables_dir, "ranktable__all_metrics.tex"), logger=logger)
    # CSV companion: model, raw means, ranks.
    try:
        g_cols = ["dataset", "model", "accuracy", "eff_token_length", "red_frac", "bt_steps", "pu_avg_correctness", "pu_linearity_r2", "pu_regression_rate"]
        tmp_dm = df_dm[g_cols].copy() if all(c in df_dm.columns for c in g_cols) else df_dm.copy()
        tmp_g = tmp_dm.groupby("model", as_index=False).agg(
            accuracy=("accuracy", "mean"),
            eff_token_length=("eff_token_length", "mean"),
            red_frac=("red_frac", "mean"),
            bt_steps=("bt_steps", "mean"),
            fotu=("pu_avg_correctness", "mean"),
            sotu=("pu_linearity_r2", "mean"),
            rr=("pu_regression_rate", "mean"),
        )
        if df_rm_dm is not None and not df_rm_dm.empty:
            rm_cols = [c for c in df_rm_dm.columns if str(c).startswith("rm::")]
            if rm_cols:
                tmp_r = df_rm_dm.copy()
                tmp_r["rm_mean_raw"] = tmp_r[rm_cols].mean(axis=1, skipna=True)
                tmp_r = tmp_r.groupby("model", as_index=False).agg(rm_mean_raw=("rm_mean_raw", "mean")).copy()
                tmp_g = tmp_g.merge(tmp_r, on="model", how="left")
            else:
                tmp_g["rm_mean_raw"] = np.nan
        else:
            tmp_g["rm_mean_raw"] = np.nan

        tmp_g.to_csv(osp.join(tables_dir, "ranktable__all_metrics.csv"), index=False)
    except Exception as e:
        logger.warning(f"Failed to write ranktable__all_metrics.csv: {e}")

    # 1) Scatter: PU vs RM (one per PU metric per RM)
    plot_scatter_pu_vs_rm(
        df_dm_trace,
        df_rm_dm,
        model_colors=model_colors,
        out_dir=plots_dir,
        title_fp=title_fp,
        axis_fp=axis_fp,
        logger=logger,
    )

    # 2) Rankings used by the Pareto/trade-off plots
    metrics_cfg = {
        "accuracy": {"col": "accuracy", "higher_better": True},
        "efficiency": {"col": "eff_token_length", "higher_better": False},
        "redundancy": {"col": "red_frac", "higher_better": False},
        "backtracking": {"col": "bt_steps", "higher_better": False},
        "pu_avg_correct": {"col": "pu_avg_correctness", "higher_better": True},
        "pu_linearity_r2": {"col": "pu_linearity_r2", "higher_better": True},
        "pu_regressions": {"col": "pu_regression_rate", "higher_better": False},
    }

    df_ranks, df_avg_ranks = compute_rank_tables(df_dm, logger=logger, metrics=metrics_cfg)

    # Aggregated ranking stacked bars
    weights = {
        "accuracy": float(args.w_accuracy),
        "pu": float(args.w_pu),
        "efficiency": float(args.w_efficiency),
        "redundancy": float(args.w_redundancy),
        "backtracking": float(args.w_backtracking),
    }
    # TU subweights; SOTU is hazard entropy (higher is better).
    pu_subweights = {
        "pu_avg_correctness": float(args.w_pu_avg_correct),
        "pu_linearity_r2": float(args.w_pu_linearity_r2) if args.w_pu_linearity_r2 is not None else 0.25,
        "pu_regression_rate": float(args.w_pu_regressions),
    }

    df_agg_dm, df_agg_avg = compute_aggregated_ranking(df_dm, logger=logger, weights=weights, pu_subweights=pu_subweights)
    _write_tables(df_agg_dm, out_dir=tables_dir, base_name="per_dataset_aggregated_scores")
    _write_tables(df_agg_avg, out_dir=tables_dir, base_name="avg_aggregated_ranking")

    # Optionally write the rank table to an extra path.
    if args.paper_ranktable_path:
        write_rank_comparison_table_tex(df_dm, df_rm_dm, out_tex_path=args.paper_ranktable_path, logger=logger)

    # Detailed leaderboard tables (CSV only).
    write_ranking_detail_tables(
        df_agg_dm,
        db_path=args.db_path,
        out_dir=tables_dir,
        max_pu_traces_per_table=args.max_pu_traces_per_table,
        weights=weights,
        pu_subweights=pu_subweights,
        logger=logger,
    )

    plot_aggregated_ranking_stacked(
        df_agg_avg,
        weights=weights,
        out_path_base=osp.join(plots_dir, "rank_bars", "rank_bar__aggregated_stacked"),
        title_fp=title_fp,
        axis_fp=axis_fp,
    )

    # Actual-metric panels (content-based + transfer utility), with dataset-hatched partitions.
    df_ds_panels, df_agg_panels = _build_metric_panel_tables(df_dm_trace=df_dm_trace, df_dm_pu=df_dm, logger=logger)
    if not df_ds_panels.empty and not df_agg_panels.empty:
        _write_tables(df_ds_panels, out_dir=tables_dir, base_name="ranking_metric_panels__per_dataset")
        _write_tables(df_agg_panels, out_dir=tables_dir, base_name="ranking_metric_panels__aggregate")
        plot_ranking_metric_panels(
            df_ds_panels,
            df_agg_panels,
            model_colors=model_colors,
            out_path_base=osp.join(plots_dir, "rank_bars", "ranking_metric_panels"),
            title_fp=title_fp,
            axis_fp=axis_fp,
        )

    # RM1/RM2 correlation heatmap with TU metrics (all traces and correct-only).
    plot_rm_tu_correlation_heatmap(
        df_core_trace=df_core,
        df_rm_trace=df_rm_raw,
        df_pu_trace=df_pu,
        out_path_base=osp.join(plots_dir, "rm_heatmap", "rm_heatmap__tu_reg"),
        title_fp=title_fp,
        axis_fp=axis_fp,
        logger=logger,
    )

    # Pareto/scatter views on raw scores averaged across datasets, oriented so better is up/right.
    def _minmax_good(series: pd.Series, *, higher_better: bool) -> pd.Series:
        x = pd.to_numeric(series, errors="coerce")
        lo = float(np.nanmin(x.to_numpy(dtype=float))) if x.notna().any() else 0.0
        hi = float(np.nanmax(x.to_numpy(dtype=float))) if x.notna().any() else 1.0
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            out = x * 0.0
        else:
            out = (x - lo) / (hi - lo)
        if not higher_better:
            out = 1.0 - out
        return out

    df_raw = df_dm.copy()
    need_raw = [
        "dataset",
        "model",
        "accuracy",
        "eff_token_length",
        "red_frac",
        "bt_steps",
        "pu_avg_correctness",
        "pu_linearity_r2",
        "pu_regression_rate",
    ]
    if all(c in df_raw.columns for c in need_raw):
        df_raw = df_raw[need_raw].copy()
    df_raw = df_raw.dropna(subset=["model"]).copy()
    df_raw = df_raw.groupby("model", as_index=False).mean(numeric_only=True)

    # Attach RM mean (averaged across datasets, across available rm::* columns).
    if not df_rm_dm.empty:
        rm_cols = [c for c in df_rm_dm.columns if str(c).startswith("rm::")]
        if rm_cols:
            tmp = df_rm_dm.copy()
            tmp["rm_mean_raw"] = tmp[rm_cols].mean(axis=1, skipna=True)
            tmp = tmp.groupby("model", as_index=False).agg(rm_mean_raw=("rm_mean_raw", "mean")).copy()
            df_raw = df_raw.merge(tmp, on="model", how="left")
        else:
            df_raw["rm_mean_raw"] = np.nan
    else:
        df_raw["rm_mean_raw"] = np.nan

    # Build direction-normalized "goodness" scores in [0,1] for mixed-scale axes.
    # Accuracy is kept as a raw [0, 1] value, not min-max normalized.
    df_raw["acc_good"] = pd.to_numeric(df_raw["accuracy"], errors="coerce").clip(lower=0.0, upper=1.0)
    df_raw["eff_good"] = _minmax_good(df_raw["eff_token_length"], higher_better=False)
    df_raw["red_good"] = _minmax_good(df_raw["red_frac"], higher_better=False)
    df_raw["bt_good"] = _minmax_good(df_raw["bt_steps"], higher_better=False)
    df_raw["fotu_good"] = _minmax_good(df_raw["pu_avg_correctness"], higher_better=True)
    df_raw["sotu_good"] = _minmax_good(df_raw["pu_linearity_r2"], higher_better=True)
    df_raw["rr_good"] = _minmax_good(df_raw["pu_regression_rate"], higher_better=False)
    df_raw["rm_good"] = _minmax_good(df_raw["rm_mean_raw"], higher_better=True)

    df_raw["content_good"] = df_raw[["eff_good", "red_good", "bt_good"]].mean(axis=1, skipna=False)
    # TU composite: equal weights on FOTU, SOTU, RR.
    df_raw["tu_combo_good"] = (df_raw["fotu_good"] + df_raw["sotu_good"] + df_raw["rr_good"]) / 3.0

    # An overall direction-normalized "goodness" scalar for convenience in Pareto views.
    df_raw["overall_good"] = (df_raw["content_good"] + df_raw["tu_combo_good"] + pd.to_numeric(df_raw["accuracy"], errors="coerce")) / 3.0
    _write_tables(df_raw, out_dir=tables_dir, base_name="pareto_inputs__raw_avg_direction_normalized")

    # Attach TU residuals.
    if not df_leg_resid_model.empty:
        df_agg_avg = df_agg_avg.merge(
            df_leg_resid_model[["model", "tu_residual_mean", "tu_pred_mean", "tu_mean", "acc_mean"]],
            on="model",
            how="left",
        )


    if not df_raw.empty:
        plot_pareto_scatter(
            df_raw,
            x_col="content_good",
            y_col="tu_combo_good",
            title="Pareto view (raw avg): Content goodness vs TU composite goodness",
            x_label="Content goodness (normalized; higher is better)",
            y_label="TU composite (equal-weight: FOTU, SOTU, inv-RR)",
            out_path_base=osp.join(plots_dir, "pareto_raw_avg", "pareto__content_vs_tu_combo"),
            model_colors=model_colors,
            label_top_k=int(args.top_k),
            label_all_models=True,
            title_fp=title_fp,
            axis_fp=axis_fp,
        )

        plot_pareto_scatter(
            df_raw,
            x_col="accuracy",
            y_col="tu_combo_good",
            title="Pareto view (raw avg): Accuracy vs TU composite goodness",
            x_label="Accuracy (raw avg across datasets; higher is better)",
            y_label="TU composite (equal-weight: FOTU, SOTU, inv-RR)",
            out_path_base=osp.join(plots_dir, "pareto_raw_avg", "pareto__accuracy_raw_vs_tu_combo"),
            model_colors=model_colors,
            label_top_k=int(args.top_k),
            label_all_models=True,
            title_fp=title_fp,
            axis_fp=axis_fp,
        )

        plot_pareto_scatter(
            df_raw,
            x_col="rm_good",
            y_col="tu_combo_good",
            title="Pareto view (raw avg): RM goodness vs TU composite goodness",
            x_label="RM goodness (normalized; higher is better)",
            y_label="TU composite (equal-weight: FOTU, SOTU, inv-RR)",
            out_path_base=osp.join(plots_dir, "pareto_raw_avg", "pareto__rm_vs_tu_combo"),
            model_colors=model_colors,
            label_top_k=int(args.top_k),
            label_all_models=True,
            title_fp=title_fp,
            axis_fp=axis_fp,
        )

        # RM vs overall_good.
        plot_pareto_scatter(
            df_raw,
            x_col="rm_good",
            y_col="overall_good",
            title="Pareto view (raw avg): RM goodness vs overall goodness",
            x_label="RM goodness (normalized; higher is better)",
            y_label="Overall goodness (content + TU + accuracy; higher is better)",
            out_path_base=osp.join(plots_dir, "pareto_raw_avg", "pareto__rm_vs_overall_good"),
            model_colors=model_colors,
            label_top_k=int(args.top_k),
            label_all_models=True,
            title_fp=title_fp,
            axis_fp=axis_fp,
        )

    # (1b) Within-TU tradeoff view: avg correctness vs linearity
    df_pu_tradeoff = _filter_excluded_models(df_avg_ranks.merge(df_agg_avg[["model", "avg_rank__agg"]], on="model", how="left"), model_col="model")
    plot_pareto_scatter(
        df_pu_tradeoff,
        x_col="avg_pts__pu_avg_correct",
        y_col="avg_pts__pu_linearity_r2",
        title="Pareto view: First-Order TU vs Second-Order TU",
        x_label="First-Order TU (avg rank-points across datasets)",
        y_label="Second-Order TU SOTU (hazard entropy; avg rank-points across datasets)",
        out_path_base=osp.join(plots_dir, "pareto", "pareto__tu_first_vs_tu_second"),
        model_colors=model_colors,
        label_top_k=int(args.top_k),
        label_all_models=True,
        title_fp=title_fp,
        axis_fp=axis_fp,
    )

    # (2) Overall vs Accuracy
    plot_pareto_scatter(
        df_agg_avg,
        x_col="agg_score_mean",
        y_col="acc_score_mean",
        title="Pareto View: Overall vs Accuracy",
        x_label="Overall (avg weighted rank-points across datasets)",
        y_label="Accuracy (avg rank-points across datasets)",
        out_path_base=osp.join(plots_dir, "pareto", "pareto__overall_vs_accuracy"),
        model_colors=model_colors,
        label_top_k=int(args.top_k),
        label_all_models=True,
        title_fp=title_fp,
        axis_fp=axis_fp,
    )

    # Reward-model correlation analysis (rank-points space)
    if not df_rm_scores.empty:
        # Merge RM scores into df_agg_avg so rank progression can include RM columns.
        df_agg_avg = df_agg_avg.merge(df_rm_scores, on="model", how="left")
        plot_rm_correlations(
            df_agg_avg,
            df_rm_scores,
            out_dir=osp.join(plots_dir, "rm_correlations"),
            title_fp=title_fp,
            axis_fp=axis_fp,
            logger=logger,
        )

    # 3) Rank progression (bump chart) across categories
    plot_rank_progression_bump(
        df_dm,
        df_agg_avg,
        top_k=int(args.top_k),
        out_path_base=osp.join(plots_dir, "rank_progression", "rank_progression_all_models"),
        title_fp=title_fp,
        axis_fp=axis_fp,
        model_colors=model_colors,
    )

    # 4) Dataset-level divergence: violin plots per metric
    violin_metrics = [
        ("trace_correct", "Trace Correctness"),
        ("token_count", "Token Count"),
        ("red_frac", f"Redundant Fraction (threshold={args.redundancy_threshold:.2f})"),
        ("bt_steps", "Backtracking Steps (null->0)"),
        ("pu_avg_correctness", "PU AUC (avg correctness along steps)"),
        ("pu_linearity_r2", "PU SOTU (Hazard Entropy)"),
        ("pu_regression_rate", "PU Regression Rate"),
    ]

    for metric, label in violin_metrics:
        plot_metric_violins(
            df_trace,
            metric=metric,
            label=label,
            out_path_base=osp.join(plots_dir, "violins", f"violin__{metric}"),
            title_fp=title_fp,
            axis_fp=axis_fp,
        )

    # Redundancy elbow plot
    thresholds = np.linspace(0.0, 1.0, 21)
    df_elbow_m = load_redundancy_elbow_by_model(args.db_path, logger=logger, thresholds=thresholds)
    if not df_elbow_m.empty and "model" in df_elbow_m.columns and not df_agg_avg.empty:
        keep_models = set(df_agg_avg["model"].astype(str).tolist())
        df_elbow_m = df_elbow_m[df_elbow_m["model"].astype(str).isin(keep_models)].copy()
    _write_tables(df_elbow_m, out_dir=tables_dir, base_name="redundancy_elbow_by_model")
    plot_redundancy_elbow_by_model(
        df_elbow_m,
        model_colors=model_colors,
        out_path_base=osp.join(plots_dir, "redundancy", "redundancy_elbow_by_model"),
        title_fp=title_fp,
        axis_fp=axis_fp,
        label_all_models=True,
    )

    # Rankwise elbow + rank stability over threshold.
    df_elbow_rank = _redundancy_elbow_to_ranks(df_elbow_m, higher_better=False)
    _write_tables(df_elbow_rank, out_dir=tables_dir, base_name="redundancy_elbow_rankwise")
    plot_redundancy_elbow_rankwise(
        df_elbow_m,
        model_colors=model_colors,
        out_path_base=osp.join(plots_dir, "redundancy", "redundancy_elbow_rankwise"),
        title_fp=title_fp,
        axis_fp=axis_fp,
        label_all_models=False,
    )

    df_elbow_stab = compute_rank_stability_over_threshold(df_elbow_rank, logger=logger)
    _write_tables(df_elbow_stab, out_dir=tables_dir, base_name="redundancy_elbow_rank_stability")
    # "Minimal change" ranges: default heuristic for reporting.
    df_elbow_ranges = summarize_stable_threshold_ranges(
        df_elbow_stab,
        max_mean_abs_rank_delta=0.5,
        min_kendall_tau=0.95,
    )
    _write_tables(df_elbow_ranges, out_dir=tables_dir, base_name="redundancy_elbow_rank_stable_ranges")

    # 5) Rank progression plots
    # 5a) Rank progression across datasets (each line = one model showing rank per dataset)
    plot_rank_progression_by_dataset(
        df_dm,
        df_agg_avg,
        top_k=int(args.top_k),
        metric_key="overall",
        out_path_base=osp.join(plots_dir, "rank_progression", "rank_progression_by_dataset_all_models"),
        title_fp=title_fp,
        axis_fp=axis_fp,
        model_colors=model_colors,
    )

    # 5b) Rank progression across submetrics: see plot_rank_progression_bump above.

    # 5c) Rank progression for PU using two students (phi vs llama)
    plot_rank_progression_pu_students(
        args.db_path,
        df_agg_avg,
        top_k=int(args.top_k),
        out_path_base=osp.join(plots_dir, "rank_progression", "rank_progression_pu_students_all_models"),
        title_fp=title_fp,
        axis_fp=axis_fp,
        model_colors=model_colors,
        logger=logger,
    )

    if args.paper_imports_dir:
        paper_plots = osp.join(args.paper_imports_dir, "plots")
        paper_tables = osp.join(args.paper_imports_dir, "tables")
        _sync_tree(plots_dir, paper_plots)
        _sync_tree(tables_dir, paper_tables)
        logger.info(f"Synced outputs into paper imports: {args.paper_imports_dir}")

    logger.info(f"Done. Wrote outputs to {out_root}")


if __name__ == "__main__":
    main()
