"""
build_ranktable.py: Table 1 (tab:rank_comparison): rank-wise comparison of the 12 teachers on length, redundancy,
backtracking, FOTU and SOTU, with each rank's change relative to the accuracy rank.
Accuracy and FOTU are ranked by their mean value over the 3 datasets; the other metrics by their mean within-dataset rank.
FOTU is read from the recomputed-cache metrics file, all other columns from the main metrics file (data/scores/).
"""

import logging
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from analysis.scripts import common as C  # noqa: E402

logger = logging.getLogger(__name__)
MAIN = os.path.join(C.ROOT, 'scores', 'main', 'tables', 'dataset_model_metrics.csv')
RECOMPUTED = os.path.join(C.ROOT, 'scores', 'recomputed_cache', 'tables', 'dataset_model_metrics.csv')
OUT = os.path.join(C.TEX, 'ranktable.tex')
NAMES = {'openai_gpt-oss-120b': 'GPT-OSS-120B', 'openai_gpt-oss-20b': 'GPT-OSS-20B',
         'moonshotai_kimi-k2-thinking': 'Kimi-K2-Thinking', 'deepseek-r1-0528': 'DeepSeek-R1',
         'deepseek-ai_DeepSeek-R1-Distill-Qwen-32B': 'DeepSeek-R1-Distill', 'Qwen_Qwen3-4B': 'Qwen3-4B',
         'mistralai_Magistral-Small-2509': 'Magistral-Small', 'nvidia_OpenReasoning-Nemotron-32B': 'OpenReasoning-32B',
         'Qwen_Qwen3-8B': 'Qwen3-8B', 'google_gemma-3-27b-it': 'Gemma-3-27B', 'Qwen_QwQ-32B': 'QwQ-32B',
         'google_gemma-3-12b-it': 'Gemma-3-12B'}
CAPTION = (r"\caption{Rank-wise model comparison by metric. Model accuracy shown as mean percentage. Metrics show ordinal rank "
           r"(1=best) with rank change relative to accuracy in {\tiny tiny} parentheses. Bold denotes \#1 rank; underline "
           r"denotes \#2 rank. See Table~\ref{tab:full_results} in the appendix for raw values.}")


def value_rank(df: pd.DataFrame, col: str, higher_better: bool) -> pd.Series:
    """Rank teachers by the mean over datasets of the raw metric value (method='min')."""
    return df.groupby('model')[col].mean().rank(method='min', ascending=not higher_better).astype(int)


def mean_rank_rank(df: pd.DataFrame, col: str, higher_better: bool) -> pd.Series:
    """Rank teachers by the mean of their within-dataset ranks."""
    s = df[['dataset', 'model', col]].copy()
    s['r'] = s.groupby('dataset')[col].rank(method='average', ascending=not higher_better)
    return s.groupby('model').r.mean().rank(method='min').astype(int)


def delta_tex(d: int) -> str:
    color, sign = ('green!50!black', '+') if d > 0 else ('red!60!black', '') if d < 0 else ('black!60', '')
    return rf"{{\tiny\!\textcolor{{{color}}}{{({sign}{d})}}}}"


def rank_tex(r: int) -> str:
    return rf"\textbf{{{r}}}" if r == 1 else rf"\underline{{{r}}}" if r == 2 else str(r)


def build() -> str:
    """Compose the LaTeX body of Table 1 from the two metrics CSVs."""
    main = pd.read_csv(MAIN)
    main = main[main.model.isin(NAMES)]
    rc = pd.read_csv(RECOMPUTED)
    rc = rc[rc.model.isin(NAMES)]
    assert len(main) == len(rc) == 36, (len(main), len(rc))
    acc = value_rank(main, 'accuracy', True)
    acc_pct = (main.groupby('model').accuracy.mean() * 100).round().astype(int)
    cols = [mean_rank_rank(main, 'eff_token_length', False), mean_rank_rank(main, 'red_frac', False),
            mean_rank_rank(main, 'bt_steps', False), value_rank(rc, 'pu_avg_correctness', True),
            mean_rank_rank(main, 'pu_linearity_r2', True)]
    lines = [r"\centering", CAPTION, r"\begin{footnotesize}", r"\begin{sc}", r"\setlength{\tabcolsep}{2pt}",
             r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrrr@{}}", r"\toprule",
             r"Model (Acc, \%) & Length & Redundancy & Backtracking & FOTU & SOTU \\", r"\midrule"]
    for m in acc.sort_values(kind='stable').index:
        cells = [f"{NAMES[m]} ({acc_pct[m]})"] + [f"{rank_tex(int(c[m]))} {delta_tex(int(acc[m] - c[m]))} " for c in cols]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}", r"\end{sc}", r"\end{footnotesize}", ""]
    return "\n".join(lines)


if __name__ == '__main__':
    C.setup_logging('build_ranktable')
    tex = C.keep_caption(OUT, build())
    with open(OUT, 'w') as f:
        f.write(tex)
    logger.info(f"wrote {OUT}")
