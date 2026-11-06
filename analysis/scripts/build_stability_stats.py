"""
build_stability_stats.py: Uncertainty for the n=12 stability correlations in §5.2 and App. D: two-sided permutation p
(1e5 shuffles), teacher-level bootstrap 95% CI (2,000 resamples) and the leave-one-teacher-out range.
Covers cross-dataset stability per metric and cross-student (Phi-3-Mini x Llama-3.2-1B) FOTU / SOTU per dataset.
Per-student SOTU is the normalized entropy of the cached hazard masses (pu_percentage_bins).
Inputs: $OUT/results/sotu/{cells,per_student}.csv (build_sotu.py). Outputs: stability_stats.csv, $OUT/tex/stability_ci.tex.
"""

import logging
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from analysis.scripts import common as C

logger = logging.getLogger(__name__)
SRC = os.path.join(C.RESULTS, 'sotu')
OUT = os.path.join(C.RESULTS, 'stability_stats')
MANUAL = C.TEX
N_BOOT = 2000
PAIRS = [('gpqa', 'lsat'), ('gpqa', 'math'), ('lsat', 'math')]
METRICS = [('eff_token_length', 'Token length'), ('red_frac', 'Redundancy'), ('bt_steps', 'Backtracking'),
           ('pu_avg_correctness', 'FOTU'), ('sotu_a', 'SOTU'),
           ('accuracy', 'Accuracy')]


def sp(x, y) -> float:
    r = spearmanr(x, y)[0]
    return float(r) if np.isfinite(r) else np.nan


def stars(p: float) -> str:
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''


def uncertainty(X: np.ndarray, Y: np.ndarray, rng) -> dict:
    """rho, permutation p, teacher bootstrap CI and leave-one-out range for (n_teachers, k) arrays.

    With k > 1 paired columns the statistic is the mean of the k rhos and no permutation p is computed.
    """
    n = X.shape[0]

    def stat(idx):
        return float(np.nanmean([sp(X[idx, j], Y[idx, j]) for j in range(X.shape[1])]))

    rho = stat(np.arange(n))
    boots = np.array([stat(rng.integers(0, n, n)) for _ in range(N_BOOT)])
    boots = boots[np.isfinite(boots)]
    loo = [stat(np.delete(np.arange(n), i)) for i in range(n)]
    p = C.perm_spearman(X[:, 0], Y[:, 0])[1] if X.shape[1] == 1 else np.nan
    return {'rho': rho, 'p_perm': p, 'ci_lo': float(np.percentile(boots, 2.5)), 'ci_hi': float(np.percentile(boots, 97.5)),
            'loo_min': float(min(loo)), 'loo_max': float(max(loo))}


def student_sotu_a(conn) -> pd.DataFrame:
    """SOTU per (dataset, student, teacher): normalized entropy of the cached hazard masses (pu_percentage_bins)."""
    tab = {v: k for k, v in C.STUDENTS.items()}
    q = (f"SELECT LOWER(dataset) AS dataset, teacher_model AS model, student_model, bin_center, hazard_prob FROM pu_percentage_bins "
         f"WHERE teacher_model IN ({C._in(C.PAPER_TEACHERS)})")
    b = pd.read_sql_query(q, conn)
    b['student'] = b.student_model.map(tab)   # students outside C.STUDENTS map to None and are dropped
    b = b.dropna(subset=['student'])
    def ent(g):
        m = g.sort_values('bin_center').hazard_prob.fillna(0.0).to_numpy(float)
        q = m / m.sum()
        return float(-(q * np.log(q + 1e-12)).sum() / np.log(len(q)))
    return b.groupby(['dataset', 'student', 'model']).apply(ent).rename('sotu_a').reset_index()


def build(cell: pd.DataFrame, ps: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(C.SEED)
    rows = []
    for col, lab in METRICS:
        piv = cell.pivot(index='model', columns='dataset', values=col)
        for a, b in PAIRS:
            u = uncertainty(piv[[a]].to_numpy(), piv[[b]].to_numpy(), rng)
            rows.append({'scope': 'cross_dataset', 'metric': lab, 'pair': f'{a}-{b}', 'n': len(piv), **u})
        u = uncertainty(piv[[a for a, _ in PAIRS]].to_numpy(), piv[[b for _, b in PAIRS]].to_numpy(), rng)
        rows.append({'scope': 'cross_dataset', 'metric': lab, 'pair': 'mean', 'n': len(piv), **u})
    for col, lab in [('fotu', 'FOTU'), ('sotu_a', 'SOTU')]:
        P = {ds: ps[ps.dataset == ds].pivot(index='model', columns='student', values=col) for ds in C.DATASETS}
        for ds in C.DATASETS:
            u = uncertainty(P[ds][['phi']].to_numpy(), P[ds][['llama']].to_numpy(), rng)
            rows.append({'scope': 'cross_student', 'metric': lab, 'pair': ds, 'n': len(P[ds]), **u})
        X = np.column_stack([P[ds].phi.to_numpy() for ds in C.DATASETS])
        Y = np.column_stack([P[ds].llama.to_numpy() for ds in C.DATASETS])
        assert all((P[ds].index == P['math'].index).all() for ds in C.DATASETS)
        u = uncertainty(X, Y, rng)
        rows.append({'scope': 'cross_student', 'metric': lab, 'pair': 'mean', 'n': len(P['math']), **u})
    return pd.DataFrame(rows)


def tex(df: pd.DataFrame) -> str:
    def cellstr(r):
        s = f"{r.rho:.3f}{stars(r.p_perm) if np.isfinite(r.p_perm) else ''}"
        return f"{s} {{\\scriptsize[{r.ci_lo:.2f}, {r.ci_hi:.2f}]}}"
    L = [r"\begin{table}[H]", r"\centering",
         r"\caption{Generated caption. Stability Spearman $\rho$ ($n=12$ teachers) with teacher-level bootstrap 95\% CIs "
         r"(2{,}000 resamples) in brackets. Stars: two-sided label-permutation $p$ ($10^5$ shuffles); * $p<.05$, ** $p<.01$, "
         r"*** $p<.001$. Mean columns: mean of the three pairwise $\rho$, CI from joint teacher resampling.}",
         r"\label{tab:stability_ci}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{lcccc}", r"\toprule",
         r"Cross-dataset & GPQA--LSAT & GPQA--MATH & LSAT--MATH & Mean \\", r"\midrule"]
    cd = df[df.scope == 'cross_dataset']
    for lab in cd.metric.unique():
        g = cd[cd.metric == lab].set_index('pair')
        L.append(f"{lab} & " + " & ".join(cellstr(g.loc[k]) for k in ['gpqa-lsat', 'gpqa-math', 'lsat-math', 'mean']) + r" \\")
    L += [r"\midrule", r"Cross-student (Phi$\times$Llama) & MATH & GPQA & LSAT & Mean \\", r"\midrule"]
    cs = df[df.scope == 'cross_student']
    for lab in cs.metric.unique():
        g = cs[cs.metric == lab].set_index('pair')
        L.append(f"{lab} & " + " & ".join(cellstr(g.loc[k]) for k in ['math', 'gpqa', 'lsat', 'mean']) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


def main():
    C.setup_logging('build_stability_stats')
    os.makedirs(OUT, exist_ok=True)
    cell = pd.read_csv(os.path.join(SRC, 'cells.csv'))
    ps = pd.read_csv(os.path.join(SRC, 'per_student.csv'))
    sa = student_sotu_a(C.connect())
    ps = ps.merge(sa, left_on=['dataset', 'student', 'teacher'], right_on=['dataset', 'student', 'model'], how='left', suffixes=('', '_y'))
    assert ps.sotu_a.notna().all(), ps[ps.sotu_a.isna()][['dataset', 'student', 'teacher']]
    df = build(cell, ps)
    df.to_csv(os.path.join(OUT, 'stability_stats.csv'), index=False)
    logger.info(f"\n{df.to_string()}")
    path = os.path.join(MANUAL, 'stability_ci.tex')
    t = C.keep_caption(path, tex(df))
    open(path, 'w').write(t)
    logger.info("Done.")


if __name__ == '__main__':
    main()
