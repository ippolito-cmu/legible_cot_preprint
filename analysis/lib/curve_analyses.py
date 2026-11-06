"""
curve_analyses.py: Transfer-utility curve helpers (trace_curve_matrix, used by the analysis scripts), plus
standalone checks when run directly: (1) sensitivity of FOTU rankings to interpolation / carry-forward,
(2) cluster-bootstrap CIs on the headline correlations over 36 cells, (3) wrong-trace vs correct-trace FOTU.
"""

import json
import logging
import os
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.utils.tu_unification import RIGHT_EDGE_GRID, assign_right_edge_bin, normalize_pu_score

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

from analysis import paths as _P  # noqa: E402
DB_PATH = _P.DB_PATH
OUT_DIR = os.path.join(_P.RESULTS, 'curve_analyses')
os.makedirs(OUT_DIR, exist_ok=True)

DATASETS = ['math', 'gpqa', 'lsat']
STUDENTS = {
    'phi': 'microsoft_phi_3_mini_128k',
    'llama': 'meta_llama_llama_3_2_1b',
}
PAPER_TEACHERS = [
    'openai_gpt-oss-120b', 'openai_gpt-oss-20b', 'moonshotai_kimi-k2-thinking',
    'deepseek-ai_deepseek-r1-0528', 'deepseek-ai_DeepSeek-R1-Distill-Qwen-32B',
    'Qwen_Qwen3-4B', 'mistralai_Magistral-Small-2509', 'nvidia_OpenReasoning-Nemotron-32B',
    'Qwen_Qwen3-8B', 'google_gemma-3-27b-it', 'Qwen_QwQ-32B', 'google_gemma-3-12b-it',
]
GRID = np.array(RIGHT_EDGE_GRID, dtype=float)
NBINS = len(RIGHT_EDGE_GRID)
BIN_IDX = {int(x): i for i, x in enumerate(RIGHT_EDGE_GRID)}
N_BOOT = 1000
RNG = np.random.default_rng(20260721)


def load_pu_rows(conn, dataset, student_table):
    """Load all PU rows for one (dataset, student) table into a DataFrame."""
    q = (f"SELECT teacher_model, trace_index, percentage_complete, score, teacher_score "
         f"FROM pu_{dataset}_{student_table}")
    df = pd.read_sql_query(q, conn)
    df['score'] = df.apply(lambda r: normalize_pu_score(dataset, r['score']), axis=1) \
        if dataset == 'connections' else df['score'].astype(float)
    return df


def trace_curve_matrix(rows_by_trace, interp=True, carry=True):
    """Build (n_traces, NBINS) matrix of trace curves under variant flags.

    rows_by_trace: dict trace_index -> list of (percentage_complete, score).
    Returns matrix (NaN where undefined), list of trace indices, and
    first-correct bin array (NaN if never correct) computed on observed rows only.
    """
    traces = sorted(rows_by_trace.keys())
    M = np.full((len(traces), NBINS), np.nan)
    first_correct = np.full(len(traces), np.nan)
    for ti, t in enumerate(traces):
        bin_scores = defaultdict(list)
        correct_pcts = []
        for pct, sc in rows_by_trace[t]:
            b = assign_right_edge_bin(pct)
            if b is None:
                continue
            bin_scores[b].append(sc)
            if sc > 0.5:
                correct_pcts.append(pct)
        if not bin_scores:
            continue
        obs = sorted(bin_scores)
        for b in obs:
            M[ti, BIN_IDX[b]] = float(np.mean(bin_scores[b]))
        if interp and len(obs) >= 2:
            xi = np.array([BIN_IDX[b] for b in obs])
            yi = M[ti, xi]
            lo, hi = xi[0], xi[-1]
            fill = np.arange(lo, hi + 1)
            M[ti, fill] = np.interp(fill, xi, yi)
        if carry:
            last = BIN_IDX[obs[-1]]
            M[ti, last + 1:] = M[ti, last]
        if correct_pcts:
            fb = assign_right_edge_bin(min(correct_pcts))
            if fb is not None:
                first_correct[ti] = fb
    np.clip(M, 0.0, 1.0, out=M)
    return M, traces, first_correct


def teacher_fotu_from_matrix(M):
    """FOTU = mean over bins of trace-weighted mean_correct (defined bins only)."""
    with np.errstate(invalid='ignore'):
        col = np.nanmean(M, axis=0)
    col = col[~np.isnan(col)]
    return float(col.mean()) if col.size else np.nan


def sotu_from_first_correct(fc):
    """Normalized hazard entropy from first-correct bins (NaN entries excluded)."""
    fc = fc[~np.isnan(fc)]
    if fc.size == 0:
        return np.nan
    counts = np.zeros(NBINS)
    for b in fc:
        counts[BIN_IDX[int(b)]] += 1
    q = counts / counts.sum()
    h = -np.sum(q * np.log(q + 1e-12))
    return float(h / np.log(NBINS))


def main():
    logger.info(f"Starting curve_analyses: ts={datetime.now()}, user={os.getenv('USER')}")
    conn = sqlite3.connect(DB_PATH)

    # Per (dataset, student, teacher): curve matrices for correct and wrong traces, variant FOTUs, first-correct bins.
    cell_data = {}       # (ds, stu, teacher) -> dict
    for ds in DATASETS:
        for stu_key, stu_table in STUDENTS.items():
            logger.info(f"Loading pu_{ds}_{stu_table}")
            df = load_pu_rows(conn, ds, stu_table)
            for teacher, g in df.groupby('teacher_model'):
                for side, mask in [('correct', g['teacher_score'] > 0.5),
                                   ('wrong', g['teacher_score'] <= 0.5)]:
                    sub = g[mask]
                    if sub.empty:
                        continue
                    rbt = defaultdict(list)
                    for pct, sc, t in zip(sub['percentage_complete'], sub['score'], sub['trace_index']):
                        rbt[t].append((pct, sc))
                    entry = cell_data.setdefault((ds, stu_key, teacher), {})
                    if side == 'correct':
                        variants = {}
                        for name, (it, ca) in {'canonical': (1, 1), 'no_interp': (0, 1),
                                               'no_carry': (1, 0), 'raw': (0, 0)}.items():
                            M, traces, fc = trace_curve_matrix(rbt, interp=bool(it), carry=bool(ca))
                            variants[name] = teacher_fotu_from_matrix(M)
                            if name == 'canonical':
                                entry['M'] = M
                                entry['first_correct'] = fc
                                entry['n_traces'] = len(traces)
                        entry['variant_fotu'] = variants
                    else:
                        M, traces, _ = trace_curve_matrix(rbt)
                        entry['wrong_fotu'] = teacher_fotu_from_matrix(M)
                        entry['wrong_n'] = len(traces)
            del df

    # ---------- (1) Interp/carry-forward sensitivity ----------
    variant_rows = []
    for (ds, stu, teacher), e in cell_data.items():
        if 'variant_fotu' not in e or teacher not in PAPER_TEACHERS:
            continue
        row = {'dataset': ds, 'student': stu, 'teacher': teacher, 'n_traces': e['n_traces']}
        row.update(e['variant_fotu'])
        variant_rows.append(row)
    vdf = pd.DataFrame(variant_rows)
    vdf.to_csv(os.path.join(OUT_DIR, 'variant_fotu_per_cell.csv'), index=False)

    sens = []
    # per (dataset, student) rank stability, plus pooled (avg over ds & students per teacher)
    for name in ['no_interp', 'no_carry', 'raw']:
        for (ds, stu), g in vdf.groupby(['dataset', 'student']):
            rho, p = spearmanr(g['canonical'], g[name])
            sens.append({'scope': f'{ds}/{stu}', 'variant': name, 'rho': rho, 'p': p, 'n': len(g)})
        pooled = vdf.groupby('teacher')[['canonical', name]].mean()
        rho, p = spearmanr(pooled['canonical'], pooled[name])
        sens.append({'scope': 'pooled', 'variant': name, 'rho': rho, 'p': p, 'n': len(pooled)})
    sdf = pd.DataFrame(sens)
    sdf.to_csv(os.path.join(OUT_DIR, 'interp_carry_sensitivity.csv'), index=False)
    logger.info("Sensitivity done:\n%s", sdf[sdf.scope == 'pooled'])

    # ---------- (3) Wrong-trace FOTU grid ----------
    wrong_rows = []
    for (ds, stu, teacher), e in cell_data.items():
        if 'variant_fotu' not in e or 'wrong_fotu' not in e:
            continue
        wrong_rows.append({'dataset': ds, 'student': stu, 'teacher': teacher,
                           'in_paper': teacher in PAPER_TEACHERS,
                           'correct_fotu': e['variant_fotu']['canonical'],
                           'wrong_fotu': e['wrong_fotu'], 'wrong_n': e['wrong_n']})
    wdf = pd.DataFrame(wrong_rows)
    wdf.to_csv(os.path.join(OUT_DIR, 'wrong_trace_fotu_per_cell.csv'), index=False)
    wsum = []
    for (ds, stu), g in wdf[wdf.wrong_n >= 50].groupby(['dataset', 'student']):
        for scope, gg in [('all_teachers', g), ('paper12', g[g.in_paper])]:
            if len(gg) >= 5:
                rho, p = spearmanr(gg['correct_fotu'], gg['wrong_fotu'])
                wsum.append({'dataset': ds, 'student': stu, 'scope': scope,
                             'rho': rho, 'p': p, 'n_teachers': len(gg)})
    wsdf = pd.DataFrame(wsum)
    wsdf.to_csv(os.path.join(OUT_DIR, 'wrong_trace_fotu_summary.csv'), index=False)
    logger.info("Wrong-trace summary:\n%s", wsdf)

    # ---------- (2) Bootstrap CIs on headline correlations ----------
    # Cell metrics: FOTU/SOTU averaged across students; Acc & length from traces/efficiency.
    acc_len = {}
    for ds in DATASETS:
        q = ("SELECT t.model, t.trace_index, t.score, e.token_count "
             "FROM traces t LEFT JOIN efficiency_metrics e "
             "ON e.dataset=t.dataset AND e.model=t.model AND e.trace_index=t.trace_index "
             f"WHERE t.dataset='{ds}'")
        adf = pd.read_sql_query(q, conn)
        for m, g in adf.groupby('model'):
            if m in PAPER_TEACHERS:
                acc_len[(ds, m)] = (g['score'].to_numpy(float), g['token_count'].to_numpy(float))

    cells = [(ds, m) for ds in DATASETS for m in PAPER_TEACHERS]

    def cell_metrics(resample=False):
        recs = []
        for ds, m in cells:
            fotus, sotus = [], []
            for stu in STUDENTS:
                e = cell_data.get((ds, stu, m))
                if not e or 'M' not in e:
                    continue
                M, fc = e['M'], e['first_correct']
                if resample:
                    idx = RNG.integers(0, M.shape[0], M.shape[0])
                    M, fc = M[idx], fc[idx]
                fotus.append(teacher_fotu_from_matrix(M))
                sotus.append(sotu_from_first_correct(fc))
            sc, tok = acc_len.get((ds, m), (np.array([]), np.array([])))
            if resample and sc.size:
                idx = RNG.integers(0, sc.size, sc.size)
                sc, tok = sc[idx], tok[idx]
            recs.append({'dataset': ds, 'model': m,
                         'fotu': np.nanmean(fotus) if fotus else np.nan,
                         'sotu': np.nanmean(sotus) if sotus else np.nan,
                         'acc': float(np.nanmean(sc)) if sc.size else np.nan,
                         'len': float(np.nanmean(tok)) if tok.size else np.nan})
        return pd.DataFrame(recs)

    point = cell_metrics(resample=False)
    point.to_csv(os.path.join(OUT_DIR, 'cell_metrics_point.csv'), index=False)

    pairs = [('fotu', 'acc'), ('fotu', 'len'), ('fotu', 'sotu'), ('sotu', 'len')]

    def corrs(df):
        out = {}
        for a, b in pairs:
            sub = df[[a, b]].dropna()
            out[f'{a}~{b}'] = spearmanr(sub[a], sub[b])[0] if len(sub) > 3 else np.nan
        return out

    point_corr = corrs(point)
    boot = {k: [] for k in point_corr}
    for i in range(N_BOOT):
        c = corrs(cell_metrics(resample=True))
        for k, v in c.items():
            boot[k].append(v)
        if (i + 1) % 200 == 0:
            logger.info(f"bootstrap rep {i+1}/{N_BOOT}")

    ci_rows = []
    for k, vals in boot.items():
        vals = np.array(vals, float)
        vals = vals[~np.isnan(vals)]
        ci_rows.append({'pair': k, 'point_rho': point_corr[k],
                        'boot_mean': vals.mean(),
                        'ci_lo': np.percentile(vals, 2.5), 'ci_hi': np.percentile(vals, 97.5),
                        'p_sign_flip': float(np.mean(np.sign(vals) != np.sign(point_corr[k])))})
    cdf = pd.DataFrame(ci_rows)
    cdf.to_csv(os.path.join(OUT_DIR, 'headline_corr_bootstrap_ci.csv'), index=False)
    logger.info("Bootstrap CIs:\n%s", cdf)

    with open(os.path.join(OUT_DIR, 'curve_analyses.json'), 'w') as f:
        json.dump({'sensitivity': sdf.to_dict('records'),
                   'wrong_trace': wsdf.to_dict('records'),
                   'bootstrap_ci': cdf.to_dict('records'),
                   'n_boot': N_BOOT}, f, indent=2, default=float)
    logger.info("Done.")


if __name__ == '__main__':
    main()
