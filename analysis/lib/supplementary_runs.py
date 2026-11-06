"""
supplementary_runs.py: FOTU helpers for supplementary transfer-utility runs, plus two sensitivity checks:
(A) token-percentile prefixes on GPQA vs the default sentence-step prefixes;
(B) continuation budget on the first 500 MATH problems (512 / 1024 / 2048 tokens).
"""

import glob
import json
import logging
import os
import pickle
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.utils.tu_unification import RIGHT_EDGE_GRID, assign_right_edge_bin

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

from analysis import paths as _P  # noqa: E402
TOKEN_PREFIX = _P.data('appendix', 'token_prefix')   # token-percentile prefix rollouts (data bundle)
BUDGET = _P.data('appendix')                         # continuation-budget runs: appendix/budget_<n>/ (not in the bundle)
DB_PATH = _P.DB_PATH
OUT_DIR = os.path.join(_P.RESULTS, 'supplementary_runs')
os.makedirs(OUT_DIR, exist_ok=True)
NBINS = len(RIGHT_EDGE_GRID)
BIN_IDX = {int(x): i for i, x in enumerate(RIGHT_EDGE_GRID)}


def teacher_correct_indices(conn, dataset, teacher_db_name):
    q = "SELECT trace_index FROM traces WHERE dataset=? AND model=? AND score>0.5"
    return {r[0] for r in conn.execute(q, (dataset, teacher_db_name)).fetchall()}


def fotu_from_rows(rows, keep_indices):
    """Trace-curve FOTU (interpolate between observed bins, carry the last forward) from raw rows.

    rows: dicts with index, num_steps, total_steps, score. keep_indices: teacher-correct trace indices.
    """
    by_trace = defaultdict(list)
    for r in rows:
        idx = int(r['index'])
        if idx not in keep_indices or not int(r['total_steps']):
            continue
        pct = int(r['num_steps']) / int(r['total_steps']) * 100
        by_trace[idx].append((pct, 1.0 if r['score'] else 0.0))
    if not by_trace:
        return np.nan, 0
    M = np.full((len(by_trace), NBINS), np.nan)
    for ti, (idx, samples) in enumerate(sorted(by_trace.items())):
        bin_scores = defaultdict(list)
        for pct, sc in samples:
            b = assign_right_edge_bin(pct)
            if b is not None:
                bin_scores[b].append(sc)
        if not bin_scores:
            continue
        obs = sorted(bin_scores)
        for b in obs:
            M[ti, BIN_IDX[b]] = np.mean(bin_scores[b])
        xi = np.array([BIN_IDX[b] for b in obs])
        if len(obs) >= 2:
            fill = np.arange(xi[0], xi[-1] + 1)
            M[ti, fill] = np.interp(fill, xi, M[ti, xi])
        M[ti, BIN_IDX[obs[-1]] + 1:] = M[ti, BIN_IDX[obs[-1]]]
    with np.errstate(invalid='ignore'):
        col = np.nanmean(M, axis=0)
    col = col[~np.isnan(col)]
    return (float(col.mean()) if col.size else np.nan), len(by_trace)


def load_cells(pattern):
    """Yield (teacher_hf, student_hf, rows) from merged PU pkls matching glob pattern."""
    for f in sorted(glob.glob(pattern)):
        d = pickle.load(open(f, 'rb'))
        yield d['metadata']['teacher_model'], d['metadata']['student_model'], d['data']


def canonical_fotu(conn, dataset, student_like, restrict_indices=None):
    """Teacher-level FOTU from pu_trace_metrics (mean trace_fotu, teacher-correct)."""
    q = ("SELECT teacher_model, trace_index, trace_fotu FROM pu_trace_metrics "
         "WHERE dataset=? AND student_model LIKE ? AND teacher_score>0.5")
    df = pd.read_sql_query(q, conn, params=(dataset, student_like))
    if restrict_indices is not None:
        df = df[df.trace_index.isin(restrict_indices)]
    return df.groupby('teacher_model').trace_fotu.mean()


def main():
    logger.info(f"Starting supplementary_runs: ts={datetime.now()}, user={os.getenv('USER')}")
    conn = sqlite3.connect(DB_PATH)
    report = {}

    # ---------- (A) token prefix on GPQA ----------
    stu_like = {'microsoft/Phi-3-mini-128k-instruct': '%phi_3_mini%',
                'meta-llama/Llama-3.2-1B-Instruct': '%llama_3_2_1b%'}
    recs = []
    for teacher, student, rows in load_cells(
            os.path.join(TOKEN_PREFIX, 'gpqa', '*', 'pu_*.pkl')):
        db_teacher = teacher.replace('/', '_')
        keep = teacher_correct_indices(conn, 'gpqa', db_teacher)
        f, n = fotu_from_rows(rows, keep)
        recs.append({'teacher': db_teacher, 'student': student, 'token_fotu': f, 'n_traces': n})
    tdf = pd.DataFrame(recs)
    if not tdf.empty:
        rows_out = []
        for student, g in tdf.groupby('student'):
            canon = canonical_fotu(conn, 'gpqa', stu_like[student])
            m = g.set_index('teacher').join(canon.rename('step_fotu')).dropna()
            rho, p = spearmanr(m.token_fotu, m.step_fotu)
            rows_out.append({'student': student, 'n_teachers': len(m), 'rho': rho, 'p': p})
            m.to_csv(os.path.join(OUT_DIR, f"token_vs_step_{student.split('/')[-1]}.csv"))
        report['token_prefix'] = rows_out
        logger.info("token prefix:\n%s", pd.DataFrame(rows_out))

    # ---------- (B) budget sensitivity on MATH-500 ----------
    budget_fotu = {}
    for budget in ['512', '2048']:
        recs = []
        for teacher, student, rows in load_cells(
                os.path.join(BUDGET, f'budget_{budget}', 'math', '*', 'pu_*.pkl')):
            db_teacher = teacher.replace('/', '_')
            keep = teacher_correct_indices(conn, 'math', db_teacher)
            f, n = fotu_from_rows(rows, keep)
            recs.append({'teacher': db_teacher, 'fotu': f, 'n_traces': n})
        if recs:
            budget_fotu[budget] = pd.DataFrame(recs).set_index('teacher').fotu
    if budget_fotu:
        # default 1024-token budget, restricted to the first 500 problems
        canon = canonical_fotu(conn, 'math', '%phi_3_mini%', restrict_indices=set(range(500)))
        cmp = pd.DataFrame({'fotu_1024': canon, **{f'fotu_{b}': v for b, v in budget_fotu.items()}}).dropna()
        cmp.to_csv(os.path.join(OUT_DIR, 'budget_fotu.csv'))
        out = []
        for b in budget_fotu:
            rho, p = spearmanr(cmp['fotu_1024'], cmp[f'fotu_{b}'])
            out.append({'pair': f'1024~{b}', 'rho': rho, 'p': p, 'n': len(cmp)})
        if len(budget_fotu) == 2:
            rho, p = spearmanr(cmp['fotu_512'], cmp['fotu_2048'])
            out.append({'pair': '512~2048', 'rho': rho, 'p': p, 'n': len(cmp)})
        report['budget'] = out
        logger.info("continuation budget:\n%s", pd.DataFrame(out))

    with open(os.path.join(OUT_DIR, 'report.json'), 'w') as f:
        json.dump(report, f, indent=2, default=float)
    logger.info("Done.")


if __name__ == '__main__':
    main()
