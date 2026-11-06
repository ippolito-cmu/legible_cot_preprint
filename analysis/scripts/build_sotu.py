"""
build_sotu.py: SOTU for the 36 (dataset, teacher) cells under several hazard rules, the SOTU-dependent statistics,
and confidence intervals for the headline correlations (cluster bootstrap within cells; grouped jackknife over teachers).

SOTU is the entropy (normalised by log 50) of the bin where each teacher-correct trace is first solved by the student,
over 50 right-edge bins. Rule a is read from the metrics file; the others are recomputed:
  b  : all traces; traces solved with an empty prefix go in the first bin
  c  : traces solved with an empty prefix are dropped
  c1 : first correct among non-empty prefixes only (the empty-prefix row is ignored, the trace kept)
Cell values are the mean over Phi-3-Mini and Llama-3.2-1B.
Outputs ($OUT/results/sotu/): per_student.csv, cells.csv, claims.json, headline_ci.csv, full_results_sotu.csv,
ranktable_{a,b,c}.tex; also $OUT/tex/sotu_ranktable_c.tex.
"""

import json
import logging
import math
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as tdist

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from analysis.scripts import common as C

logger = logging.getLogger(__name__)
OUT = os.path.join(C.RESULTS, 'sotu')
DM = os.path.join(C.ROOT, 'scores', 'recomputed_cache', 'tables', 'dataset_model_metrics.csv')
AUDIT = os.path.join(C.ROOT, 'sotu', 'per_student_rules.json')   # reference per-cell SOTU under each hazard rule
MANUAL = C.TEX
RULES = ['b', 'c', 'c1']
NB = len(C.CURVES.GRID)
LOG50 = math.log(NB)
N_BOOT = 1000


def canon(t: str) -> str:
    """Teacher key used in the metrics tables (DeepSeek-R1-0528 name variants merged)."""
    return 'deepseek-r1-0528' if ('deepseek' in t.lower() and 'r1-0528' in t.lower()) else t


def hazard_bin_idx(p: float) -> int:
    """Index (0..49) of the right-edge hazard bin; 0% maps to the first bin."""
    p = float(p or 0.0)
    if p <= 1.0001:
        p *= 100.0
    return min(100, max(2, int(math.ceil(max(0.0, min(100.0, p)) / 2.0) * 2))) // 2 - 1


def entropy(idx: np.ndarray) -> float:
    """Normalised (log 50) entropy of first-correct bin indices; NaN entries ignored."""
    idx = idx[~np.isnan(idx)].astype(int)
    if idx.size == 0:
        return np.nan
    q = np.bincount(idx, minlength=NB) / idx.size
    q = q[q > 0]
    return float(-(q * np.log(q)).sum() / LOG50)


def fotu(M: np.ndarray) -> float:
    with np.errstate(invalid='ignore'):
        col = np.nanmean(M, axis=0) if len(M) else np.full(NB, np.nan)
    col = col[~np.isnan(col)]
    return float(col.mean()) if col.size else np.nan


def cell_arrays(df: pd.DataFrame) -> dict:
    """Per-trace arrays for one (dataset, student, teacher): curve matrix rows + first-correct bins under each rule."""
    df = df[df.teacher_score > 0.5]
    rows = C.rows_by_trace(df)                                  # 0-step rows excluded
    M, traces, fc1 = C.CURVES.trace_curve_matrix(rows)              # fc1: first correct among non-empty prefixes
    pos = {t: k for k, t in enumerate(traces)}
    allt = sorted(set(df.trace_index))
    Mf = np.full((len(allt), NB), np.nan)
    first = np.full(len(allt), np.nan)
    pct0 = np.zeros(len(allt), bool)
    c1 = np.full(len(allt), np.nan)
    corr = df[df.score > 0.5].groupby('trace_index').percentage_complete.min()
    for k, t in enumerate(allt):
        if t in pos:
            Mf[k] = M[pos[t]]
            if not np.isnan(fc1[pos[t]]):
                c1[k] = C.CURVES.BIN_IDX[int(fc1[pos[t]])]
        if t in corr.index:
            p0 = float(corr[t])
            first[k] = hazard_bin_idx(p0)
            pct0[k] = p0 <= 0
    b = first
    c = np.where(pct0, np.nan, first)
    return {'M': Mf, 'b': b, 'c': c, 'c1': c1, 'n': len(allt), 'n_pct0': int(pct0.sum())}


def load_cells() -> dict:
    """(ds, stu, teacher) -> cell arrays."""
    conn = C.connect()
    out = {}
    for ds in C.DATASETS:
        for stu in C.STUDENTS:
            df = C.load_pu(conn, ds, stu)
            for tch, g in df.groupby('teacher_model'):
                out[(ds, stu, tch)] = cell_arrays(g)
            logger.info(f"{ds}/{stu}: {df.teacher_model.nunique()} teachers, {len(df)} rows")
            del df
    return out


def acc_len(conn) -> dict:
    """(ds, teacher) -> (score array, token_count array) over all teacher traces."""
    out = {}
    for ds in C.DATASETS:
        q = ("SELECT t.model, t.score, e.token_count FROM traces t LEFT JOIN efficiency_metrics e "
             "ON e.dataset=t.dataset AND e.model=t.model AND e.trace_index=t.trace_index WHERE t.dataset=?")
        a = pd.read_sql_query(q, conn, params=(ds,))
        for m, g in a[a.model.isin(C.PAPER_TEACHERS)].groupby('model'):
            out[(ds, m)] = (g.score.to_numpy(float), g.token_count.to_numpy(float))
    return out


def per_student_table(cells: dict) -> pd.DataFrame:
    rec = []
    for (ds, stu, t), e in cells.items():
        rec.append({'dataset': ds, 'student': stu, 'teacher': t, 'model': canon(t), 'n_traces': e['n'],
                    'n_pct0': e['n_pct0'], 'fotu': fotu(e['M']), **{f'sotu_{r}': entropy(e[r]) for r in RULES}})
    return pd.DataFrame(rec)


def verify_vs_audit(ps: pd.DataFrame) -> dict:
    """Max |diff| of per-student b / c SOTU vs the reference values in AUDIT."""
    a = json.load(open(AUDIT))['cells']
    st = {'phi': C.STUDENTS['phi'], 'llama': C.STUDENTS['llama']}
    d = {'b': [], 'c': []}
    for _, r in ps.iterrows():
        k = f"{r.dataset}|{st[r.student]}|{r.teacher}"
        if k in a:
            for rule in d:
                if a[k][f'sotu_{rule}'] is not None:
                    d[rule].append(abs(a[k][f'sotu_{rule}'] - r[f'sotu_{rule}']))
    return {rule: {'n': len(v), 'max_abs_diff': float(max(v)) if v else None} for rule, v in d.items()}


def sp(x, y) -> float:
    return float(spearmanr(x, y)[0])


def claims(cell: pd.DataFrame, ps: pd.DataFrame) -> dict:
    """SOTU correlations, cross-dataset/student stability and top teachers under rules a, b, c and c1."""
    out = {}
    cols = {'a': 'sotu_a', **{r: f'sotu_{r}' for r in RULES}}
    for rule, col in cols.items():
        o = {}
        o['fotu~sotu'] = sp(cell.fotu, cell[col])
        o['sotu~len'] = sp(cell.eff_token_length, cell[col])
        o['sotu~acc'] = sp(cell.accuracy, cell[col])
        xd = {}
        piv = cell.pivot(index='model', columns='dataset', values=col)
        for a_, b_ in (('gpqa', 'lsat'), ('gpqa', 'math'), ('lsat', 'math')):
            xd[f'{a_}-{b_}'] = sp(piv[a_], piv[b_])
        xd['mean'] = float(np.mean(list(xd.values())))
        o['cross_dataset'] = xd
        if rule != 'a':
            xs = {}
            for ds in C.DATASETS:
                p = ps[ps.dataset == ds].pivot(index='model', columns='student', values=col)
                xs[ds] = sp(p.phi, p.llama)
            xs['mean'] = float(np.mean(list(xs.values())))
            o['cross_student'] = xs
        o['top1'] = {ds: cell[cell.dataset == ds].sort_values(col, ascending=False).model.iloc[0] for ds in C.DATASETS}
        o['per_dataset_rank_rho_vs_a'] = {ds: sp(cell[cell.dataset == ds].sotu_a, cell[cell.dataset == ds][col])
                                          for ds in C.DATASETS}
        out[rule] = o
    return out


def bootstrap_headline(cells: dict, al: dict, cell: pd.DataFrame) -> pd.DataFrame:
    """Cluster bootstrap (traces resampled within each (dataset, teacher, student) cell), 1,000 reps."""
    rng = np.random.default_rng(C.SEED)
    keys = [(ds, t) for ds in C.DATASETS for t in C.PAPER_TEACHERS]
    pairs = [('fotu', 'acc'), ('fotu', 'len')] + [(a, f'sotu_{r}') for r in RULES for a in ('fotu', 'len')]

    def metrics(resample: bool) -> pd.DataFrame:
        rec = []
        for ds, t in keys:
            r = {'fotu': [], **{f'sotu_{x}': [] for x in RULES}}
            for stu in C.STUDENTS:
                e = cells[(ds, stu, t)]
                idx = rng.integers(0, e['n'], e['n']) if resample else np.arange(e['n'])
                r['fotu'].append(fotu(e['M'][idx]))
                for x in RULES:
                    r[f'sotu_{x}'].append(entropy(e[x][idx]))
            sc, tok = al[(ds, t)]
            j = rng.integers(0, sc.size, sc.size) if resample else np.arange(sc.size)
            rec.append({k: float(np.nanmean(v)) for k, v in r.items()} | {'acc': float(np.nanmean(sc[j])),
                                                                          'len': float(np.nanmean(tok[j]))})
        return pd.DataFrame(rec)

    def corr(d):
        return {f'{a}~{b}': sp(d[a], d[b]) for a, b in pairs}

    point = corr(metrics(False))
    boots = defaultdict(list)
    for i in range(N_BOOT):
        for k, v in corr(metrics(True)).items():
            boots[k].append(v)
        if (i + 1) % 100 == 0:
            logger.info(f"bootstrap {i + 1}/{N_BOOT}")
    rows = []
    for k, v in boots.items():
        v = np.array(v)
        rows.append({'pair': k, 'point_rho': point[k], 'boot_mean': v.mean(), 'ci_lo': np.percentile(v, 2.5),
                     'ci_hi': np.percentile(v, 97.5), 'p_sign_flip': float(np.mean(np.sign(v) != np.sign(point[k])))})
    return pd.DataFrame(rows)


def grouped_jackknife(cell: pd.DataFrame, x: str, y: str, group: str = 'model') -> dict:
    """Delete-one-group jackknife CI for a pooled Spearman rho (Fisher z, t_{G-1}); groups = teachers by default."""
    z0 = np.arctanh(sp(cell[x], cell[y]))
    gs = sorted(cell[group].unique())
    zi = np.array([np.arctanh(sp(cell[cell[group] != g][x], cell[cell[group] != g][y])) for g in gs])
    G = len(gs)
    se = math.sqrt((G - 1) / G * ((zi - zi.mean()) ** 2).sum())
    q = tdist.ppf(.975, G - 1)
    return {'rho': float(np.tanh(z0)), 'ci_lo': float(np.tanh(z0 - q * se)), 'ci_hi': float(np.tanh(z0 + q * se)),
            'se_z': se, 'groups': G, 'loo_range': [float(np.tanh(zi.min())), float(np.tanh(zi.max()))]}


def tex_tables(cell: pd.DataFrame, rule: str) -> str:
    """Table 1 built with scoring_suite_unified.build_ranktable_tex, with the SOTU column computed under `rule`."""
    from src.scripts import scoring_suite_unified as SS
    dm = cell.copy()
    dm['pu_linearity_r2'] = dm[f'sotu_{rule}'] if rule != 'a' else dm['sotu_a']
    return SS.build_ranktable_tex(dm, logger)


def main():
    C.setup_logging('build_sotu')
    os.makedirs(OUT, exist_ok=True)
    cells = load_cells()
    ps = per_student_table(cells)
    ps.to_csv(os.path.join(OUT, 'per_student.csv'), index=False)
    ver = verify_vs_audit(ps)
    logger.info(f"check vs reference per-cell SOTU (sotu/per_student_rules.json): {ver}")
    dm = pd.read_csv(DM)
    dm = dm[dm.model.isin({canon(t) for t in C.PAPER_TEACHERS})].rename(columns={'pu_linearity_r2': 'sotu_a'})
    agg = ps.groupby(['dataset', 'model'])[['fotu'] + [f'sotu_{r}' for r in RULES]].mean().reset_index()
    cell = dm.merge(agg.rename(columns={'fotu': 'fotu_recomputed'}), on=['dataset', 'model'])
    assert len(cell) == 36, len(cell)
    cell['fotu'] = cell.pu_avg_correctness
    logger.info(f"FOTU recomputed vs [R] max |diff| {np.abs(cell.fotu - cell.fotu_recomputed).max():.2e}")
    cell.to_csv(os.path.join(OUT, 'cells.csv'), index=False)
    cl = claims(cell, ps)
    conn = C.connect()
    al = acc_len(conn)
    cl['grouped_jackknife_fotu~sotu'] = {r: grouped_jackknife(cell, 'fotu', f'sotu_{r}') for r in ['a'] + RULES}
    cl['grouped_jackknife_sotu~len'] = {r: grouped_jackknife(cell, 'eff_token_length', f'sotu_{r}') for r in ['a'] + RULES}
    cl['verify_vs_audit'] = ver
    cl['n_pct0_by_cell'] = {f'{d}/{s_}': int(g.n_pct0.sum()) for (d, s_), g in ps.groupby(['dataset', 'student'])}
    cl['n_traces_by_cell'] = {f'{d}/{s_}': int(g.n_traces.sum()) for (d, s_), g in ps.groupby(['dataset', 'student'])}
    json.dump(cl, open(os.path.join(OUT, 'claims.json'), 'w'), indent=1, default=str)
    logger.info(json.dumps({k: cl[k] for k in ['a', 'b', 'c', 'c1']}, indent=1, default=str))
    # App. E full_results SOTU cells (percent, 1 dp) under each rule
    fr = cell[['dataset', 'model', 'accuracy', 'sotu_a', 'sotu_b', 'sotu_c', 'sotu_c1']].copy()
    for r in ['a', 'b', 'c', 'c1']:
        fr[f'tex_{r}'] = (fr[f'sotu_{r}'] * 100).map(lambda v: f'{v:.1f}\\%')
        fr[f'rank_{r}'] = fr.groupby('dataset')[f'sotu_{r}'].rank(ascending=False, method='min').astype(int)
    fr.sort_values(['dataset', 'accuracy'], ascending=[True, False]).to_csv(os.path.join(OUT, 'full_results_sotu.csv'),
                                                                             index=False)
    for r in ['a', 'b', 'c']:
        tex = tex_tables(cell, r)
        open(os.path.join(OUT, f'ranktable_{r}.tex'), 'w').write(tex)
    open(os.path.join(MANUAL, 'sotu_ranktable_c.tex'), 'w').write(open(os.path.join(OUT, 'ranktable_c.tex')).read())
    hb = bootstrap_headline(cells, al, cell)
    hb.to_csv(os.path.join(OUT, 'headline_ci.csv'), index=False)
    logger.info(f"headline CIs:\n{hb.to_string()}")
    logger.info("Done.")


if __name__ == '__main__':
    main()
