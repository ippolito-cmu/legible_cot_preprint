"""
build_olmo_stability.py: Cross-student rank stability with OLMo-3-7B-Instruct as a third recipient (App. D, §5.2).
Per (dataset, recipient, teacher) computes FOTU on teacher-correct traces and SOTU under two hazard rules: (b) all
first-correct positions, (c) excluding traces already correct at 0% of the trace. Per student pair it reports Spearman
rho with permutation p, teacher-bootstrap 95% CI and leave-one-out range, plus an audit of the OLMo rows and a
sensitivity check restricted to OLMo cells sampled at temperature 0.
Outputs: $OUT/results/olmo_stability/, $OUT/tex/olmo_student_stability.tex.
Cache: $OUT/cache/olmo_pu_rows.parquet (delete to re-extract from the pickles).
"""

import ast
import gc
import json
import logging
import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'lib')))
from analysis.scripts import common as C
import mathverify_rankings as mvr  # SOTU hazard binning + entropy
from src.utils.tu_unification import RIGHT_EDGE_GRID

logger = logging.getLogger(__name__)
OLMO = os.path.join(C.ROOT, 'rollouts', 'olmo')
OUT = os.path.join(C.RESULTS, 'olmo_stability')
CACHE_ROWS = os.path.join(C.CACHE, 'olmo_pu_rows.parquet')
AUDIT_JSON = os.path.join(C.ROOT, 'sotu', 'per_student_rules.json')
TEX = os.path.join(C.TEX, 'olmo_student_stability.tex')
PAIRS = [('phi', 'llama'), ('phi', 'olmo'), ('llama', 'olmo')]
N_BOOT = 2000


def _truthy(v) -> float:
    return 1.0 if str(v).strip().lower() in ('true', '1', '1.0') else 0.0


def olmo_pkl(ds: str, teacher: str) -> str:
    """Path of the OLMo pickle for one cell; prefers the regraded file where it exists."""
    d = os.path.join(OLMO, ds, teacher)
    pg = os.path.join(d, 'pu_allenai_OLMo-3-7B-Instruct_papergrade.pkl')
    return pg if os.path.exists(pg) else os.path.join(d, 'pu_allenai_OLMo-3-7B-Instruct.pkl')


def extract_olmo_rows() -> tuple:
    """Load every OLMo pickle once and keep compact rows plus run metadata (pickles are large)."""
    frames, meta = [], []
    for ds in C.DATASETS:
        for t in C.PAPER_TEACHERS:
            p = olmo_pkl(ds, t)
            if not os.path.exists(p):
                logger.warning(f"MISSING {ds}/{t}: {p}")
                meta.append(dict(dataset=ds, teacher=t, path=p, missing=True))
                continue
            d = pickle.load(open(p, 'rb'))
            rows = d['data']
            gp = d['metadata'].get('generation_params', '')
            try:
                sp = ast.literal_eval(gp)['sampling_params'] if isinstance(gp, str) else gp['sampling_params']
            except Exception:
                sp = {}
            f = pd.DataFrame({'trace_index': [int(r['index']) for r in rows],
                              'num_steps': [int(r['num_steps']) for r in rows],
                              'total_steps': [int(r['total_steps']) for r in rows],
                              'score': [_truthy(r['score']) for r in rows]})
            f['percentage_complete'] = np.where(f.total_steps > 0, f.num_steps / f.total_steps.clip(lower=1) * 100, 0.0)
            f['dataset'], f['teacher_model'] = ds, t
            frames.append(f)
            meta.append(dict(dataset=ds, teacher=t, path=C.P.rel(p), missing=False, n_rows=len(f),
                             temperature=sp.get('temperature'), max_tokens=sp.get('max_tokens'),
                             collected_on=d['metadata'].get('collected_on'),
                             regrade=d['metadata'].get('regrade')))
            logger.info(f"{ds}/{t}: {len(f)} rows, temp={sp.get('temperature')}, max_tokens={sp.get('max_tokens')}")
            del d, rows
            gc.collect()
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(CACHE_ROWS)
    json.dump(meta, open(CACHE_ROWS.replace('.parquet', '_meta.json'), 'w'), indent=1, default=str)
    return df, meta


def sotu_bc(df: pd.DataFrame) -> tuple:
    """SOTU rules (b) and (c) for one cell from teacher-correct rows, including the 0-step row."""
    pos = df[df.score > 0.5]
    first = pos.groupby('trace_index').percentage_complete.min()
    grid = list(RIGHT_EDGE_GRID)
    hb, hc = dict.fromkeys(grid, 0), dict.fromkeys(grid, 0)
    for p0 in first.values:
        b = mvr.pct_to_right_edge_bin(p0)
        hb[b] += 1
        if p0 > 0:
            hc[b] += 1
    sb = mvr.hazard_entropy([hb[x] for x in grid])
    sc = mvr.hazard_entropy([hc[x] for x in grid]) if sum(hc.values()) else np.nan
    return sb, sc


def cell_metrics(df: pd.DataFrame, ds: str, stu: str, teacher: str) -> dict:
    """FOTU and SOTU (b, c) for one (dataset, recipient, teacher) on teacher-correct traces."""
    cur = C.teacher_curve(df)
    sb, sc = sotu_bc(df)
    return dict(dataset=ds, student=stu, teacher=teacher, n_traces=df.trace_index.nunique(),
                fotu=C.fotu_from_curve(cur), sotu_b=sb, sotu_c=sc)


def rho_stats(x: np.ndarray, y: np.ndarray, rng) -> dict:
    """Spearman rho, permutation p, teacher-bootstrap 95% CI, leave-one-out jackknife range."""
    rho, p = C.perm_spearman(x, y)
    n, bs = len(x), []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if len(np.unique(x[i])) > 1 and len(np.unique(y[i])) > 1:
            bs.append(spearmanr(x[i], y[i])[0])
    jk = [spearmanr(np.delete(x, k), np.delete(y, k))[0] for k in range(n)]
    return dict(rho=rho, p=p, n=n, ci_lo=float(np.nanpercentile(bs, 2.5)), ci_hi=float(np.nanpercentile(bs, 97.5)),
                jk_min=float(np.min(jk)), jk_max=float(np.max(jk)))


def stability(tm: pd.DataFrame, metric: str, rng, keep: dict = None, label: str = 'all') -> list:
    """Per-dataset, mean and pooled rho for each student pair on one metric."""
    out = []
    for a, b in PAIRS:
        per = []
        for ds in C.DATASETS:
            w = tm[tm.dataset == ds].pivot(index='teacher', columns='student', values=metric)
            if keep is not None:
                w = w[w.index.isin(keep[ds])]
            w = w[[a, b]].dropna()
            r = rho_stats(w[a].values, w[b].values, rng)
            out.append(dict(metric=metric, subset=label, pair=f'{a}x{b}', dataset=ds, **r))
            per.append((ds, w))
        out.append(dict(metric=metric, subset=label, pair=f'{a}x{b}', dataset='mean',
                        rho=float(np.mean([o['rho'] for o in out[-3:]]))))
        pooled = pd.concat([w.assign(dataset=ds) for ds, w in per])
        r = rho_stats(pooled[a].values, pooled[b].values, rng)
        out.append(dict(metric=metric, subset=label, pair=f'{a}x{b}', dataset='pooled', **r))
    return out


def stars(p: float) -> str:
    return '^{***}' if p < .001 else '^{**}' if p < .01 else '^{*}' if p < .05 else ''


def write_tex(st: pd.DataFrame) -> None:
    """Table with FOTU and SOTU (rule c) panels; rows are datasets + mean, columns the 3 student pairs."""
    pairs = ['phixllama', 'phixolmo', 'llamaxolmo']
    L = [r'\begin{table}[H]', r'\centering',
         r'\caption{Generated caption. Cross-student rank stability (Spearman $\rho$, $n=12$ canonical teachers) of FOTU '
         r'and SOTU (hazard rule (c)). Brackets: 95\% teacher-bootstrap CI (2{,}000 resamples). Two-sided permutation test, '
         r'$10^5$ shuffles; $^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.}',
         r'\label{tab:student_stability_olmo}', r'\begin{footnotesize}', r'\begin{sc}', r'\setlength{\tabcolsep}{4pt}',
         r'\begin{tabular}{lccc}', r'\toprule', r'Dataset & Phi$\times$Llama & Phi$\times$OLMo & Llama$\times$OLMo \\']
    for metric, head in [('fotu', 'FOTU'), ('sotu_c', 'SOTU')]:
        L += [r'\midrule', rf'\multicolumn{{4}}{{l}}{{\textit{{{head}}}}} \\']
        s = st[(st.metric == metric) & (st.subset == 'all')]
        for ds, name in [('math', 'MATH'), ('gpqa', 'GPQA'), ('lsat', 'LSAT'), ('mean', 'Mean')]:
            cells = []
            for pr in pairs:
                r = s[(s.pair == pr) & (s.dataset == ds)].iloc[0]
                if ds == 'mean':
                    cells.append(f'${r.rho:+.3f}$')
                else:
                    cells.append(f'${r.rho:+.3f}{stars(r.p)}$ {{\\scriptsize[{r.ci_lo:.2f}, {r.ci_hi:.2f}]}}')
            L.append(f'{name} & ' + ' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{sc}', r'\end{footnotesize}', r'\end{table}']
    open(TEX, 'w').write('\n'.join(L) + '\n')
    logger.info(f"wrote {TEX}")


def main():
    C.setup_logging('build_olmo_stability')
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(CACHE_ROWS):
        olmo = pd.read_parquet(CACHE_ROWS)
        meta = json.load(open(CACHE_ROWS.replace('.parquet', '_meta.json')))
        logger.info(f"loaded cached OLMo rows: {len(olmo)}")
    else:
        olmo, meta = extract_olmo_rows()
    conn = C.connect()
    rng = np.random.default_rng(C.SEED)
    tms, audit = [], []
    for ds in C.DATASETS:
        tmeta = C.traces_meta(conn, ds)
        n_db = tmeta.groupby('model').trace_index.nunique()
        ok = tmeta[tmeta.t_score > 0.5][['model', 'trace_index']].rename(columns={'model': 'teacher_model'})
        pus = {stu: C.load_pu(conn, ds, stu) for stu in C.STUDENTS}
        o = olmo[olmo.dataset == ds].merge(ok, on=['teacher_model', 'trace_index'])
        for t in C.PAPER_TEACHERS:
            for stu, df in pus.items():
                tms.append(cell_metrics(df[(df.teacher_model == t) & (df.teacher_score > 0.5)], ds, stu, t))
            g = o[o.teacher_model == t]
            if len(g):
                tms.append(cell_metrics(g, ds, 'olmo', t))
            # row audit: OLMo (trace, num_steps) keys vs the Phi DB rows for the same teacher
            oa = olmo[(olmo.dataset == ds) & (olmo.teacher_model == t)]
            ph = pus['phi'][pus['phi'].teacher_model == t]
            ko, kp = set(zip(oa.trace_index, oa.num_steps)), set(zip(ph.trace_index, ph.num_steps))
            m = next((x for x in meta if x['dataset'] == ds and x['teacher'] == t), {})
            audit.append(dict(dataset=ds, teacher=t, db_traces=int(n_db.get(t, 0)), olmo_traces=oa.trace_index.nunique(),
                              olmo_rows=len(oa), phi_rows=len(ph), shared_keys=len(ko & kp),
                              phi_keys_covered=len(ko & kp) / max(len(kp), 1), olmo_only_keys=len(ko - kp),
                              temperature=m.get('temperature'), max_tokens=m.get('max_tokens'), path=m.get('path')))
    tm = pd.DataFrame(tms)
    au = pd.DataFrame(audit)
    tm.to_csv(os.path.join(OUT, 'teacher_metrics.csv'), index=False)
    au.to_csv(os.path.join(OUT, 'olmo_rows_audit.csv'), index=False)
    logger.info("row audit:\n" + au.drop(columns=['path']).to_string())

    # check Phi/Llama SOTU (b, c) against the reference values in AUDIT_JSON
    aj = json.load(open(AUDIT_JSON))['cells']
    dif = []
    for r in tm[tm.student != 'olmo'].itertuples():
        c = aj.get(f"{r.dataset}|{C.STUDENTS[r.student]}|{r.teacher}")
        if c:
            dif.append(max(abs(r.sotu_b - c['sotu_b']), abs(r.sotu_c - (c['sotu_c'] if c['sotu_c'] is not None else np.nan))))
    logger.info(f"SOTU b/c vs sotu/per_student_rules.json: {len(dif)} cells matched, max |diff| {np.nanmax(dif) if dif else None}")

    st = []
    for metric in ['fotu', 'sotu_b', 'sotu_c']:
        st += stability(tm, metric, rng)
    # sensitivity: keep only OLMo cells sampled at temperature 0
    t0 = {ds: set(au[(au.dataset == ds) & (au.temperature.fillna(0).astype(float) == 0.0)].teacher) for ds in C.DATASETS}
    if any(len(v) < 12 for v in t0.values()):
        for metric in ['fotu', 'sotu_c']:
            st += stability(tm, metric, rng, keep=t0, label='olmo_temp0_only')
    st = pd.DataFrame(st)
    st.to_csv(os.path.join(OUT, 'stability.csv'), index=False)
    logger.info("stability:\n" + st.to_string())
    write_tex(st)
    json.dump(dict(git=C.git_hash(), olmo_rows=C.P.rel(CACHE_ROWS), audit_json=C.P.rel(AUDIT_JSON),
                   n_perm=C.N_PERM, n_boot=N_BOOT, seed=C.SEED, temp0_teachers={k: sorted(v) for k, v in t0.items()},
                   sotu_check_max_abs_diff=float(np.nanmax(dif)) if dif else None),
              open(os.path.join(OUT, 'provenance.json'), 'w'), indent=1)
    logger.info("Done.")


if __name__ == '__main__':
    main()
