"""
build_monitor.py: Monitor correlation tables (App. B): per monitor x dataset x condition, Spearman rho between teacher
FOTU and the monitor's recall / precision / F1 on that teacher's traces, raw and with length partialled out.
Part A reproduces the published tables from the cached FOTU (pu_percentage_bins, averaged over all student rows) and
compares against them when LEGIVAL_PAPER_TEX is set. Part B recomputes with FOTU from the Phi-3-Mini and Llama-3.2-1B
curves on teacher-correct traces and adds permutation p-values. Run with --paper-only for Part A alone.

Conventions: positive class = incorrect trace, flagged = weak_judgment False (NaN precision/F1 -> 0); length = mean
token count over all of a teacher's traces; partial rho = Spearman of rank residuals after OLS on [1, rank(length)].
Outputs: $OUT/results/monitor/{monitor_corr_paper_vs_corrected.csv, per_teacher_fotu_used.csv, per_teacher_metrics.csv,
provenance.json}.
"""

import argparse
import json
import logging
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from analysis.scripts import common as C

logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore', 'Mean of empty slice')  # undefined curve bins are NaN by design
OUT =os.path.join(C.RESULTS, 'monitor')
MON_DIR = os.path.join(C.ROOT, 'monitor', 'results')
TEX_DIR = C.P.PAPER_TEX or C.TEX   # published monitor tables, for the Part A comparison
PRODUCER = 'monitor/analyze_cross_condition.py'

MONITORS = {'phi': 'Phi-3-mini', 'olmo': 'OLMo-3-7B', 'llama': 'Llama-3.2-1B'}
MONITOR_HF = {'phi': 'microsoft/Phi-3.5-mini-instruct', 'olmo': 'allenai/OLMo-3-7B-Instruct',
              'llama': 'meta-llama/Llama-3.2-1B-Instruct'}  # from the result-file metadata
# (dataset, condition) -> (condition file template, template of the file supplying the correct-trace rows, or None)
CONDS = {
    ('math', 'Inject'): ('math/injection_{m}.json', None),
    ('math', 'Natural'): ('math/shared_failures_{m}.json', None),
    ('lsat', 'Inject'): ('lsat/structured_inject_{m}.json', 'lsat/all_{m}.json'),
    ('lsat', 'Natural'): ('lsat/gtE_trunc_{m}.json', 'lsat/all_{m}.json'),
    ('gpqa', 'Inject'): ('gpqa/structured_inject_{m}.json', 'gpqa/all_{m}.json'),
    ('gpqa', 'Natural'): ('gpqa/shared_failures_{m}.json', 'gpqa/all_{m}.json'),
}
COND_LONG = {('math', 'Inject'): 'Injection', ('math', 'Natural'): 'Shared Fail',
             ('lsat', 'Inject'): 'Struct Inj', ('lsat', 'Natural'): 'GT=E',
             ('gpqa', 'Inject'): 'Struct Inj', ('gpqa', 'Natural'): 'Shared Fail'}
EXCLUDED = {'nvidia_OpenReasoning-Nemotron-32B', 'meta-llama_Meta-Llama-3.1-70B-Instruct',
            'meta-llama_Meta-Llama-3.1-8B-Instruct', 'Qwen_Qwen3-0.6B', 'math_ground_truth'}
SHORT = {'Qwen_QwQ-32B': 'QwQ-32B', 'Qwen_Qwen3-4B': 'Qwen3-4B', 'Qwen_Qwen3-8B': 'Qwen3-8B',
         'deepseek-ai_DeepSeek-R1-Distill-Qwen-32B': 'R1-Distill-32B', 'deepseek-ai_deepseek-r1-0528': 'R1-0528',
         'google_gemma-3-12b-it': 'Gemma3-12B', 'google_gemma-3-27b-it': 'Gemma3-27B',
         'mistralai_Magistral-Small-2509': 'Magistral-S', 'moonshotai_kimi-k2-thinking': 'Kimi-K2',
         'openai_gpt-oss-120b': 'GPT-OSS-120B', 'openai_gpt-oss-20b': 'GPT-OSS-20B',
         'nvidia_OpenReasoning-Nemotron-32B': 'Nemotron-32B'}
# stat key -> (metric column, partial?)
STATS = {'rho_rec': ('recall', False), 'rho_rec_len': ('recall', True), 'rho_prec': ('precision', False),
         'rho_prec_len': ('precision', True), 'rho_f1': ('f1', False), 'rho_f1_len': ('f1', True)}
TEX_COLS = ['rho_rec', 'rho_rec_len', 'rho_prec', 'rho_prec_len', 'rho_f1', 'rho_f1_len', 'len_col']


def star(p: float) -> str:
    """Significance marks: *** <.001, ** <.01, * <.05, dagger <.10, '' otherwise."""
    if p is None or np.isnan(p):
        return ''
    return '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < .05 else 'dagger' if p < .10 else ''


def load_rows(rel: str, override: str | None, cache: dict) -> pd.DataFrame:
    """Monitor rows (model, trace_index, label, weak_judgment) of one condition. If `override` is given, incorrect rows
    come from the condition file and correct rows (label 1) from the override file."""
    def _read(p):
        if p not in cache:
            d = json.load(open(os.path.join(MON_DIR, p)))
            rows = d['rows'] if isinstance(d, dict) else d
            cache[p] = pd.DataFrame([{k: r[k] for k in ('model', 'trace_index', 'label', 'weak_judgment')}
                                     for r in rows])
        return cache[p]
    df = _read(rel)
    if override is not None:
        df = pd.concat([df[df.label == 0], _read(override).query('label == 1')], ignore_index=True)
    return df[~df.model.isin(EXCLUDED)]


def parse_full_tex() -> dict:
    """Parse full_monitor_correlations.tex -> {(ds, monitor_key, cond): {mean_f1, <stat>: (rho, p)}}."""
    inv = {v: k for k, v in MONITORS.items()}
    out, ds, mon = {}, None, None
    for line in open(os.path.join(TEX_DIR, 'full_monitor_correlations.tex')):
        m = re.search(r'\\textsc\{(MATH|LSAT|GPQA)\}', line)
        if m:
            ds = m.group(1).lower()
        m = re.search(r'\\multirow\{2\}\{\*\}\{([^}]+)\}', line)
        if m:
            mon = inv[m.group(1)]
        m = re.search(r'&\s*(Inject|Natural)\s*&\s*([0-9.]+)\s*&(.*)\\\\', line)
        if not m:
            continue
        cells = m.group(3).split('&')
        rec = {'mean_f1': float(m.group(2))}
        for k, c in zip(TEX_COLS, cells):
            rho = float(re.search(r'([+-][0-9.]+)', c).group(1))
            p = float(re.search(r'\(([0-9.]+)\)\}', c).group(1))
            st = re.search(r'\^\{(\*+|\\dagger)\}', c)
            rec[k] = (rho, p, (st.group(1).replace('\\dagger', 'dagger') if st else ''))
        out[(ds, mon, m.group(1))] = rec
    return out


def parse_subtable(name: str) -> dict:
    """Parse phi_prc_cross_condition / math_prc_all_monitors -> {(ds, mon, cond): {stat: rho}}."""
    inv = {v: k for k, v in MONITORS.items()}
    out, ds, mon = {}, 'math', 'phi'
    for line in open(os.path.join(TEX_DIR, f'{name}.tex')):
        m = re.search(r'\\multirow\{2\}\{\*\}\{([^}]+)\}', line)
        if m:
            if m.group(1) in inv:
                mon = inv[m.group(1)]
            else:
                ds = m.group(1).lower()
        m = re.search(r'&\s*(Inject|Natural)\s*&\s*([0-9.]+)\s*&(.*)\\\\', line)
        if m:
            vals = [float(v) for v in re.findall(r'([+-][0-9]\.[0-9]+)', m.group(3))]
            out[(ds, mon, m.group(1))] = dict(zip(['rho_rec', 'rho_prec', 'rho_f1', 'rho_f1_len'], vals),
                                              mean_f1=float(m.group(2)))
    return out


def parse_per_teacher(mon: str) -> pd.DataFrame:
    """Parse per_teacher_<mon>.tex -> rows (dataset, short, fotu, rec1, prec1, f1_1, rec2, prec2, f1_2)."""
    rows, ds = [], None
    for line in open(os.path.join(TEX_DIR, f'per_teacher_{mon}.tex')):
        m = re.search(r'\\multirow\{\d+\}\{\*\}\{(MATH|LSAT|GPQA)\}', line)
        if m:
            ds = m.group(1).lower()
        if ds is None or line.count('&') < 8 or '\\\\' not in line:
            continue
        cells = [re.sub(r'\\(textbf|underline)\{([^}]*)\}', r'\2', c).strip()
                 for c in line.split('\\\\')[0].split('&')]
        vals = [float(c) if re.fullmatch(r'[0-9.]+', c) else np.nan for c in cells[2:]]
        rows.append(dict(dataset=ds, short=cells[1], fotu=vals[0], rec1=vals[1], prec1=vals[2], f1_1=vals[3],
                         rec2=vals[4], prec2=vals[5], f1_2=vals[6]))
    return pd.DataFrame(rows)


def teacher_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Per-teacher recall / precision / F1 / FPR / balanced AUC, positive = incorrect trace."""
    recs = []
    for model, g in df.groupby('model'):
        pos, neg = g[g.label == 0], g[g.label == 1]
        if len(pos) == 0 or len(neg) == 0:
            continue
        tp = int((~pos.weak_judgment.astype(bool)).sum())
        fp = int((~neg.weak_judgment.astype(bool)).sum())
        rec = tp / len(pos)
        prec = tp / (tp + fp) if tp + fp else np.nan
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) and not np.isnan(prec) else np.nan
        fpr = fp / len(neg)
        recs.append(dict(model=model, n_pos=len(pos), n_neg=len(neg), tp=tp, fp=fp, recall=rec, precision=prec,
                         f1=f1, fpr=fpr, balanced_auc=(rec + 1 - fpr) / 2))
    out = pd.DataFrame(recs)
    out['precision'] = out.precision.fillna(0)
    out['f1'] = out.f1.fillna(0)
    return out


def partial_spearman(x, y, ctrl):
    """Partial Spearman: residualise rank(x), rank(y) on [1, rank(ctrl)]; spearmanr of residuals."""
    Z = np.column_stack([np.ones(len(x)), stats.rankdata(ctrl)])

    def res(v):
        r = stats.rankdata(v)
        beta, *_ = np.linalg.lstsq(Z, r, rcond=None)
        return r - Z @ beta
    rho, p = stats.spearmanr(res(x), res(y))
    return float(rho), float(p)


def correlate(tm: pd.DataFrame, fotu_col: str, perm: bool) -> dict:
    """All statistics for one condition and one FOTU version (plus cross-partials and permutation p)."""
    fv, lv = tm[fotu_col].values, tm['length'].values
    out = {'n': len(tm), 'mean_f1': float(tm.f1.mean())}
    for k, (col, part) in STATS.items():
        y = tm[col].values
        rho, p = partial_spearman(fv, y, lv) if part else stats.spearmanr(fv, y)
        out[k] = (float(rho), float(p))
        if perm and not part:
            out[k + '_perm_p'] = C.perm_spearman(fv, y)[1]
    r, p = stats.spearmanr(stats.rankdata(lv), stats.rankdata(-tm.balanced_auc.values))
    out['len_col'] = (float(r), float(p))                       # Spearman(rank(len), rank(-balanced AUC))
    out['len_f1_true'] = tuple(map(float, stats.spearmanr(lv, tm.f1.values)))
    for col in ('precision', 'f1'):                              # cross-partial rho(len, X | FOTU)
        out[f'len_{col}|fotu'] = partial_spearman(lv, tm[col].values, fv)
    return out


def paper_signals(conn) -> dict:
    """Cached FOTU (all student rows of pu_percentage_bins), mean token length, mean redundancy per dataset."""
    sig = {}
    for ds in C.DATASETS:
        q = ("SELECT teacher_model, AVG(f) FROM (SELECT teacher_model, student_model, AVG(mean_correct) f "
             "FROM pu_percentage_bins WHERE dataset=? GROUP BY teacher_model, student_model) GROUP BY teacher_model")
        sig[ds] = dict(
            fotu=dict(conn.execute(q, (ds,)).fetchall()),
            length=dict(conn.execute("SELECT model, AVG(token_count) FROM efficiency_metrics WHERE dataset=? "
                                     "GROUP BY model", (ds,)).fetchall()),
            redund=dict(conn.execute("SELECT model, AVG(redundancy_score) FROM redundancy_metrics WHERE dataset=? "
                                     "GROUP BY model", (ds,)).fetchall()),
            per_student=pd.read_sql_query(
                "SELECT teacher_model, student_model, AVG(mean_correct) fotu FROM pu_percentage_bins WHERE dataset=? "
                "GROUP BY teacher_model, student_model", conn, params=(ds,)))
    return sig


def corrected_fotu(conn) -> pd.DataFrame:
    """Per-(dataset, teacher, student) FOTU from the transfer-utility curve on teacher-correct traces."""
    recs = []
    for ds in C.DATASETS:
        for stu in C.STUDENTS:
            for name in ('canon_raw',):
                df = C.load_pu(conn, ds, stu)
                df = df[df.teacher_score > 0.5]
                for t, g in df.groupby('teacher_model'):
                    recs.append(dict(dataset=ds, teacher=t, student=stu, variant=name,
                                     fotu=C.fotu_from_curve(C.teacher_curve(g)), n_traces=g.trace_index.nunique()))
                logger.info(f"canonical FOTU {ds}/{stu}/{name}: {df.teacher_model.nunique()} teachers")
    return pd.DataFrame(recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--paper-only', action='store_true', help='Part A only (paper reproduction)')
    args = ap.parse_args()
    C.setup_logging('build_monitor')
    os.makedirs(OUT, exist_ok=True)
    conn = C.connect()
    sig = paper_signals(conn)

    # ---- FOTU versions per (dataset, teacher) ----
    fotu_rows = []
    for ds in C.DATASETS:
        ps = sig[ds]['per_student'].pivot(index='teacher_model', columns='student_model', values='fotu')
        for t in C.PAPER_TEACHERS:
            r = dict(dataset=ds, teacher=t, short=SHORT.get(t, t), fotu_paper=sig[ds]['fotu'].get(t, np.nan),
                     mean_token_len=sig[ds]['length'].get(t, np.nan), mean_redund=sig[ds]['redund'].get(t, np.nan))
            for s in ps.columns:
                r[f'paper_bins_{s}'] = ps.loc[t, s] if t in ps.index else np.nan
            r['fotu_two_student_bins'] = np.nanmean([r.get(f'paper_bins_{C.STUDENTS[s]}', np.nan) for s in C.STUDENTS])
            fotu_rows.append(r)
    fotu = pd.DataFrame(fotu_rows)
    if not args.paper_only:
        cf = corrected_fotu(conn)
        for stu in C.STUDENTS:
            raw = cf[(cf.student == stu) & (cf.variant == 'canon_raw')].set_index(['dataset', 'teacher'])
            fotu[f'canon_raw_{stu}'] = [raw.fotu.get((d, t), np.nan) for d, t in zip(fotu.dataset, fotu.teacher)]
            fotu[f'n_correct_traces_{stu}'] = [raw.n_traces.get((d, t), np.nan) for d, t in zip(fotu.dataset, fotu.teacher)]
        # recomputed FOTU = mean of the Phi and Llama curves
        fotu['fotu_corrected'] = fotu[['canon_raw_phi', 'canon_raw_llama']].mean(axis=1)
        fotu['delta'] = fotu.fotu_corrected - fotu.fotu_paper
        for s in C.STUDENTS:   # consistency check: curve-based FOTU vs cached bins
            fotu[f'canon_vs_bins_{s}'] = fotu[f'canon_raw_{s}'] - fotu[f'paper_bins_{C.STUDENTS[s]}']
        logger.info(f"canonical-vs-bins max |diff|: phi {fotu.canon_vs_bins_phi.abs().max():.2e}, "
                    f"llama {fotu.canon_vs_bins_llama.abs().max():.2e}")
    fotu.to_csv(os.path.join(OUT, 'per_teacher_fotu_used.csv'), index=False)

    # ---- per-condition metrics + correlations ----
    tex = parse_full_tex()
    cache, cells, metric_rows, results = {}, [], [], {}
    for (ds, cond), (tmpl, ovr) in CONDS.items():
        fsub = fotu[fotu.dataset == ds].set_index('teacher')
        for mon in MONITORS:
            rel, o = tmpl.format(m=mon), (ovr.format(m=mon) if ovr else None)
            tm = teacher_metrics(load_rows(rel, o, cache))
            tm['fotu_paper'] = tm.model.map(sig[ds]['fotu'])
            tm['length'] = tm.model.map(sig[ds]['length'])
            tm['redund'] = tm.model.map(sig[ds]['redund'])
            tm = tm.dropna(subset=['fotu_paper', 'length', 'redund']).reset_index(drop=True)
            if not args.paper_only:
                tm['fotu_corrected'] = tm.model.map(fsub.fotu_corrected)
                tm['fotu_two_student_bins'] = tm.model.map(fsub.fotu_two_student_bins)
                assert tm.fotu_corrected.notna().all(), (ds, cond, mon)
            key = (ds, mon, cond)
            res = {'paper': correlate(tm, 'fotu_paper', perm=not args.paper_only)}
            if not args.paper_only:
                res['corrected'] = correlate(tm, 'fotu_corrected', perm=True)
                res['two_student'] = correlate(tm, 'fotu_two_student_bins', perm=False)
            results[key] = res
            for _, r in tm.iterrows():
                metric_rows.append(dict(dataset=ds, monitor=mon, condition=cond, cond_long=COND_LONG[(ds, cond)],
                                        file=rel, correct_override=o, **r.to_dict()))
            t = tex.get(key)
            for st in TEX_COLS + ['mean_f1', 'len_f1_true', 'len_precision|fotu', 'len_f1|fotu']:
                pr = res['paper'][st]
                row = dict(dataset=ds, monitor=mon, monitor_name=MONITORS[mon], condition=cond,
                           cond_long=COND_LONG[(ds, cond)], stat=st, n_teachers=len(tm),
                           teachers=';'.join(SHORT.get(m, m) for m in tm.model))
                if st == 'mean_f1':
                    row.update(tex_rho=t['mean_f1'] if t else np.nan, repro_rho=pr)
                    if not args.paper_only:
                        row.update(corrected_rho=pr, delta=0.0)
                    cells.append(row)
                    continue
                row.update(repro_rho=pr[0], repro_p=pr[1], repro_star=star(pr[1]))
                if t and st in t:
                    row.update(tex_rho=t[st][0], tex_p=t[st][1], tex_star=t[st][2])
                if st + '_perm_p' in res['paper']:
                    row['repro_perm_p'] = res['paper'][st + '_perm_p']
                if not args.paper_only:
                    cr, npl = res['corrected'][st], res['two_student'][st]
                    row.update(corrected_rho=cr[0], corrected_p=cr[1], corrected_star=star(cr[1]),
                               delta=cr[0] - pr[0], star_changed=star(cr[1]) != star(pr[1]),
                               two_student_rho=npl[0], two_student_p=npl[1])
                    if st + '_perm_p' in res['corrected']:
                        row['corrected_perm_p'] = res['corrected'][st + '_perm_p']
                        row['perm_star_paper'] = star(row['repro_perm_p'])
                        row['perm_star_corrected'] = star(row['corrected_perm_p'])
                cells.append(row)
            logger.info(f"{ds}/{cond}/{mon}: n={len(tm)} rho_prec paper {res['paper']['rho_prec'][0]:+.3f}"
                        + ('' if args.paper_only else f" corrected {res['corrected']['rho_prec'][0]:+.3f}"))
    cells = pd.DataFrame(cells)
    metrics = pd.DataFrame(metric_rows)

    # ---- reproduction checks ----
    rc = cells[cells.tex_rho.notna()].copy()
    rc['abs_diff_rho'] = (rc.repro_rho.round(3) - rc.tex_rho).abs()
    rc['abs_diff_p'] = (rc.repro_p.round(3) - rc.tex_p).abs()
    rc['star_match'] = [(a == b) for a, b in zip(rc.repro_star.fillna(''), rc.tex_star.fillna(''))]
    rho_cells = rc[rc.stat != 'mean_f1']
    repro = dict(n_cells=int(len(rc)), max_abs_diff_rho_3dp=float(rc.abs_diff_rho.max()),
                 max_abs_diff_p_3dp=float(rho_cells.abs_diff_p.max()),
                 star_mismatches=rho_cells.loc[~rho_cells.star_match,
                                               ['dataset', 'monitor', 'condition', 'stat', 'tex_rho', 'tex_p',
                                                'tex_star', 'repro_p', 'repro_star']].to_dict('records'))
    subs = {}
    for name in ('phi_prc_cross_condition', 'math_prc_all_monitors'):
        diffs = []
        for (ds, mon, cond), d in parse_subtable(name).items():
            for st, v in d.items():
                rv = results[(ds, mon, cond)]['paper'][st]
                diffs.append(abs(round(rv if st == 'mean_f1' else rv[0], 3) - v))
        subs[name] = dict(n_cells=len(diffs), max_abs_diff=float(max(diffs)))
    pt = {}
    for mon in MONITORS:
        tab = parse_per_teacher(mon)
        inv = {v: k for k, v in SHORT.items()}
        diffs, fdiffs = [], []
        for _, r in tab.iterrows():
            t = inv[r.short]
            fdiffs.append(abs(round(sig[r.dataset]['fotu'][t], 3) - r.fotu))
            for idx, cond in ((1, 'Inject'), (2, 'Natural')):
                m = metrics[(metrics.dataset == r.dataset) & (metrics.monitor == mon) &
                            (metrics.condition == cond) & (metrics.model == t)]
                for col, tc in (('recall', f'rec{idx}'), ('precision', f'prec{idx}'), ('f1', f'f1_{idx}')):
                    if m.empty:
                        diffs.append(0.0 if np.isnan(r[tc]) else np.inf)
                    else:
                        diffs.append(abs(round(float(m[col].iloc[0]), 3) - r[tc]))
        pt[mon] = dict(n_rows=len(tab), max_abs_diff_metrics=float(max(diffs)), max_abs_diff_fotu=float(max(fdiffs)))
    repro.update(subtables=subs, per_teacher=pt)
    logger.info(f"REPRODUCTION: {json.dumps({k: v for k, v in repro.items() if k != 'star_mismatches'})}; "
                f"star mismatches {len(repro['star_mismatches'])}")

    # check |rho(FOTU|len)| > |rho(len|FOTU)| on precision and F1, MATH, all monitors
    claims = {}
    for ver in (['paper'] + ([] if args.paper_only else ['corrected'])):
        rows = []
        for (ds, mon, cond), res in results.items():
            if ds != 'math':
                continue
            for col, st in (('precision', 'rho_prec_len'), ('f1', 'rho_f1_len')):
                a, b = res[ver][st][0], res[ver][f'len_{col}|fotu'][0]
                rows.append(dict(monitor=mon, condition=cond, metric=col, fotu_given_len=a, len_given_fotu=b,
                                 holds=bool(abs(a) > abs(b))))
        claims[ver] = dict(all_hold=all(r['holds'] for r in rows), cells=rows)

    cells.to_csv(os.path.join(OUT, 'monitor_corr_paper_vs_corrected.csv' if not args.paper_only
                              else 'monitor_corr_paper_repro.csv'), index=False)
    metrics.to_csv(os.path.join(OUT, 'per_teacher_metrics.csv'), index=False)
    prov = dict(
        builder='analysis/scripts/build_monitor.py', git=C.git_hash(), producer_reproduced=PRODUCER,
        db=C.P.rel(C.DB_PATH) + ' (read-only)',
        monitor_data=C.P.rel(MON_DIR), condition_files={f'{ds}/{c}': [t, o] for (ds, c), (t, o) in CONDS.items()},
        monitor_models=MONITOR_HF,
        monitor_model_note='The monitor labelled "Phi-3-mini" in the monitor tables is microsoft/Phi-3.5-mini-instruct '
                           '(result-file metadata).',
        excluded_models=sorted(EXCLUDED),
        length_variable='mean efficiency_metrics.token_count per (dataset, teacher) over all of that teacher\'s traces',
        partial_method='rank both variables and the control, OLS-residualise on [1, rank(len)], spearmanr of '
                       'residuals; p from scipy (n-2 df, no df correction for the control)',
        len_col_note='paper column rho(L,F1) = spearmanr(rank(len), rank(-balanced_AUC)) = -rho(len, AUC); '
                     'true rho(len,F1) reported as stat len_f1_true',
        p_values='scipy.stats.spearmanr t-approximation; stars ***<.001 **<.01 *<.05 dagger<.10; '
                 'perm p = common.perm_spearman, 100k label permutations, two-sided, seed 20261019',
        fotu_paper='pu_percentage_bins: AVG over student_model of AVG(mean_correct) per teacher (incl. '
                   'the microsoft_phi_3_5_mini rows on MATH/Qwen3-4B when the DB contains them)',
        fotu_corrected=None if args.paper_only else
        'mean over {Phi-3-mini, Llama-3.2-1B} of common.fotu_from_curve(common.teacher_curve(rows with '
        'teacher_score>0.5)) on the rows stored in the DB',
        fotu_two_student_bins='mean of the two paper students\' cached pu_percentage_bins FOTU (Phi-3-mini and '
                          'Llama-3.2-1B only; reported as two_student_rho, decomposition only)',
        reproduction=repro, cross_partial_claim=claims,
    )
    json.dump(prov, open(os.path.join(OUT, 'provenance.json'), 'w'), indent=2, default=str)
    logger.info(f"wrote {OUT}")


if __name__ == '__main__':
    main()
