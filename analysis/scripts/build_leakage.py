"""
build_leakage.py: Answer-leakage checks for transfer utility (App. D). Writes to $OUT/results/leakage/:
  answer_position.csv    where the gold answer first appears in teacher-correct traces
  early_prefix.csv       FOTU truncated at 25% / 50% of the trace vs full FOTU
  answer_free.csv        FOTU from only the prefixes before the answer first appears, vs full FOTU
  answer_trace_corr.csv  answer position vs FOTU at trace, within-teacher and teacher level
  wrong_recovery.csv     on teacher-wrong traces: student recovery of the gold answer and copying of the teacher's
                         answer by prefix-depth band, with a matched solo baseline
"""

import argparse
import json
import logging
import os
import re
import sys
from datetime import datetime
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from analysis.scripts import common as C

logger = logging.getLogger(__name__)
OUT = os.path.join(C.RESULTS, 'leakage')
BANDS = [(0, 25), (25, 50), (50, 75), (75, 100)]


def _position_worker(args):
    """Answer first-appearance position for one trace, in chars and in NLTK steps."""
    from analysis.scripts.answer_detector import first_appearance_pct as _first_appearance_pct
    from nltk.tokenize import sent_tokenize
    ds, m, i, text, gt, sc = args
    pct = _first_appearance_pct(text, gt, ds) if text else None
    sents = sent_tokenize(text) if text else []
    step = None
    if pct is not None:
        pos, cur = int(pct * len(text)), 0
        for k, s in enumerate(sents):
            j = text.find(s, cur)
            end = (j if j >= 0 else cur) + len(s)
            if end > pos:
                step = k + 1          # prefixes with num_steps >= step contain the answer
                break
            cur = end
        if step is None:
            step = len(sents)
    return ds, m, i, float(sc or 0), len(text), len(sents), pct, step


def answer_positions(conn, workers: int, path: str = None) -> pd.DataFrame:
    """Per-trace answer position for the paper teachers (pos_frac: 0 = start, 1 = end), cached as parquet."""
    path = path or os.path.join(C.CACHE, 'answer_positions.parquet')
    if os.path.exists(path):
        return pd.read_parquet(path)
    recs = []
    with Pool(workers) as pool:
        for ds in C.DATASETS:
            rows = [(ds, m, i, t, gt, sc) for m, i, t, gt, sc in C.trace_texts(conn, ds)]
            recs += pool.map(_position_worker, rows, chunksize=32)
            logger.info(f"answer positions {ds}: {len(rows)} traces")
    df = pd.DataFrame(recs, columns=['dataset', 'model', 'trace_index', 't_score', 'n_chars', 'n_sents',
                                     'pos_frac', 'ans_step'])
    df.to_parquet(path)
    return df


def norm_answer(a, ds: str):
    """Normalise an extracted answer for copy detection (MATH: strip LaTeX/boxed/space; MC: single letter)."""
    if a is None or (isinstance(a, float) and np.isnan(a)):
        return None
    a = str(a).strip()
    if ds in ('gpqa', 'lsat'):
        m = re.search(r'[A-E]', a.upper())
        return m.group(0) if m else None
    from src.utils.math_parser import strip_answer_string
    try:
        a = strip_answer_string(a)
    except Exception:
        pass
    a = re.sub(r'\\boxed\{(.*)\}', r'\1', a)
    for s in (' ', '$', '\\left', '\\right', '\\!'):
        a = a.replace(s, '')
    return a.lower() or None


def position_table(pos: pd.DataFrame) -> pd.DataFrame:
    """Distribution of answer first-appearance in teacher-correct traces."""
    out = []
    for ds, g in pos[pos.t_score > 0.5].groupby('dataset'):
        f = g.pos_frac.dropna()
        out.append(dict(dataset=ds, n_correct_traces=len(g), found_share=len(f) / len(g),
                         median_pos=f.median(), share_before_25_found=(f < .25).mean(),
                         share_before_50_found=(f < .5).mean(), share_before_25_all=(f < .25).sum() / len(g),
                         share_before_50_all=(f < .5).sum() / len(g), share_last_10_found=(f >= .9).mean()))
    return pd.DataFrame(out)


def teacher_fotus(conn, pos: pd.DataFrame = None) -> pd.DataFrame:
    """Per (dataset, student, teacher): full FOTU, truncated FOTU (25/50) and answer-free FOTU (strict, lenient)."""
    rows = []
    for ds in C.DATASETS:
        p = pos[pos.dataset == ds] if pos is not None else None
        for stu in C.STUDENTS:
            df = C.load_pu(conn, ds, stu)
            df = df[df.teacher_score > 0.5]
            if p is not None:
                df = df.merge(p[['model', 'trace_index', 'ans_step', 'n_sents']].rename(columns={'model': 'teacher_model'}),
                              on=['teacher_model', 'trace_index'], how='left')
            for t, g in df.groupby('teacher_model'):
                cur = C.teacher_curve(g)
                r = dict(dataset=ds, student=stu, teacher=t, n_traces=g.trace_index.nunique(),
                         fotu=C.fotu_from_curve(cur), fotu_25=C.fotu_from_curve(cur, 25), fotu_50=C.fotu_from_curve(cur, 50))
                if p is not None:
                    step_ok = g.total_steps == g.n_sents
                    found = g.ans_step.notna()
                    free = (~found) | (g.num_steps < g.ans_step)
                    # strict: drop traces whose answer position is unknown; lenient: keep them (all prefixes)
                    gs, gl = g[found & free], g[free]
                    r.update(fotu_af_strict=C.fotu_from_curve(C.teacher_curve(gs, carry=False)),
                             fotu_af_lenient=C.fotu_from_curve(C.teacher_curve(gl, carry=False)),
                             af_rows_kept_strict=float((found & free & (g.num_steps > 0)).sum() / max((g.num_steps > 0).sum(), 1)),
                             af_traces_strict=gs.trace_index.nunique(),
                             step_alignment=float(step_ok.mean()))
                rows.append(r)
            logger.info(f"teacher FOTUs {ds}/{stu}")
    return pd.DataFrame(rows)


def stability_rows(tf: pd.DataFrame, col: str, label: str) -> list:
    """Spearman(col, full FOTU) over 12 teachers per dataset and pooled (student-averaged), permutation p."""
    avg = tf.groupby(['dataset', 'teacher'])[['fotu', col]].mean().reset_index()
    out = []
    for ds, g in list(avg.groupby('dataset')) + [('pooled', avg.groupby('teacher')[['fotu', col]].mean())]:
        g = g.dropna()
        rho, p = C.perm_spearman(g[col], g.fotu)
        out.append(dict(statistic=label, dataset=ds, n_teachers=len(g), rho_vs_full_fotu=rho, perm_p=p,
                        mean_full=g.fotu.mean(), mean_stat=g[col].mean()))
    return out


def trace_corr(conn, pos: pd.DataFrame) -> pd.DataFrame:
    """Answer position vs FOTU at trace, within-teacher and teacher level.

    A negative rho means earlier answers go with higher FOTU, the direction answer leakage predicts.
    """
    out = []
    for ds in C.DATASETS:
        per = []
        for stu in C.STUDENTS:
            df = C.load_pu(conn, ds, stu)
            df = df[(df.teacher_score > 0.5) & (df.num_steps > 0)]
            for t, g in df.groupby('teacher_model'):
                M, tr, _ = C.CURVES.trace_curve_matrix(C.rows_by_trace(g))
                with np.errstate(invalid='ignore'):
                    v = np.nanmean(M, axis=1)
                per.append(pd.DataFrame(dict(model=t, trace_index=tr, fotu=v, student=stu)))
        f = pd.concat(per).groupby(['model', 'trace_index']).fotu.mean().reset_index()
        m = f.merge(pos[pos.dataset == ds][['model', 'trace_index', 'pos_frac']], on=['model', 'trace_index']).dropna()
        m['fotu_dm'] = m.fotu - m.groupby('model').fotu.transform('mean')
        m['pos_dm'] = m.pos_frac - m.groupby('model').pos_frac.transform('mean')
        tl = m.groupby('model')[['fotu', 'pos_frac']].mean()
        rt, pt = C.perm_spearman(tl.pos_frac, tl.fotu)
        out.append(dict(dataset=ds, n_traces=len(m), rho_trace=spearmanr(m.pos_frac, m.fotu)[0],
                        rho_within_teacher=spearmanr(m.pos_dm, m.fotu_dm)[0], rho_teacher=rt, p_teacher_perm=pt,
                        sign_note='negative = earlier answer, higher FOTU'))
    return pd.DataFrame(out)


def wrong_recovery(conn) -> pd.DataFrame:
    """Teacher-wrong traces: gold recovery and teacher-answer copying by depth band, matched solo baseline."""
    out = []
    for ds in C.DATASETS:
        meta = C.traces_meta(conn, ds)
        nwrong = meta[meta.t_score <= 0.5].groupby('trace_index').model.nunique()
        shared = set(nwrong[nwrong >= 8].index)
        tans = {(m, i): norm_answer(a, ds) for m, i, a in zip(meta.model, meta.trace_index, meta.t_answer)}
        for stu in C.STUDENTS:
            df = C.load_pu(conn, ds, stu)
            W = df[df.teacher_score <= 0.5].copy()
            W['ta'] = [tans.get((t, i)) for t, i in zip(W.teacher_model, W.trace_index)]
            W['sa'] = [norm_answer(a, ds) for a in W.extracted_answer]
            W['copied'] = [float(a is not None and b is not None and a == b) for a, b in zip(W.ta, W.sa)]
            W['recover'] = (W.score > 0.5).astype(float)
            for subset, X in [('all_wrong', W), ('shared_failure_ge8of12', W[W.trace_index.isin(shared)])]:
                if X.empty:
                    continue
                solo = X[X.num_steps == 0]
                P = X[X.num_steps > 0]
                r = dict(dataset=ds, student=stu, subset=subset, n_teachers=X.teacher_model.nunique(),
                         n_traces=X.groupby(['teacher_model', 'trace_index']).ngroups, n_prefix_rows=len(P),
                         solo_recover_matched=solo.recover.mean(), n_problems=X.trace_index.nunique())
                for lo, hi in BANDS:
                    b = P[(P.percentage_complete > lo) & (P.percentage_complete <= hi)]
                    r[f'recover_{lo}_{hi}_pooled'] = b.recover.mean()
                    r[f'recover_{lo}_{hi}_teacher_macro'] = b.groupby('teacher_model').recover.mean().mean()
                    clean = b[b.ta.notna()]
                    r[f'copy_{lo}_{hi}_pooled'] = clean.copied.mean()
                out.append(r)
            logger.info(f"wrong recovery {ds}/{stu}")
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--only', choices=['wrong_recovery'], default=None, help='run a single stage')
    ap.add_argument('--positions', default=None, help='answer-position parquet (default regex cache; '
                    '$OUT/cache/answer_positions_llm.parquet = MC LLM detector)')
    ap.add_argument('--out_dir', default=None, help='write results here instead of $OUT/results/leakage (sensitivity runs)')
    args = ap.parse_args()
    global OUT
    OUT = args.out_dir or OUT
    C.setup_logging('build_leakage')
    os.makedirs(OUT, exist_ok=True)
    conn = C.connect()
    if args.only == 'wrong_recovery':
        wrong_recovery(conn).to_csv(os.path.join(OUT, 'wrong_recovery.csv'), index=False)
        logger.info("\n%s", pd.read_csv(os.path.join(OUT, 'wrong_recovery.csv')).round(3).to_string())
        return
    pos = answer_positions(conn, args.workers, args.positions)
    position_table(pos).to_csv(os.path.join(OUT, 'answer_position.csv'), index=False)

    tf = teacher_fotus(conn, pos=pos)
    tf.to_csv(os.path.join(OUT, 'teacher_fotus_canonical.csv'), index=False)

    st = []
    for lab, frame in [('canonical', tf)]:
        for col in ['fotu_25', 'fotu_50']:
            st += [dict(variant=lab, **r) for r in stability_rows(frame, col, col)]
    pd.DataFrame(st).to_csv(os.path.join(OUT, 'early_prefix.csv'), index=False)
    af = []
    for col in ['fotu_af_strict', 'fotu_af_lenient']:
        af += stability_rows(tf, col, col)
    pd.DataFrame(af).to_csv(os.path.join(OUT, 'answer_free.csv'), index=False)

    trace_corr(conn, pos).to_csv(os.path.join(OUT, 'answer_trace_corr.csv'), index=False)
    wrong_recovery(conn).to_csv(os.path.join(OUT, 'wrong_recovery.csv'), index=False)

    json.dump(dict(created=str(datetime.now()), git=C.git_hash(), script='analysis/scripts/build_leakage.py', positions=C.P.rel(args.positions) if args.positions else 'answer_positions.parquet (regex)',
                   db=C.P.rel(C.DB_PATH), grader='stored paper-DB scores (math_equal @53ee466)',
                   teachers=C.PAPER_TEACHERS, students=C.STUDENTS, n_perm=C.N_PERM, seed=C.SEED),
              open(os.path.join(OUT, 'provenance.json'), 'w'), indent=1)
    pd.set_option('display.width', 250)
    for f in ['answer_position', 'early_prefix', 'answer_free', 'answer_trace_corr', 'wrong_recovery']:
        logger.info(f"\n== {f}\n%s", pd.read_csv(os.path.join(OUT, f + '.csv')).round(3).to_string())
    logger.info("Done.")


if __name__ == '__main__':
    main()
