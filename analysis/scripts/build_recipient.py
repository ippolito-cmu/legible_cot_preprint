"""
build_recipient.py: Recipient-sweep tables for larger and reasoning recipients (Qwen2.5-14B, Llama-3.3-70B,
Qwen3-4B think / response) and the within-family affinity test.
Per (dataset, recipient): per-teacher FOTU on teacher-correct traces, Spearman with Phi-3-Mini FOTU on the same problem
subset (permutation p), and solo (0-step) accuracy. Within-family: FOTU uplift (Qwen2.5-14B minus Phi) for the four
Qwen-backbone teachers vs the other eight (two-sided Mann-Whitney).
Subsets: MATH 151 problems, GPQA all 448, LSAT 301; Phi/Llama are restricted to the same problems.
"""

import glob
import json
import logging
import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'lib')))
from analysis.scripts import common as C
import supplementary_runs as SR

logger = logging.getLogger(__name__)
RECIPIENTS_DIR = os.path.join(C.ROOT, 'appendix', 'recipients')
SUB = os.path.join(C.ROOT, 'appendix', 'subsamples')
OUT = os.path.join(C.RESULTS, 'recipient')
QWEN = ['Qwen_Qwen3-4B', 'Qwen_Qwen3-8B', 'Qwen_QwQ-32B', 'deepseek-ai_DeepSeek-R1-Distill-Qwen-32B']
RECIPIENTS = [  # (label, dataset, glob relative to RECIPIENTS_DIR, subset file or None)
    ('Qwen2.5-14B', 'math', 'midsize_14b/math/*/pu_*.pkl', 'math_subsample_150.json'),
    ('Llama-3.3-70B', 'math', 'big_70b/math/*/pu_*.pkl', 'math_subsample_150.json'),
    ('Qwen3-4B (think)', 'math', 'reasoning_student/think/math/*/pu_*.pkl', 'math_subsample_150.json'),
    ('Qwen3-4B (response)', 'math', 'reasoning_student/response/math/*/pu_*.pkl', 'math_subsample_150.json'),
    ('Qwen2.5-14B', 'gpqa', 'midsize_14b/gpqa/*/pu_*.pkl', None),
    ('Llama-3.3-70B', 'gpqa', 'big_70b/gpqa/*/pu_*.pkl', None),
    ('Qwen2.5-14B', 'lsat', 'midsize_14b/lsat/*/pu_*.pkl', 'lsat_subsample_300.json'),
]


def small_student(conn, ds, stu_like, subset):
    """Phi / Llama per-teacher FOTU and solo accuracy on the given problem subset."""
    f = SR.canonical_fotu(conn, ds, stu_like, restrict_indices=subset)
    tab = C.STUDENTS['phi'] if 'phi' in stu_like else C.STUDENTS['llama']
    q = f"SELECT trace_index, score FROM pu_{ds}_{tab} WHERE num_steps=0 AND teacher_model IN ({C._in(C.PAPER_TEACHERS)})"
    solo = pd.read_sql_query(q, conn)
    if subset is not None:
        solo = solo[solo.trace_index.isin(subset)]
    return f[f.index.isin(C.PAPER_TEACHERS)], float(solo.score.astype(float).mean())


def main():
    C.setup_logging('build_recipient')
    os.makedirs(OUT, exist_ok=True)
    conn = C.connect()
    rows, per = [], []
    small_cache = {}
    for label, ds, pat, subf in RECIPIENTS:
        subset = set(json.load(open(os.path.join(SUB, subf)))) if subf else None
        if (ds, subf) not in small_cache:
            small_cache[(ds, subf)] = (small_student(conn, ds, '%phi_3_mini%', subset),
                                       small_student(conn, ds, '%llama_3_2_1b%', subset))
        (phi, phi_solo), (lla, lla_solo) = small_cache[(ds, subf)]
        rec, solos = {}, []
        for f in sorted(glob.glob(os.path.join(RECIPIENTS_DIR, pat))):
            d = pickle.load(open(f, 'rb'))
            teacher = d['metadata']['teacher_model'].replace('/', '_')
            if teacher not in C.PAPER_TEACHERS:
                continue
            data = [r for r in d['data'] if subset is None or int(r['index']) in subset]
            keep = SR.teacher_correct_indices(conn, ds, teacher)
            rec[teacher] = SR.fotu_from_rows(data, keep)[0]
            solos += [1.0 if r['score'] else 0.0 for r in data if int(r['num_steps']) == 0]
        m = pd.DataFrame({'recipient': pd.Series(rec), 'phi': phi, 'llama': lla}).dropna()
        rho, p = C.perm_spearman(m.recipient, m.phi)
        rs = float(np.mean(solos))
        rows.append(dict(dataset=ds, recipient=label, subset=subf or 'all', n_teachers=len(m), rho_vs_phi=rho, perm_p=p,
                         fotu_min=m.recipient.min(), fotu_max=m.recipient.max(),
                         phi_min=m.phi.min(), phi_max=m.phi.max(),
                         solo_recipient=rs, solo_phi_llama=(phi_solo + lla_solo) / 2,
                         delta_solo_pp=100 * (rs - (phi_solo + lla_solo) / 2)))
        per.append(m.assign(dataset=ds, recipient_label=label).reset_index().rename(columns={'index': 'teacher'}))
        logger.info(f"{ds} {label}: rho vs Phi {rho:.3f} (p={p:.4f}), n={len(m)}")
    res = pd.DataFrame(rows)
    per = pd.concat(per)
    res.to_csv(os.path.join(OUT, 'recipient_sweep.csv'), index=False)
    per.to_csv(os.path.join(OUT, 'per_teacher.csv'), index=False)

    fam = []
    for ds in C.DATASETS:
        g = per[(per.dataset == ds) & (per.recipient_label == 'Qwen2.5-14B')].set_index('teacher')
        up = g.recipient - g.phi
        q, o = up[up.index.isin(QWEN)], up[~up.index.isin(QWEN)]
        mw = mannwhitneyu(q, o, alternative='two-sided')
        rk_phi = g.phi.rank(ascending=False); rk_14 = g.recipient.rank(ascending=False)
        fam.append(dict(dataset=ds, n_qwen=len(q), n_other=len(o), uplift_qwen=q.mean(), uplift_other=o.mean(),
                        delta=q.mean() - o.mean(), mwu_p=mw.pvalue,
                        mean_rank_gain_qwen=(rk_phi - rk_14)[rk_phi.index.isin(QWEN)].mean()))
    fam = pd.DataFrame(fam)
    fam.to_csv(os.path.join(OUT, 'within_family.csv'), index=False)
    pd.set_option('display.width', 220)
    logger.info("\n%s\n%s", res.round(3).to_string(index=False), fam.round(3).to_string(index=False))
    logger.info("Done.")


if __name__ == '__main__':
    main()
