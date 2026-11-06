"""
build_leak_bins.py: Measure how much answer leakage falls in the first 25% / 50% of a trace and whether a teacher's
early leak share tracks its FOTU. Writes leak share per 2% bin and per window, per-teacher Spearman correlations with
FOTU (permutation p, n=12), and student accuracy on leaked vs clean checkpoints.
Env: LEAK_POSITIONS (answer-position parquet) and LEAK_OUT (results dir) select an alternative detector.
"""

import logging
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from analysis.scripts import common as C

logger = logging.getLogger(__name__)
OUT = os.environ.get('LEAK_OUT', os.path.join(C.RESULTS, 'leakage'))


def main():
    C.setup_logging('build_leak_bins')
    conn = C.connect()
    pos = pd.read_parquet(os.environ.get('LEAK_POSITIONS', os.path.join(C.CACHE, 'answer_positions.parquet')))
    tf = pd.read_csv(os.path.join(OUT, 'teacher_fotus_canonical.csv')).groupby(['dataset', 'teacher'])[
        ['fotu', 'fotu_25', 'fotu_50']].mean()
    bins, teach, win = [], [], []
    for ds in C.DATASETS:
        p = pos[(pos.dataset == ds) & (pos.t_score > 0.5)][['model', 'trace_index', 'ans_step']].rename(columns={'model': 'teacher_model'})
        rows = []
        for stu in C.STUDENTS:
            df = C.load_pu(conn, ds, stu)
            df = df[(df.teacher_score > 0.5) & (df.num_steps > 0) & (df.percentage_complete <= 50.0 + 1e-9)]
            df = df.merge(p, on=['teacher_model', 'trace_index'], how='left')
            df['student'] = stu
            rows.append(df)
        df = pd.concat(rows)
        df['found'] = df.ans_step.notna()
        df['leaked'] = df.found & (df.num_steps >= df.ans_step)
        df['bin'] = np.ceil(df.percentage_complete / 2.0).clip(1, 50).astype(int) * 2
        df['win'] = np.where(df.percentage_complete <= 25.0 + 1e-9, 'le25', 'gt25_le50')
        b = df.groupby('bin').agg(n=('leaked', 'size'), leak_share=('leaked', 'mean'), notfound_share=('found', lambda s: 1 - s.mean()))
        bins.append(b.reset_index().assign(dataset=ds))
        for cut in (25, 50):
            w = df[df.percentage_complete <= cut + 1e-9]
            f = w[w.found]
            win.append(dict(dataset=ds, window=f'first_{cut}', n_checkpoints=len(w), leak_share=w.leaked.mean(),
                            notfound_share=1 - w.found.mean(),
                            acc_leaked=f[f.leaked].score.gt(.5).mean(), acc_clean=f[~f.leaked].score.gt(.5).mean()))
            per = w.groupby('teacher_model').agg(leak_share=('leaked', 'mean'), n=('leaked', 'size'))
            for t, r in per.iterrows():
                teach.append(dict(dataset=ds, window=f'first_{cut}', teacher=t, leak_share=r.leak_share, n=int(r.n),
                                  **tf.loc[(ds, t)].to_dict()))
        logger.info(f"{ds}: {len(df):,} checkpoints <=50%")
    bins = pd.concat(bins); teach = pd.DataFrame(teach); win = pd.DataFrame(win)
    corr = []
    for (ds, w), g in teach.groupby(['dataset', 'window']):
        for col in ['fotu', 'fotu_25', 'fotu_50']:
            rho, pv = C.perm_spearman(g.leak_share, g[col])
            corr.append(dict(dataset=ds, window=w, vs=col, rho=rho, perm_p=pv, n=len(g)))
    bins.to_csv(os.path.join(OUT, 'leak_by_bin.csv'), index=False)
    teach.to_csv(os.path.join(OUT, 'leak_by_teacher.csv'), index=False)
    win.to_csv(os.path.join(OUT, 'leak_windows.csv'), index=False)
    pd.DataFrame(corr).to_csv(os.path.join(OUT, 'leak_vs_fotu.csv'), index=False)
    pd.set_option('display.width', 220)
    logger.info("\n%s", win.round(3).to_string(index=False))
    logger.info("\n%s", pd.DataFrame(corr).round(3).to_string(index=False))
    logger.info("Done.")


if __name__ == '__main__':
    main()
