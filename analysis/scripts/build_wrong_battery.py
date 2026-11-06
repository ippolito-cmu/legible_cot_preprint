"""
build_wrong_battery.py: Analyses of teacher traces with wrong final answers, per (dataset, student).
Computes per-teacher FOTU on correct vs wrong traces (Spearman, permutation p); "fidelity FOTU", which scores
adoption of the teacher's own wrong answer; and the rate at which students copy the wrong answer at >=90% depth.
"""

import logging
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from analysis.scripts import common as C
from analysis.scripts.build_leakage import norm_answer

logger = logging.getLogger(__name__)
OUT = os.path.join(C.RESULTS, 'wrong_battery')
MIN_WRONG = 50


def main():
    C.setup_logging('build_wrong_battery')
    os.makedirs(OUT, exist_ok=True)
    conn = C.connect()
    summ, per_rows = [], []
    for ds in C.DATASETS:
        meta = C.traces_meta(conn, ds)
        tans = {(m, i): norm_answer(a, ds) for m, i, a in zip(meta.model, meta.trace_index, meta.t_answer)}
        for stu in C.STUDENTS:
            df = C.load_pu(conn, ds, stu)
            df['ta'] = [tans.get((t, i)) for t, i in zip(df.teacher_model, df.trace_index)]
            df['sa'] = [norm_answer(a, ds) for a in df.extracted_answer]
            df['adopt'] = [float(a is not None and b is not None and a == b) for a, b in zip(df.ta, df.sa)]
            per = []
            for t, g in df.groupby('teacher_model'):
                cor, wr = g[g.teacher_score > 0.5], g[g.teacher_score <= 0.5]
                if wr.trace_index.nunique() < MIN_WRONG:
                    continue
                wc = wr[wr.ta.notna()]
                deep = wc[(wc.num_steps > 0) & (wc.percentage_complete >= 90)]
                per.append(dict(dataset=ds, student=stu, teacher=t,
                                fotu_correct=C.fotu_from_curve(C.teacher_curve(cor)),
                                fotu_wrong=C.fotu_from_curve(C.teacher_curve(wr)),
                                fidelity_fotu=C.fotu_from_curve(C.teacher_curve(wc.assign(score=wc.adopt))),
                                copy90=deep.adopt.mean(), recover90=(deep.score > .5).mean(),
                                n_wrong_traces=wr.trace_index.nunique(), n_deep=len(deep)))
            per = pd.DataFrame(per)
            per_rows.append(per)
            r_cw, p_cw = C.perm_spearman(per.fotu_correct, per.fotu_wrong)
            r_fid, p_fid = C.perm_spearman(per.fidelity_fotu, per.fotu_correct)
            ok = per.copy90.notna()
            r_cp, p_cp = C.perm_spearman(per.copy90[ok], per.fotu_correct[ok])
            W = df[(df.teacher_score <= 0.5) & df.ta.notna() & (df.num_steps > 0) & (df.percentage_complete >= 90)]
            summ.append(dict(dataset=ds, student=stu, n_teachers=len(per),
                             mean_fotu_correct=per.fotu_correct.mean(), mean_fotu_wrong=per.fotu_wrong.mean(),
                             mean_drop=(per.fotu_correct - per.fotu_wrong).mean(),
                             min_drop=(per.fotu_correct - per.fotu_wrong).min(), max_drop=(per.fotu_correct - per.fotu_wrong).max(),
                             rho_correct_vs_wrong=r_cw, p_perm=p_cw,
                             rho_fidelity_vs_fotu=r_fid, p_fid=p_fid,
                             fidelity_range=f"{per.fidelity_fotu.min():.3f}-{per.fidelity_fotu.max():.3f}",
                             copy90_pooled=W.adopt.mean(), recover90_pooled=(W.score > .5).mean(), n_deep_rows=len(W),
                             rho_copy90_vs_fotu=r_cp, p_copy=p_cp))
            logger.info(f"{ds}/{stu}: rho c~w {r_cw:.3f} (p={p_cw:.4f}); fidelity {r_fid:.3f}; copy90 {W.adopt.mean():.3f}")
    pd.concat(per_rows).to_csv(os.path.join(OUT, 'per_teacher.csv'), index=False)
    s = pd.DataFrame(summ)
    s.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
    pd.set_option('display.width', 250)
    logger.info("\n%s", s.round(3).to_string(index=False))
    logger.info("Done.")


if __name__ == '__main__':
    main()
