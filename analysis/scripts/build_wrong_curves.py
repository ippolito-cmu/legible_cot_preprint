"""
build_wrong_curves.py: Transfer-utility curves for correct traces, wrong traces (recipient reaches the gold answer),
and fidelity on wrong traces (recipient adopts the teacher's own wrong answer); same constructs as build_wrong_battery.py.
Outputs: $OUT/results/wrong_curves/curves.csv (teacher mean, q25, q75 per bin) and $OUT/tex/wrong_trace_curves.{pdf,png}
(student x dataset small multiples).
"""

import logging
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from analysis.scripts import common as C
from analysis.scripts.build_leakage import norm_answer
from analysis.scripts.build_wrong_battery import MIN_WRONG

logger = logging.getLogger(__name__)
OUT = os.path.join(C.RESULTS, 'wrong_curves')
FIG = os.path.join(C.TEX, 'wrong_trace_curves')
# Series are also distinguished by dash style and direct labels, not by color alone.
SERIES = [('correct', 'Correct traces: gold answer', '#2a78d6', '-'),
          ('wrong', 'Wrong traces: gold answer', '#eb6834', '--'),
          ('fidelity', "Wrong traces: teacher's wrong answer (fidelity)", '#1baf7a', ':')]
DS = [('math', 'MATH'), ('gpqa', 'GPQA'), ('lsat', 'LSAT')]
STU = [('phi', 'Phi-3-Mini'), ('llama', 'Llama-3.2-1B')]


def curves() -> pd.DataFrame:
    """Per (dataset, student, teacher) curves for the three series; summarised across teachers per bin."""
    conn = C.connect()
    rows = []
    for ds, _ in DS:
        meta = C.traces_meta(conn, ds)
        tans = {(m, i): norm_answer(a, ds) for m, i, a in zip(meta.model, meta.trace_index, meta.t_answer)}
        for stu, _ in STU:
            df = C.load_pu(conn, ds, stu)
            wr_all = df[df.teacher_score <= 0.5].copy()
            wr_all['ta'] = [tans.get((t, i)) for t, i in zip(wr_all.teacher_model, wr_all.trace_index)]
            wr_all['adopt'] = [float(a is not None and norm_answer(s, ds) == a) for a, s in zip(wr_all.ta, wr_all.extracted_answer)]
            for t in C.PAPER_TEACHERS:
                cor = df[(df.teacher_model == t) & (df.teacher_score > 0.5)]
                wr = wr_all[wr_all.teacher_model == t]
                if wr.trace_index.nunique() < MIN_WRONG:
                    continue
                wc = wr[wr.ta.notna()]
                for key, frame in [('correct', cor), ('wrong', wr), ('fidelity', wc.assign(score=wc.adopt))]:
                    M, _, _ = C.CURVES.trace_curve_matrix(C.rows_by_trace(frame))
                    with np.errstate(invalid='ignore'):
                        cur = np.nanmean(M, axis=0) if len(M) else np.full(C.CURVES.NBINS, np.nan)
                    cnt = (~np.isnan(M)).sum(axis=0) if len(M) else np.zeros(C.CURVES.NBINS, int)
                    for b, v, n in zip(C.CURVES.GRID, cur, cnt):
                        rows.append(dict(dataset=ds, student=stu, teacher=t, series=key, bin=int(b), value=v, n_traces=int(n)))
            logger.info(f"curves {ds}/{stu}")
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(OUT, 'per_teacher_curves.csv'), index=False)
    g = per.groupby(['dataset', 'student', 'series', 'bin']).value
    return pd.DataFrame({'mean': g.mean(), 'q25': g.quantile(.25), 'q75': g.quantile(.75), 'n_teachers': g.count()}).reset_index()


def plot(s: pd.DataFrame) -> None:
    """2 x 3 small multiples; shared y; IQR bands; direct labels in the first panel, legend below."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': '#b5b3a8', 'axes.labelcolor': '#3d3c38',
                         'xtick.color': '#5f5e58', 'ytick.color': '#5f5e58', 'axes.titlesize': 9})
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.2), sharex=True, sharey=True)
    for r, (stu, slab) in enumerate(STU):
        for c, (ds, dlab) in enumerate(DS):
            ax = axes[r, c]
            ax.set_facecolor('#fcfcfb')
            ax.grid(axis='y', color='#e6e5df', linewidth=0.6)
            for spine in ('top', 'right'):
                ax.spines[spine].set_visible(False)
            for key, lab, col, ls in SERIES:
                d = s[(s.dataset == ds) & (s.student == stu) & (s.series == key)].sort_values('bin')
                ax.fill_between(d.bin, d.q25, d.q75, color=col, alpha=0.15, linewidth=0)
                ax.plot(d.bin, d['mean'], color=col, linestyle=ls, linewidth=2, label=lab)
                if r == 0 and c == 0:
                    y = d['mean'].iloc[-1]
                    ax.annotate({'correct': 'correct', 'wrong': 'wrong: gold', 'fidelity': 'wrong: adopt'}[key],
                                (d.bin.iloc[-1], y), xytext=(-4, 4), textcoords='offset points', ha='right',
                                fontsize=7, color='#3d3c38')
            if r == 0:
                ax.set_title(dlab, color='#1f1e1c')
            if c == 0:
                ax.set_ylabel(f"{slab}\nrecipient accuracy")
            if r == 1:
                ax.set_xlabel('% of teacher trace shown')
            ax.set_ylim(0, 1)
            ax.set_xlim(0, 100)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG + '.pdf')
    fig.savefig(FIG + '.png', dpi=200)
    logger.info(f"wrote {FIG}.pdf/.png")


def main():
    C.setup_logging('build_wrong_curves')
    os.makedirs(OUT, exist_ok=True)
    s = curves()
    s.to_csv(os.path.join(OUT, 'curves.csv'), index=False)
    plot(s)
    logger.info("Done.")


if __name__ == '__main__':
    main()
