"""
build_teacher_curves.py: Per-teacher transfer-utility curves on correct vs wrong teacher traces, averaged over
Phi-3-Mini and Llama-3.2-1B, one figure per dataset plus a combined 3 x 2 figure.
Input: $OUT/results/wrong_curves/per_teacher_curves.csv (build_wrong_curves.py).
Outputs: $OUT/tex/teacher_curves_{math,gpqa,lsat,all}.{pdf,png}.
"""

import logging
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from analysis.scripts import common as C

logger = logging.getLogger(__name__)
SRC = os.path.join(C.RESULTS, 'wrong_curves', 'per_teacher_curves.csv')
FIG = os.path.join(C.TEX, 'teacher_curves_{ds}')
SHORT = {"moonshotai_kimi-k2-thinking": "Kimi-K2", "deepseek-ai_deepseek-r1-0528": "R1-0528", "Qwen_QwQ-32B": "QwQ-32B",
         "Qwen_Qwen3-4B": "Qwen3-4B", "Qwen_Qwen3-8B": "Qwen3-8B", "google_gemma-3-12b-it": "Gemma-12B",
         "google_gemma-3-27b-it": "Gemma-27B", "openai_gpt-oss-120b": "OSS-120B", "openai_gpt-oss-20b": "OSS-20B",
         "deepseek-ai_DeepSeek-R1-Distill-Qwen-32B": "R1-Distill", "mistralai_Magistral-Small-2509": "Magistral",
         "nvidia_OpenReasoning-Nemotron-32B": "OpenReasoning"}
DSLAB = {'math': 'MATH', 'gpqa': 'GPQA', 'lsat': 'LSAT'}
MIN_TRACES_PER_BIN = 20   # mask bins supported by fewer traces (sparse first bins of short-trace teachers)
# Per-teacher (color, marker, dash). Twelve colors cannot all be distinguished under color-vision deficiency,
# so each teacher also gets a unique marker and dash, and lines carry direct end labels.
STYLE = {"moonshotai_kimi-k2-thinking": ('#0020f0', 'o', '-'),
         "nvidia_OpenReasoning-Nemotron-32B": ('#1fa82f', 's', '-'),
         "deepseek-ai_deepseek-r1-0528": ('#9048f8', 'D', '-'),
         "deepseek-ai_DeepSeek-R1-Distill-Qwen-32B": ('#88a0f0', 'd', (0, (4, 1.5))),
         "Qwen_QwQ-32B": ('#f83018', '^', '-'),
         "Qwen_Qwen3-8B": ('#903808', 'v', (0, (4, 1.5))),
         "Qwen_Qwen3-4B": ('#c89820', '<', (0, (1, 1.2))),
         "google_gemma-3-12b-it": ('#1870b0', 'P', '-'),
         "google_gemma-3-27b-it": ('#006830', 'X', (0, (4, 1.5))),
         "openai_gpt-oss-20b": ('#f020f0', 'p', '-'),
         "openai_gpt-oss-120b": ('#c060a0', 'h', (0, (4, 1.5))),
         "mistralai_Magistral-Small-2509": ('#900088', '*', (0, (5, 1.5, 1, 1.5)))}
# Legend columns: families ordered by their best teacher's FOTU, members by FOTU
FAMILIES = [('Moonshot', ["moonshotai_kimi-k2-thinking"]),
            ('NVIDIA', ["nvidia_OpenReasoning-Nemotron-32B"]),
            ('DeepSeek', ["deepseek-ai_deepseek-r1-0528", "deepseek-ai_DeepSeek-R1-Distill-Qwen-32B"]),
            ('Qwen', ["Qwen_QwQ-32B", "Qwen_Qwen3-8B", "Qwen_Qwen3-4B"]),
            ('Google', ["google_gemma-3-12b-it", "google_gemma-3-27b-it"]),
            ('OpenAI', ["openai_gpt-oss-20b", "openai_gpt-oss-120b"]),
            ('Mistral', ["mistralai_Magistral-Small-2509"])]
MSIZE = {'*': 6.5, 'p': 4.8, 'h': 4.8}   # star/pentagon/hexagon read small at equal size
MARK_EVERY = 8            # one marker per 16% of trace; offsets staggered so markers of different teachers don't stack
MARK_OFFSET = {t: k % MARK_EVERY for k, t in enumerate(STYLE)}


def styling():
    """Register the figure fonts; returns (serif, mono) family names."""
    from analysis.lib.fonts import register_fonts
    return register_fonts()


def repel(ys, gap: float, lo: float, hi: float):
    """Spread label y positions so neighbours are >= gap apart, staying inside [lo, hi]; order is preserved."""
    o = np.argsort(ys)
    y = np.asarray(ys, float)[o].copy()
    for k in range(1, len(y)):
        y[k] = max(y[k], y[k - 1] + gap)
    if y[-1] > hi:
        y[-1] = hi
        for k in range(len(y) - 2, -1, -1):
            y[k] = min(y[k], y[k + 1] - gap)
    y = np.maximum(y, lo + gap * np.arange(len(y)))
    out = np.empty_like(y)
    out[o] = y
    return out


def draw_pair(axes, d: pd.DataFrame, order, serif: str, mono: str, titles: bool, xlabels: bool, gap: float) -> None:
    """Correct (left) and incorrect (right) teacher-trace curves for one dataset, each curve encoded by color + marker +
    dash, with repelled end-of-line labels (marker swatch + name) in the right margin of every panel."""
    for ax, (key, title) in zip(axes, [('correct', 'Correct Teacher Traces'), ('wrong', 'Incorrect Teacher Traces')]):
        ends = []
        for k, t in enumerate(order):
            c = d[(d.series == key) & (d.teacher == t) & (d.n_traces >= MIN_TRACES_PER_BIN)].sort_values('bin')
            if c.empty:
                continue
            col, mk, ls = STYLE[t]
            ax.plot(c.bin, c.value, color=col, linewidth=1.5, linestyle=ls, marker=mk, markersize=MSIZE.get(mk, 4.2),
                    markevery=(MARK_OFFSET[t], MARK_EVERY), markeredgecolor='white', markeredgewidth=0.5,
                    label=SHORT[t], zorder=3)
            ends.append((t, c.bin.iloc[-1], c.value.iloc[-1]))
        ly = repel([e[2] for e in ends], gap, 0.0, 1.0)
        for (t, x, y), yl in zip(ends, ly):
            col, mk, _ = STYLE[t]
            ax.plot([x, 104, 107], [y, yl, yl], color=col, linewidth=0.5, alpha=0.7, clip_on=False, zorder=2)
            ax.plot([109], [yl], marker=mk, color=col, markersize=MSIZE.get(mk, 4.2), markeredgecolor='white', markeredgewidth=0.4,
                    clip_on=False, zorder=4)
            ax.text(112, yl, SHORT[t], fontfamily=mono, fontsize=6.6, color='#2b2a27', va='center', clip_on=False)
        if titles:
            ax.set_title(title, fontfamily=serif, fontsize=12, pad=6)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 1)
        if xlabels:
            ax.set_xlabel('% of teacher trace shown to recipient', fontfamily=mono, fontsize=9)
        ax.grid(axis='y', color='#ececec', linewidth=0.6)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontfamily(mono)
            tick.set_fontsize(8)


def legend(fig, mono: str, y: float) -> None:
    """Family-grouped legend below the panels: one column per family (bold header, then members by FOTU)."""
    from matplotlib.lines import Line2D
    blank = Line2D([], [], linestyle='none')
    rows = max(len(m) for _, m in FAMILIES) + 1
    handles, labels = [], []
    for fam, members in FAMILIES:
        col_h = [blank] + [Line2D([], [], color=STYLE[t][0], marker=STYLE[t][1], linestyle=STYLE[t][2], linewidth=1.5,
                                  markersize=MSIZE.get(STYLE[t][1], 4.2) + 0.8, markeredgecolor='white', markeredgewidth=0.5) for t in members]
        col_l = [fam] + [SHORT[t] for t in members]
        handles += col_h + [blank] * (rows - len(col_h))
        labels += col_l + [''] * (rows - len(col_l))
    leg = fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, y), ncol=len(FAMILIES), frameon=False,
                     prop={'family': mono, 'size': 8}, handlelength=3.0, columnspacing=1.6, handletextpad=0.6)
    for txt in leg.get_texts():
        if txt.get_text() in dict(FAMILIES):
            txt.set_fontweight('bold')
            txt.set_x(txt.get_position()[0])


def save(fig, out: str) -> None:
    fig.savefig(out + '.pdf', bbox_inches='tight')
    fig.savefig(out + '.png', dpi=200, bbox_inches='tight')
    logger.info(f"wrote {out}.pdf/.png")


def plot(ds: str, d: pd.DataFrame, order, serif: str, mono: str) -> None:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.89, top=0.84, bottom=0.14, wspace=0.42)
    draw_pair(axes, d, order, serif, mono, titles=True, xlabels=True, gap=0.034)
    axes[0].set_ylabel('Recipient accuracy\n(mean of Phi-3-Mini, Llama-3.2-1B)', fontfamily=mono, fontsize=9)
    fig.suptitle(f'Transfer Utility Curves by Reasoner, {DSLAB[ds]}', fontfamily=serif, fontsize=14, y=0.99)
    legend(fig, mono, y=0.0)
    save(fig, FIG.format(ds=ds))


def plot_all(avg: pd.DataFrame, order, serif: str, mono: str) -> None:
    """3 x 2: rows = datasets, columns = correct / incorrect teacher traces; one family-grouped legend below."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(11.0, 11.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.89, top=0.93, bottom=0.07, wspace=0.42, hspace=0.16)
    for r, ds in enumerate(DSLAB):
        draw_pair(axes[r], avg[avg.dataset == ds], order, serif, mono, titles=(r == 0), xlabels=(r == 2), gap=0.042)
        axes[r, 0].set_ylabel(f'{DSLAB[ds]}\nrecipient accuracy', fontfamily=mono, fontsize=9)
    fig.suptitle('Transfer Utility Curves by Reasoner', fontfamily=serif, fontsize=15, y=0.985)
    legend(fig, mono, y=0.02)
    save(fig, FIG.format(ds='all'))


def main():
    C.setup_logging('build_teacher_curves')
    per = pd.read_csv(SRC)
    per = per[per.series.isin(['correct', 'wrong'])]
    avg = per.groupby(['dataset', 'series', 'teacher', 'bin']).agg(value=('value', 'mean'), n_traces=('n_traces', 'min')).reset_index()   # mean over the 2 students
    serif, mono = styling()
    import matplotlib
    matplotlib.use('Agg')
    order = [t for _, members in FAMILIES for t in members]
    for ds in DSLAB:
        plot(ds, avg[avg.dataset == ds], order, serif, mono)
    plot_all(avg, order, serif, mono)
    logger.info("Done.")


if __name__ == '__main__':
    main()
