"""
build_fig1_pipeline.py: Figure 1, the transfer procedure: (1) a trace is cut into progressively longer prefixes,
(2) the recipient completes each prefix and the completions are graded, (3) scores are aggregated by prefix length into
the transfer-utility curve, whose mean is FOTU. Side panels show the traces and their efficiency metrics.
The curves are the MATH teacher curves from $OUT/results/wrong_curves/per_teacher_curves.csv; the example rollouts and
efficiency values for the two example traces are hard-coded below.
Outputs: $OUT/tex/fig1_pipeline.{svg,pdf,png} (needs cairosvg and the fonts Inter, Nimbus Roman, Ubuntu Mono).
"""

import logging
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from analysis.scripts import common as C

logger = logging.getLogger(__name__)
OUT = os.path.join(C.TEX, 'fig1_pipeline')
SRC = os.path.join(C.RESULTS, 'wrong_curves', 'per_teacher_curves.csv')
HI = 'moonshotai_kimi-k2-thinking'
BLUE, PINK, BROWN, RED, PURPLE = '#1f3fd6', '#e0179a', '#6b3a1a', '#c62828', '#7b3fb5'
INK, MUTED, GRID, PANEL = '#000000', '#555555', '#dddddd', '#f4f4f4'   # true black, neutral grays
SERIF = "'Nimbus Roman', 'Times New Roman', Times, serif"   # paper body font: Times (neurips_2026.sty, ptm)
MONO = "'Ubuntu Mono', 'DejaVu Sans Mono', monospace"
W, H = 1000, 300


def t(x, y, s, size=13, fam=MONO, fill=INK, anchor='start', weight='normal', style='normal'):
    s = s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" font-style="{style}">{s}</text>')


def rect(x, y, w, h, fill='none', stroke=INK, sw=1.5, rx=0, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>'


def arrow(x1, y1, x2, y2, color=INK, sw=2):
    """Line + explicit triangle head (SVG markers are dropped by the PyMuPDF SVG->PDF conversion)."""
    import math
    a, L, hw = math.atan2(y2 - y1, x2 - x1), 9 + sw, 4 + sw
    bx, by = x2 - L * math.cos(a), y2 - L * math.sin(a)
    px, py = -math.sin(a) * hw, math.cos(a) * hw
    return (f'<line x1="{x1}" y1="{y1}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{color}" stroke-width="{sw}" stroke-linecap="round"/>'
            f'<polygon points="{x2},{y2} {bx + px:.1f},{by + py:.1f} {bx - px:.1f},{by - py:.1f}" fill="{color}"/>')


def curve_arrow(x1, y1, x2, y2, c1, c2, color=INK, sw=2, head=True):
    """Cubic Bezier connector with a round-capped tail; arrowhead oriented along the end tangent (c2 -> end)."""
    import math
    out = [f'<path d="M{x1:.1f},{y1:.1f} C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {x2:.1f},{y2:.1f}" fill="none" '
           f'stroke="{color}" stroke-width="{sw}" stroke-linecap="round"/>']
    if head:
        a, L, hw = math.atan2(y2 - c2[1], x2 - c2[0]), 9 + sw, 4 + sw
        bx, by = x2 - L * math.cos(a), y2 - L * math.sin(a)
        px, py = -math.sin(a) * hw, math.cos(a) * hw
        out.append(f'<polygon points="{x2 + 2 * math.cos(a):.1f},{y2 + 2 * math.sin(a):.1f} {bx + px:.1f},{by + py:.1f} '
                   f'{bx - px:.1f},{by - py:.1f}" fill="{color}"/>')
    return ''.join(out)


def badge(cx, cy, n):
    return (f'<circle cx="{cx}" cy="{cy}" r="12" fill="#ffffff" stroke="{INK}" stroke-width="2"/>'
            + t(cx, cy + 6, str(n), 16, SANS, INK, 'middle', 'bold'))


def quoted(s, max_w, size=14):
    """Recipient text in curly quotes, cut with an ellipsis to fit max_w px of Nimbus Roman italic."""
    s = s.rstrip(' .')
    while text_w('\u201c' + s + '\u2026\u201d', size, False, 'Nimbus Roman:italic') > max_w:
        s = s[:-1].rstrip(' .,')
    return '\u201c' + s + '\u2026\u201d'


def text_w(s, size, bold=True, fam='Inter'):
    """Rendered width of s in px (PIL + the font file fontconfig resolves), for centring header groups."""
    import subprocess
    from PIL import ImageFont
    f = subprocess.run(['fc-match', '-f', '%{file}', f'{fam}:{"bold" if bold else "regular"}'], capture_output=True, text=True).stdout
    return ImageFont.truetype(f, 100).getlength(s) * size / 100


def stage_header(cx, n, label, size, color):
    """Badge + bold label, centred as one group on column centre cx."""
    w = 24 + 6 + text_w(label, size)
    x = cx - w / 2
    return [badge(x + 12, 58, n), t(x + 30, 64, label, size, SANS, color, 'start', 'bold')]


# Example: MATH problem 3841 (gold 105), where both recipients fail with an empty prefix. Teachers: Kimi-K2-Thinking
# (28 steps) vs DeepSeek-R1-Distill-Qwen-32B (34 steps). Rows are Phi-3-Mini rollouts on the Kimi trace at the first four
# stored prefixes, all before Kimi first states 105 (step 10); openings are verbatim fragments of the continuation.
# (num_steps, percent, opening, answer, correct)
ROLLOUTS = [(0, 0, "...is {19, 20, ..., 24}", '116', 0),
            (3, 11, "The only possible value for k...", '19', 0),
            (6, 21, "The possible values of k are...", '105', 1),
            (9, 32, "So we get five numbers. Sum them...", '19+...+23', 1)]
NSTEPS = 28
GOLD = '105'
QUESTION = ['Sum of all positive', 'integers k with', '2/3 < k/27 < 8/9.']
# (label, R1-Distill value, Kimi value, axis max): word count, sentence count, redundancy score, backtracking steps
EFF = [('# words', 474, 206, 520), ('# steps', 34, 28, 40), ('redundancy score', .06, .33, .4), ('# backtracks', 1, 1, 2)]
SANS = "Inter, 'DejaVu Sans', sans-serif"
LOW = 'deepseek-ai_DeepSeek-R1-Distill-Qwen-32B'


def curves():
    d = pd.read_csv(SRC)
    d = d[(d.dataset == 'math') & (d.series == 'correct') & d.teacher.isin([HI, LOW])]
    a = d.groupby(['teacher', 'bin']).agg(value=('value', 'mean'), n=('n_traces', 'min')).reset_index()
    return a[a.n >= 20].pivot(index='bin', columns='teacher', values='value')   # mask bins with < 20 traces


def g(gid, parts):
    """Named SVG group, one per component."""
    return [f'<g id="{gid}">'] + parts + ['</g>']


def steps_bar(x, y, w, h, labels, col, gid):
    """Row of numbered step blocks; '...' renders as a gap marker."""
    n, gap = len(labels), 3
    bw = (w - gap * (n - 1)) / n
    out = []
    for k, lab in enumerate(labels):
        bx = x + k * (bw + gap)
        if lab == '...':
            out.append(t(bx + bw / 2, y + h / 2 + 5, '…', 15, SANS, INK, 'middle', 'bold'))
        else:
            out.append(f'<rect x="{bx:.1f}" y="{y}" width="{bw:.1f}" height="{h}" fill="{col}"/>')
            out.append(t(bx + bw / 2, y + h / 2 + 5, lab, 13 if len(lab) < 3 else 11.5, MONO, '#ffffff', 'middle', 'bold'))
    return g(gid, out)


def svg(c) -> str:
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
         f'<rect id="background" width="{W}" height="{H}" fill="#ffffff"/>']

    # ===== left: traces =====
    L = [t(8, 24, 'Traces', 21, SANS, INK, 'start', 'bold'),
         rect(8, 34, 162, 92, PANEL, MUTED, 1.2)]
    for k, line in enumerate(QUESTION):
        L.append(t(16, 60 + k * 22, line, 16, SANS))
    L.append(arrow(89, 126, 89, 140, MUTED, 1.5))
    L += g('trace_low', [rect(8, 142, 162, 52, '#ffffff', PINK, 2.2), t(16, 161, 'r1-distill-32b', 15.5, MONO, PINK, 'start', 'bold')]
           + steps_bar(16, 169, 146, 17, ['1', '2', '3', '...', '34'], PINK, 'low_steps'))
    L += g('trace_high', [rect(8, 202, 162, 64, '#ffffff', BLUE, 2.2), t(16, 221, 'kimi-k2', 15.5, MONO, BLUE, 'start', 'bold')]
           + steps_bar(16, 230, 146, 22, ['1', '2', '3', '...', str(NSTEPS)], BLUE, 'high_steps'))
    o += g('panel_traces', L)

    # ===== center frame =====
    X0, X1 = 180, 812
    s2_x = 394
    o += g('panel_transfer_frame', [rect(X0, 4, X1 - X0, 292, '#f4f4f4', INK, 2.4, 0),
                                    t((X0 + X1) / 2, 30, 'Transfer procedure', 22, SANS, INK, 'middle', 'bold')])
    ry = [100 + k * 50 for k in range(4)]            # one row grid: prefix bar top; row centre = y + 12

    # (1) truncate prefixes + cascading arrow from the HI trace
    s1, bw1 = 214, 150
    S1 = stage_header(s1 + bw1 / 2, 1, 'Truncate prefixes', 16, INK)
    fx, fy = 174, 241                               # single tail just off the HI card's right edge (step-row centre)
    for (n, pct, *_), y in zip(ROLLOUTS, ry):
        S1.append(curve_arrow(fx, fy, s1 - 3, y + 12, (fx + 22, fy), (s1 - 30, y + 12), BLUE, 2))
        P = [rect(s1, y, bw1, 24, '#ffffff', '#c8c8c8', 1, 0)]
        blk, bx0 = 18, s1 + 3                       # step blocks; position of step k = (k - 1) * 6 px (rows 2-4)
        if n == 0:                                  # empty prefix: recipient solves alone
            xs = []
            P.append(t(s1 + 8, y + 17, 'no prefix', 13, MONO, MUTED, 'start', 'normal', 'italic'))
        elif n == 3:
            xs = [(bx0 + k * (blk + 2), str(k + 1)) for k in range(3)]
        else:
            xs = [(bx0, '1'), (bx0 + blk + 8 + (n - 1) * 6, str(n))]
            d0, d1 = bx0 + blk + 5, xs[1][0] - 4
            nd = int((d1 - d0) // 5) + 1
            P += [f'<circle cx="{d0 + k * (d1 - d0) / max(nd - 1, 1):.1f}" cy="{y + 17}" r="1.3" fill="{INK}"/>' for k in range(nd)]
        for x, lab in xs:
            P += [f'<rect x="{x:.1f}" y="{y + 2}" width="{blk}" height="20" fill="{BLUE}"/>',
                  t(x + blk / 2, y + 17, lab, 13 if len(lab) < 2 else 11.5, MONO, '#ffffff', 'middle', 'bold')]
        P.append(t(s1 + bw1 - 6, y + 17, f'{pct}%', 14, MONO, MUTED, 'end'))
        S1 += g(f'prefix_{pct}', P)
        S1.append(arrow(s1 + bw1 + 8, y + 12, s2_x - 3, y + 12, BLUE, 2))
    o += g('stage1_prefixes', S1)

    # (2) completions: real Phi-3-Mini rollouts + single grade per prefix
    s2, bw2 = s2_x, 212
    S2 = stage_header(s2 + bw2 / 2, 2, 'Completions', 16, BROWN)
    S2 += [rect(s2, 72, bw2, 216, '#f0f0f0', BROWN, 2.2, 0),
           t(s2 + bw2 / 2 - 0.5 * 13.5 * 10, 87, 'recipient', 13.5, MONO, BROWN, 'start', 'bold'),   # Ubuntu Mono: 0.5 em advance;
           t(s2 + bw2 / 2 + 0.5 * 13.5 * 10, 87, 'Phi-3-Mini', 13.5, MONO, BROWN, 'end')]        # no tspans (cairosvg anchors per chunk)
    for (n, pct, txt, ans, ok), y in zip(ROLLOUTS, ry):
        S2 += g(f'rollout_{pct}', [rect(s2 + 8, y - 4, 196, 32, '#ffffff', '#c8c8c8', 1, 0),
                                   t(s2 + 14, y + 10, quoted(txt, 180), 14, SERIF, BROWN, 'start', 'normal', 'italic'),
                                   t(s2 + 194 - text_w(f'\u201c{ans}\u201d', 14, False, 'Nimbus Roman:italic') - 5, y + 24, 'answer:', 12.5, MONO, INK, 'end', 'bold'),
                                   t(s2 + 194, y + 24, f'\u201c{ans}\u201d', 14, SERIF, BROWN, 'end', 'normal', 'italic')])
        gx, gy = s2 + 229, y + 12
        mark = (f'<path d="M{gx - 9},{gy + 1} l6,7 l13,-15" stroke="#2e9e4f" stroke-width="4" fill="none" stroke-linecap="square"/>' if ok else
                f'<path d="M{gx - 8},{gy - 8} l16,16 M{gx + 8},{gy - 8} l-16,16" stroke="{RED}" stroke-width="4" stroke-linecap="square"/>')
        S2 += g(f'grade_{pct}', [mark])
    S2 += g('grade_header', [t(s2 + 216, 87, f'vs. {GOLD}', 13, MONO, INK, 'start', 'bold')])
    o += g('stage2_completions', S2)

    # (3) per-model curves + curved arrows from grades
    s3, px0, py0, pw, ph = 644, 676, 268, 126, 186
    S3 = stage_header(724, 3, 'Per-model curves', 15, INK)
    ax = [f'<line x1="{px0}" y1="{py0}" x2="{px0 + pw}" y2="{py0}" stroke="{INK}" stroke-width="1.5"/>',
          f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0 - ph}" stroke="{INK}" stroke-width="1.5"/>',
          t(px0 + pw / 2, py0 + 20, 'prefix %', 15, MONO, MUTED, 'middle')]
    for v in (0, 1):
        ax.append(t(px0 - 4, py0 - v * ph + 5, f'{v:g}', 14, MONO, MUTED, 'end'))
    S3 += g('axes', ax)
    for tch, col, lab, ly in [(HI, BLUE, 'kimi', py0 - 30), (LOW, PINK, 'r1-distill', py0 - 10)]:
        s = c[tch].dropna()
        pts = [(px0, py0 - s.iloc[0] * ph)] + [(px0 + b / 100 * pw, py0 - v * ph) for b, v in s.items()]   # flat to the axis (carry)
        poly = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
        m = s.mean()
        S3 += g(f'curve_{lab}', [f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>',
                                 f'<line x1="{px0}" y1="{py0 - m * ph:.1f}" x2="{px0 + pw}" y2="{py0 - m * ph:.1f}" stroke="{col}" stroke-width="1.8" stroke-dasharray="5,4"/>',
                                 t(px0 + pw, ly, f'{lab} {m:.2f}', 14.5, MONO, col, 'end', 'bold')])
    rc = c[HI].dropna()                             # the four grade arrows converge on one point of the HI curve
    tb = int(rc.index[(rc.index.to_series() - 30).abs().argmin()])
    tx, ty = px0 + tb / 100 * pw, py0 - float(rc.loc[tb]) * ph
    ex = tx - 12                                    # curves end at the base of one shared hollow head whose tip is on the curve
    arr = [curve_arrow(s2 + 246, y + 12, ex, ty, (s2 + 268, y + 12), (ex - 24, ty), BLUE, 2, head=False) for y in ry]
    arr.append(f'<polygon points="{tx:.1f},{ty:.1f} {ex:.1f},{ty - 5.5:.1f} {ex:.1f},{ty + 5.5:.1f}" fill="#ffffff" '
               f'stroke="{BLUE}" stroke-width="2" stroke-linejoin="miter"/>')
    S3 += g('grade_to_curve_arrows', arr)
    o += g('stage3_curves', S3)

    # ===== right: efficiency metrics =====
    rx = 822
    R = [t(rx, 24, 'Efficiency metrics', 19, SANS, INK, 'start', 'bold'), rect(rx, 34, 172, 262, PANEL, MUTED, 1.2)]
    for i, (lab, a, b, mx) in enumerate(EFF):
        y = 56 + i * 61
        rows = [t(rx + 8, y, lab, 15.5, MONO, INK, 'start', 'bold')]
        for k, (v, tc) in enumerate([(a, PINK), (b, BLUE)]):
            yy = y + 6 + k * 20
            wbar = max(3, 108 * v / mx)
            rows += [f'<rect x="{rx + 8}" y="{yy}" width="{wbar:.1f}" height="16" fill="{tc}"/>',
                     t(rx + 13 + wbar, yy + 14, f'{v:g}', 14.5, MONO, INK)]
        R += g(f'metric_{i}', rows)
    o += g('panel_efficiency', R)
    o.append('</svg>')
    return '\n'.join(o)


def main():
    C.setup_logging('build_fig1_pipeline')
    s = svg(curves())
    open(OUT + '.svg', 'w').write(s)
    import cairosvg   # embeds the fonts that fontconfig resolves
    cairosvg.svg2pdf(url=OUT + '.svg', write_to=OUT + '.pdf')
    cairosvg.svg2png(url=OUT + '.svg', write_to=OUT + '.png', scale=2.2)
    logger.info(f"wrote {OUT}.svg/.pdf/.png")


if __name__ == '__main__':
    main()
