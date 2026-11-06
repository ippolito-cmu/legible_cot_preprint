"""
math_detector_audit.py: Per-trace breakdown of the rule-based MATH answer detector (lib/detect_early_answers.py) on
teacher-correct MATH traces: which pattern fires first, where, and the matched text.
Outputs: $OUT/results/detector/math_detections.parquet (full table) and math_audit_sample.jsonl (sample stratified
by pattern x teacher).
"""

import json
import logging
import os
import re
import sys
from multiprocessing import Pool

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from analysis.scripts import common as C

logger = logging.getLogger(__name__)
OUT = os.path.join(C.RESULTS, 'detector')
NAMES = ['P1_boxed', 'P2_answer_is', 'P3_therefore', 'P4_equals', 'P5_so']


def detect(args):
    """Earliest match (by start) over the 5 conclusory patterns, else the fallback, else none."""
    from detect_early_answers import _conclusory_patterns_math
    m_, i, text, gt = args
    gt = (gt or '').strip()
    if not text or not gt:
        return None
    best = None
    for k, pat in enumerate(_conclusory_patterns_math(gt)):
        try:
            m = re.search(pat, text, re.IGNORECASE)
        except re.error:
            continue
        if m and (best is None or m.start() < best[1]):
            best = (NAMES[k], m.start(), m.end())
    if best is None and len(gt) > 1:
        m = re.search(rf"(?<!\w){re.escape(gt)}(?!\w)", text)
        if m:
            best = ('fallback', m.start(), m.end())
    if best is None:
        return dict(model=m_, trace_index=int(i), gt=gt, pattern='none', n_chars=len(text))
    p, s, e = best
    return dict(model=m_, trace_index=int(i), gt=gt, pattern=p, start=s, end=e, n_chars=len(text), pos_frac=s / len(text),
                match=text[s:e][:300], window=text[max(0, s - 300):e + 150])


def main():
    C.setup_logging('math_detector_audit')
    conn = C.connect()
    rows = [(m, i, t, gt) for m, i, t, gt, sc in C.trace_texts(conn, 'math') if (sc or 0) > 0.5 and m in C.PAPER_TEACHERS]
    with Pool(32) as p:
        d = pd.DataFrame([r for r in p.imap(detect, rows, chunksize=64) if r])
    d.to_parquet(os.path.join(OUT, 'math_detections.parquet'))
    logger.info(f"{len(d)} traces\n%s", d.pattern.value_counts().to_string())
    s = []
    det = d[d.pattern != 'none']
    for (pat, mod), g in det.groupby(['pattern', 'model']):
        early = g[g.pos_frac < .5]
        s += early.sample(min(2, len(early)), random_state=0).assign(stratum='early').to_dict('records')
        s += g.sample(min(1, len(g)), random_state=1).assign(stratum='any').to_dict('records')
    with open(os.path.join(OUT, 'math_audit_sample.jsonl'), 'w') as f:
        for k, r in enumerate(s):
            r['id'] = k
            f.write(json.dumps({x: (None if pd.isna(v) else v) if not isinstance(v, str) else v for x, v in r.items()}) + '\n')
    logger.info(f"audit sample {len(s)}")


if __name__ == '__main__':
    main()
