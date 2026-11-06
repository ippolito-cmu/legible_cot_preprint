"""
leak_math_variants.py: MATH answer-free FOTU under reduced regex rule sets (drop P4 '= GT', or P4 and P5 'so GT').
GPQA/LSAT positions come from the LLM detector run, so only MATH rows and pooled statistics change.
Usage: python leak_math_variants.py [VARIANT ...]  |  python leak_math_variants.py detections VARIANT
Writes $OUT/cache/answer_positions_commit4_math<variant>.parquet and $OUT/results/leakage_commit4_math<variant>/.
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
from analysis.scripts import build_leakage as BL
from analysis.scripts.build_robustness_tables import cells_perm_spearman

logger = logging.getLogger(__name__)
NAMES = ['P1_boxed', 'P2_answer_is', 'P3_therefore', 'P4_equals', 'P5_so']
VARIANTS = {'noP4': {'P4_equals'}, 'noP4P5': {'P4_equals', 'P5_so'}}


def position(args):
    """MATH answer position (pos_frac, ans_step) with some conclusory patterns dropped."""
    from nltk.tokenize import sent_tokenize
    from detect_early_answers import _conclusory_patterns_math
    drop, m, i, text, gt, sc = args
    gt, pct = (gt or '').strip(), None
    if text and gt:
        best = None
        for k, p in enumerate(_conclusory_patterns_math(gt)):
            if NAMES[k] in drop:
                continue
            try:
                mm = re.search(p, text, re.IGNORECASE)
            except re.error:
                continue
            if mm and (best is None or mm.start() < best):
                best = mm.start()
        if best is None and len(gt) > 1:
            mm = re.search(rf"(?<!\w){re.escape(gt)}(?!\w)", text)
            best = mm.start() if mm else None
        pct = best / len(text) if best is not None else None
    sents = sent_tokenize(text) if text else []
    step = None
    if pct is not None:
        pos, cur = int(pct * len(text)), 0
        for k, s in enumerate(sents):
            j = text.find(s, cur)
            end = (j if j >= 0 else cur) + len(s)
            if end > pos:
                step = k + 1
                break
            cur = end
        step = step or len(sents)
    return 'math', m, i, float(sc or 0), len(text), len(sents), pct, step


def first_rule(args):
    """Name of the rule that gives the trace's first MATH detection under a reduced rule set ('fallback' / 'none')."""
    from detect_early_answers import _conclusory_patterns_math
    drop, m, i, text, gt = args
    gt = (gt or '').strip()
    if not text or not gt:
        return None
    best = None
    for k, p in enumerate(_conclusory_patterns_math(gt)):
        if NAMES[k] in drop:
            continue
        try:
            mm = re.search(p, text, re.IGNORECASE)
        except re.error:
            continue
        if mm and (best is None or mm.start() < best[1]):
            best = (NAMES[k], mm.start())
    if best is None and len(gt) > 1 and re.search(rf"(?<!\w){re.escape(gt)}(?!\w)", text):
        best = ('fallback', None)
    return dict(model=m, trace_index=int(i), pattern=best[0] if best else 'none')


def detections(name: str):
    """First-firing rule per teacher-correct MATH trace under a variant (for the rules table)."""
    conn = C.connect()
    rows = [(VARIANTS[name], m, i, t, gt) for m, i, t, gt, sc in C.trace_texts(conn, 'math')
            if (sc or 0) > 0.5 and m in C.PAPER_TEACHERS]
    with Pool(32) as p:
        d = pd.DataFrame([r for r in p.map(first_rule, rows, chunksize=64) if r])
    path = os.path.join(C.RESULTS, 'detector', f'math_detections_{name}.parquet')
    d.to_parquet(path)
    logger.info(f"{path}: {len(d)} traces\n%s", d.pattern.value_counts().to_string())


def main():
    C.setup_logging('leak_math_variants')
    if sys.argv[1:2] == ['detections']:
        return detections(sys.argv[2])
    conn = C.connect()
    base = pd.read_parquet(os.path.join(C.CACHE, 'answer_positions_llm_commit4.parquet'))
    rows = list(C.trace_texts(conn, 'math'))
    only = sys.argv[1:] or list(VARIANTS)
    for name, drop in ((k, VARIANTS[k]) for k in only):
        path = os.path.join(C.CACHE, f'answer_positions_commit4_math{name}.parquet')
        if not os.path.exists(path):
            with Pool(32) as p:
                rec = p.map(position, [(drop, m, i, t, gt, sc) for m, i, t, gt, sc in rows], chunksize=64)
            mp = pd.DataFrame(rec, columns=['dataset', 'model', 'trace_index', 't_score', 'n_chars', 'n_sents', 'pos_frac', 'ans_step'])
            mp['detector'] = f'regex_{name}'
            pd.concat([base[base.dataset != 'math'], mp[base.columns]], ignore_index=True).to_parquet(path)
        pos = pd.read_parquet(path)
        out = os.path.join(C.RESULTS, f'leakage_commit4_math{name}')
        os.makedirs(out, exist_ok=True)
        BL.position_table(pos).to_csv(os.path.join(out, 'answer_position.csv'), index=False)
        C.DATASETS = ['math']   # only MATH positions differ; GPQA/LSAT rows are reused from the commit4 run
        tf = pd.concat([pd.read_csv(os.path.join(C.RESULTS, 'leakage_commit4', 'teacher_fotus_canonical.csv')).query("dataset != 'math'"),
                        BL.teacher_fotus(conn, pos=pos)], ignore_index=True)
        tf.to_csv(os.path.join(out, 'teacher_fotus_canonical.csv'), index=False)
        pd.DataFrame(BL.stability_rows(tf, 'fotu_af_strict', 'fotu_af_strict')).to_csv(os.path.join(out, 'answer_free.csv'), index=False)
        cells = tf.groupby(['dataset', 'teacher'])[['fotu', 'fotu_af_strict']].mean().reset_index()
        rho, p, n = cells_perm_spearman(cells, 'fotu_af_strict')
        json.dump({'rho': rho, 'p': p, 'n': n, 'drop': sorted(drop), 'positions': C.P.rel(path)}, open(os.path.join(out, 'cells.json'), 'w'), indent=1)
        logger.info(f"{name}:\n%s\ncells rho {rho:.3f} p {p:.5f}", pd.read_csv(os.path.join(out, 'answer_free.csv')).round(3).to_string())


if __name__ == '__main__':
    main()
