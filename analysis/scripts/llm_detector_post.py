"""
llm_detector_post.py: Turn the multiple-choice LLM judge outputs into answer positions. For each teacher-correct
GPQA/LSAT trace, the answer position is the end of the first candidate sentence judged YES; traces with no such
sentence count as not found. MATH rows and teacher-incorrect rows keep the regex positions.
With --argmax, YES means the gold letter is the judge's top token over the full vocabulary.

Inputs: $OUT/cache/mc_candidates.jsonl (llm_detector_prep.py), $OUT/cache/mc_judged_s*of*.jsonl
        (llm_detector_infer.py), $OUT/cache/answer_positions.parquet (build_leakage.py)
Output: $OUT/cache/answer_positions_llm.parquet (same schema plus a 'detector' column)
"""

import argparse
import glob
import json
import logging
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from analysis.scripts import common as C

logger = logging.getLogger(__name__)
THRESHOLD = 0.3   # on 46 hand labels: precision .92 / recall .96 at 0.1-0.3, .92 / .92 at >=0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--threshold', type=float, default=THRESHOLD)
    ap.add_argument('--judged', default='mc_judged_s*of*.jsonl', help='glob under $LEGIVAL_OUT_ROOT/cache')
    ap.add_argument('--subset', action='store_true', help='judged covers a subset of candidates; the rest count as NO')
    ap.add_argument('--out', default='answer_positions_llm.parquet')
    ap.add_argument('--label', default='llm_gemma4_12b')
    ap.add_argument('--judged2', default=None, help='second judged glob; a candidate is YES if either set says YES')
    ap.add_argument('--argmax', action='store_true', help='letter prompts: YES iff gold letter is the top raw token')
    ap.add_argument('--threshold2', type=float, default=None, help='threshold for --judged2 (default --threshold)')
    args = ap.parse_args()
    C.setup_logging('llm_detector_post')
    cand = pd.read_json(os.path.join(C.CACHE, 'mc_candidates.jsonl'), lines=True)
    judged = pd.concat([pd.read_json(f, lines=True) for f in sorted(glob.glob(os.path.join(C.CACHE, args.judged)))])
    assert judged.id.is_unique and (args.subset or len(judged) == len(cand)), f"judged {len(judged)} vs candidates {len(cand)}"
    if args.argmax:
        judged = judged.merge(cand[['id', 'gold']], on='id')
        judged['p_yes'] = [float(max(d, key=d.get) == g and d[g] > 1 - m)
                           for d, g, m in zip(judged.dist, judged.gold, judged.mass)]
    c = cand.merge(judged[['id', 'p_yes']], on='id', how='left')
    c['p_yes'] = c.p_yes.fillna(0.0)
    if args.judged2:
        j2 = pd.concat([pd.read_json(f, lines=True) for f in sorted(glob.glob(os.path.join(C.CACHE, args.judged2)))])
        assert j2.id.is_unique
        c = c.merge(j2[['id', 'p_yes']].rename(columns={'p_yes': 'p2'}), on='id', how='left')
        t2 = args.threshold if args.threshold2 is None else args.threshold2
        # OR rule expressed on p_yes: rows that pass set 2 are lifted to the set-1 threshold
        c['p_yes'] = np.where(c.p2.fillna(0.0) >= t2, np.maximum(c.p_yes, args.threshold), c.p_yes)
        logger.info(f"OR with {args.judged2}@{t2}: {len(j2)} judged")
    logger.info(f"{len(c)} candidates; NaN p_yes {c.p_yes.isna().sum()}; YES@{args.threshold} {(c.p_yes >= args.threshold).mean():.3f}")
    first = (c[c.p_yes >= args.threshold].sort_values('sent_idx').groupby(['dataset', 'model', 'trace_index']).first()
             .reset_index()[['dataset', 'model', 'trace_index', 'sent_idx', 'end_frac']])
    pos = pd.read_parquet(os.path.join(C.CACHE, 'answer_positions.parquet'))
    pos['detector'] = 'regex'
    mc = pos.dataset.isin(['gpqa', 'lsat']) & (pos.t_score > 0.5)
    m = pos[mc].drop(columns=['pos_frac', 'ans_step']).merge(first, on=['dataset', 'model', 'trace_index'], how='left')
    m['pos_frac'] = m.end_frac
    m['ans_step'] = m.sent_idx + 1
    m['detector'] = f'{args.label}@{args.threshold}'
    out = pd.concat([pos[~mc], m[pos.columns]], ignore_index=True)
    out.to_parquet(os.path.join(C.CACHE, args.out))
    for ds in ('gpqa', 'lsat'):
        a, b = pos[mc & (pos.dataset == ds)], m[m.dataset == ds]
        logger.info(f"{ds}: found regex {a.pos_frac.notna().mean():.3f} -> llm {b.pos_frac.notna().mean():.3f}; "
                    f"median pos regex {a.pos_frac.median():.3f} -> llm {b.pos_frac.median():.3f}; "
                    f"first-half share regex {(a.pos_frac < .5).mean():.3f} -> llm {(b.pos_frac < .5).mean():.3f}")
    logger.info(f"wrote {args.out}")


if __name__ == '__main__':
    main()
