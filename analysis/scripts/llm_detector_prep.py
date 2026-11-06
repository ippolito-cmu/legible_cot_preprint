"""
llm_detector_prep.py: Collect candidate sentences for the multiple-choice answer-commitment LLM judge (GPQA, LSAT).
A candidate is any sentence of a teacher-correct trace (12 paper teachers) in which the gold option letter appears as
a standalone uppercase letter; the LLM judge then decides. Writes $OUT/cache/mc_candidates.jsonl for llm_detector_infer.py.
"""

import json
import logging
import os
import re
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from analysis.scripts import common as C

logger = logging.getLogger(__name__)
OUT = os.path.join(C.CACHE, 'mc_candidates.jsonl')


def candidates(args):
    """Candidate sentences (gold letter as standalone uppercase letter) with 2 sentences of preceding context."""
    from nltk.tokenize import sent_tokenize
    ds, m, i, text, gt = args
    g = (gt or '').strip()
    if not text or len(g) != 1:
        return []
    sents = sent_tokenize(text)
    pat = re.compile(rf"(?<![A-Za-z]){re.escape(g.upper())}(?![A-Za-z])")
    out, cur, n = [], 0, len(text)
    for j, s in enumerate(sents):
        a = text.find(s, cur)
        end = (a if a >= 0 else cur) + len(s)
        cur = end
        if pat.search(s):
            out.append(dict(dataset=ds, model=m, trace_index=int(i), gold=g, sent_idx=j, n_sents=len(sents),
                            end_frac=end / n, prev=' '.join(sents[max(0, j - 2):j])[-1200:], sentence=s[:1200]))
    return out


def main():
    C.setup_logging('llm_detector_prep')
    conn = C.connect()
    rows = []
    for ds in ('gpqa', 'lsat'):
        args = [(ds, m, i, t, gt) for m, i, t, gt, sc in C.trace_texts(conn, ds) if (sc or 0) > 0.5]
        with Pool(32) as p:
            for r in p.imap(candidates, args, chunksize=32):
                rows += r
        logger.info(f"{ds}: {len(args)} teacher-correct traces, {len(rows)} candidates so far")
    with open(OUT, 'w') as f:
        for k, r in enumerate(rows):
            r['id'] = k
            f.write(json.dumps(r) + '\n')
    logger.info(f"wrote {OUT}: {len(rows)} candidate sentences")


if __name__ == '__main__':
    main()
