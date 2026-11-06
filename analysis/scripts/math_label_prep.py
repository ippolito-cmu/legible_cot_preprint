"""
math_label_prep.py: Draw a sample of sentences for hand-labelling the MATH regex answer detector, to estimate its
precision and recall. Candidates are sentences of teacher-correct MATH traces containing the gold answer as a standalone
token. The sample has 4 strata (regex fires or not x sentence before/after 50% of the trace), round-robin over teachers;
stratum sizes are saved so estimates can be reweighted to the candidate population.
Outputs: $OUT/results/detector/math_label/{candidates_summary.json, items.jsonl}.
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
OUT = os.path.join(C.RESULTS, 'detector', 'math_label')
NAMES = ['P1_boxed', 'P2_answer_is', 'P3_therefore', 'P4_equals', 'P5_so']


def candidates(args):
    """Sentences containing the gold answer as a standalone token, with the regex pattern firing inside each (if any)."""
    from nltk.tokenize import sent_tokenize
    from detect_early_answers import _conclusory_patterns_math
    m, i, text, gt, first = args
    g = (gt or '').strip()
    if not text or not g:
        return []
    tok = re.compile(rf"(?<!\w){re.escape(g)}(?!\w)")
    pats = _conclusory_patterns_math(g)
    sents = sent_tokenize(text)
    out, cur, n = [], 0, len(text)
    for j, s in enumerate(sents):
        a = text.find(s, cur)
        a = a if a >= 0 else cur
        end = a + len(s)
        cur = end
        if not tok.search(s):
            continue
        hit = None
        for k, p in enumerate(pats):
            try:
                if re.search(p, s, re.IGNORECASE):
                    hit = NAMES[k]
                    break
            except re.error:
                continue
        out.append(dict(model=m, trace_index=int(i), gold=g, sent_idx=j, n_sents=len(sents), end_frac=end / n,
                        is_trace_first=first is not None and a <= first < end, regex_pattern=hit,
                        prev=' '.join(sents[max(0, j - 2):j])[-1200:], sentence=s[:1200]))
    return out


def main(per_stratum: int = 25, seed: int = 1101):
    C.setup_logging('math_label_prep')
    os.makedirs(OUT, exist_ok=True)
    det = pd.read_parquet(os.path.join(C.RESULTS, 'detector', 'math_detections.parquet'))
    first = {(r.model, int(r.trace_index)): (None if pd.isna(r.start) else int(r.start)) for r in det.itertuples()}
    conn = C.connect()
    args = [(m, i, t, gt, first.get((m, int(i)))) for m, i, t, gt, sc in C.trace_texts(conn, 'math')
            if (sc or 0) > 0.5 and m in C.PAPER_TEACHERS]
    rows = []
    with Pool(32) as p:
        for r in p.imap(candidates, args, chunksize=64):
            rows += r
    d = pd.DataFrame(rows)
    d['fires'] = d.regex_pattern.notna()
    d['early'] = d.end_frac < .5
    pop = d.groupby(['fires', 'early']).size()
    logger.info(f"{len(args)} traces, {len(d)} candidate sentences\n{pop}")
    # round-robin over teachers within each stratum
    samp = []
    for (f, e), g in d.groupby(['fires', 'early']):
        g = g.sample(frac=1, random_state=seed)
        g['_r'] = g.groupby('model').cumcount()
        samp.append(g.sort_values(['_r', 'model']).head(per_stratum).drop(columns='_r'))
    s = pd.concat(samp).sample(frac=1, random_state=seed).reset_index(drop=True)
    s['id'] = range(len(s))
    q = {}
    for r in s.itertuples():
        row = conn.execute("SELECT question FROM traces WHERE dataset='math' AND model=? AND trace_index=?",
                           (r.model, r.trace_index)).fetchone()
        q[r.id] = row[0] if row else ''
    s['question'] = s.id.map(q)
    s.to_json(os.path.join(OUT, 'items.jsonl'), orient='records', lines=True)
    json.dump({'n_traces': len(args), 'n_candidates': len(d), 'per_stratum': per_stratum, 'seed': seed,
               'stratum_sizes': {f'fires={f},early={e}': int(v) for (f, e), v in pop.items()},
               'pattern_counts': d.regex_pattern.value_counts(dropna=False).to_dict(),
               'trace_first_in_candidates': int(d.is_trace_first.sum())},
              open(os.path.join(OUT, 'candidates_summary.json'), 'w'), indent=1, default=str)
    logger.info(f"wrote {len(s)} items to {OUT}")


if __name__ == '__main__':
    main()
