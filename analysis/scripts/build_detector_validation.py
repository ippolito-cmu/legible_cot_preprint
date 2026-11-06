"""
build_detector_validation.py: Validation table for the answer-commitment detectors (robust_leak_validation.tex).
GPQA/LSAT: the gemma-4-12b-it argmax judge scored against human labels (positive = 'commit'; 'unsure' dropped).
MATH: the regex rule set (P1-P3), scored per sentence against human labels, with precision/recall/F1 weighted to the
candidate population. The sampling strata were defined with all five rules (P1-P5).
"""
import json
import logging
import os
import sys
from datetime import datetime

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
from analysis import paths as P  # noqa: E402
DET = os.path.join(P.RESULTS, 'detector')   # labels and judge outputs from the data bundle, plus regenerated files
LABELS = os.path.join(DET, 'human_labels', 'annotator1_20261021.json')
# label-id prefix -> (commit4 batch-1 output, input rows with the gold letter)
SETS = {'v': ('commit4_v1/val_bs1_commit4.jsonl', 'val_input.jsonl', 'validation_set.json'),
        'a': ('commit4_v1/audit2_bs1_commit4.jsonl', 'audit2_input.jsonl', 'audit2_items.json')}
OUT = os.path.join(P.TEX, 'robust_leak_validation.tex')
OUT_JSON = os.path.join(DET, 'commit4_v1', 'validation_stats.json')
MATH_AUDIT = os.path.join(DET, 'math_audit_labels.csv')
MATH_ITEMS = os.path.join(DET, 'math_label', 'items.jsonl')
MATH_POP = os.path.join(DET, 'math_label', 'candidates_summary.json')
MATH_LABELS = os.path.join(DET, 'human_labels', 'annotator1_math_20261101.json')
MATH_DROP = {3, 4}   # indices of P4 ('= GT') and P5 ('so GT') in _conclusory_patterns_math; excluded from the rule set


def load_scored() -> tuple:
    """Join judge outputs with labels; return (y_commit, argmax prediction, P(gold), dataset) arrays."""
    labels = json.load(open(LABELS))
    y, pred, score, ds = [], [], [], []
    for pre, (out, inp, meta) in SETS.items():
        items = json.load(open(os.path.join(DET, meta)))
        gold = {(r := json.loads(l))['id']: r['gold'] for l in open(os.path.join(DET, inp))}
        for line in open(os.path.join(DET, out)):
            o = json.loads(line)
            lab = labels.get(f"{pre}{o['id']}", {}).get('label')
            if lab is None or lab == 'unsure':
                continue
            d, g = o['dist'], gold[o['id']]
            y.append(lab == 'commit')
            pred.append(max(d, key=d.get) == g and d[g] > 1 - o['mass'])
            score.append(d[g])
            ds.append(items[o['id']]['dataset'])
    return np.array(y), np.array(pred), np.array(score), np.array(ds)


def stats(y: np.ndarray, pred: np.ndarray, score: np.ndarray) -> dict:
    """Precision/recall/F1 of the argmax decision plus threshold-free AP and ROC-AUC of P(gold)."""
    tp = int((y & pred).sum())
    p, r = tp / pred.sum(), tp / y.sum()
    return {'n': int(len(y)), 'n_pos': int(y.sum()), 'n_pred': int(pred.sum()), 'precision': p, 'recall': r,
            'f1': 2 * p * r / (p + r), 'ap': average_precision_score(y, score), 'roc_auc': roc_auc_score(y, score),
            'n_uncertain': int(((score > .05) & (score < .95)).sum())}


def math_fires(sentence: str, gold: str) -> bool:
    """Whether a MATH rule (P1 boxed, P2 answer-is, P3 therefore) matches in the sentence."""
    import re
    import sys
    sys.path.insert(0, os.path.join(ROOT, 'analysis', 'lib'))
    from detect_early_answers import _conclusory_patterns_math
    for k, p in enumerate(_conclusory_patterns_math(gold.strip())):
        if k in MATH_DROP:
            continue
        try:
            if re.search(p, sentence, re.IGNORECASE):
                return True
        except re.error:
            pass
    return False


def math_row(n_boot: int = 2000) -> dict:
    """MATH regex detector vs human labels: P/R/F1 weighted to the candidate population, stratified bootstrap CI for F1."""
    import pandas as pd
    lab = json.load(open(MATH_LABELS))
    pop = json.load(open(MATH_POP))['stratum_sizes']
    s = pd.read_json(MATH_ITEMS, lines=True)
    s['lab'] = s.id.map(lambda i: lab[f'm{i}']['label'])
    s = s[s.lab != 'unsure'].copy()
    s['y'] = s.lab == 'commit'
    s['p'] = [math_fires(r.sentence, r.gold) for r in s.itertuples()]   # P1-P3 only
    n_str = s.groupby(['fires', 'early']).size()
    s['w'] = [pop[f'fires={f},early={e}'] / n_str[(f, e)] for f, e in zip(s.fires, s.early)]

    def prf(d, w=True):
        W = d.w if w else 1.0
        tp = (W * (d.y & d.p)).sum()
        P, R = tp / (W * d.p).sum(), tp / (W * d.y).sum()
        return float(P), float(R), float(2 * P * R / (P + R))

    rng = np.random.default_rng(0)
    boot = [prf(pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1 << 31)))
                           for _, g in s.groupby(['fires', 'early'])]))[2] for _ in range(n_boot)]
    P, R, F = prf(s)
    keys = ['precision', 'recall', 'f1']
    return {'n': len(s), 'n_pos': int(s.y.sum()), 'precision': P, 'recall': R, 'f1': F,
            'f1_ci95': [float(x) for x in np.nanpercentile(boot, [2.5, 97.5])],
            'unweighted': dict(zip(keys, prf(s, False))), 'early_weighted': dict(zip(keys, prf(s[s.early]))),
            'late_weighted': dict(zip(keys, prf(s[~s.early]))),
            'precision_by_pattern': s[s.p].groupby('regex_pattern').y.mean().to_dict(),
            'llm_audit_precision': float(pd.read_csv(MATH_AUDIT).genuine.mean())}


def to_tex(by: dict) -> str:
    """Render the validation table: GPQA, LSAT, GPQA + LSAT, then the MATH regex row (no score, so no AP/ROC-AUC)."""
    rows = [f"{k} & {s['n']} & {s['n_pos']} & {s['precision']:.2f} & {s['recall']:.2f} & {s['f1']:.2f} & "
            f"{s['ap']:.2f} & {s['roc_auc']:.2f} \\\\" for k, s in by.items() if k != 'MATH']
    rows.insert(-1, r'\midrule')
    m = by['MATH']
    rows += [r'\midrule', f"MATH (regex) & {m['n']} & {m['n_pos']} & {m['precision']:.2f} & {m['recall']:.2f} & {m['f1']:.2f} & -- & -- \\\\"]
    return '\n'.join([
        '% AUTO-GENERATED by analysis/scripts/build_detector_validation.py (results/detector/commit4_v1/*_bs1_commit4.jsonl vs '
        'human_labels/annotator1_20261021.json, target=commit, unsure dropped). Do not hand-edit numbers; rerun the builder.',
        f"% MATH row: hand labels human_labels/annotator1_math_20261101.json on results/detector/math_label/items.jsonl (math_label_prep.py): {m['n']} sentences "
        f"containing the gold answer, 25 per stratum (regex fires in sentence yes/no x sentence ends before/after 50% of trace); P/R/F1 weighted by "
        f"stratum population; F1 95% CI {m['f1_ci95'][0]:.2f}-{m['f1_ci95'][1]:.2f}; unweighted P/R/F1 {m['unweighted']['precision']:.2f}/"
        f"{m['unweighted']['recall']:.2f}/{m['unweighted']['f1']:.2f}; early {m['early_weighted']['precision']:.2f}/{m['early_weighted']['recall']:.2f}/"
        f"{m['early_weighted']['f1']:.2f}, late {m['late_weighted']['precision']:.2f}/{m['late_weighted']['recall']:.2f}/{m['late_weighted']['f1']:.2f}. "
        f"Precision on an earlier LLM-labelled audit sample (math_audit_labels.csv): {m['llm_audit_precision']:.2f}.",
        r'\begin{table}[H]', r'\centering',
        r'\caption{Generated caption. Validation of the GPQA/LSAT answer-commitment detector against hand labels '
        r'(positive = sentence commits to the gold option). Precision/recall/F1 at the argmax decision; AP and ROC-AUC use $P(\text{gold letter})$ as the score. '
        r'$^\ddagger$MATH uses the rule-based regex detector, scored per sentence on sentences containing the gold answer; precision/recall/F1 '
        r'are weighted to the full candidate population; AP and ROC-AUC do not apply (no score).}',
        r'\label{tab:robust_leak_validation}', r'\begin{footnotesize}', r'\begin{tabular}{lrrrrrrr}', r'\toprule',
        r'Dataset & Labelled sentences & Commitments & Precision & Recall & F1 & AP & ROC-AUC \\', r'\midrule',
        *rows, r'\bottomrule', r'\end{tabular}', r'\end{footnotesize}', r'\end{table}', ''])


if __name__ == '__main__':
    logger.info(f"Starting {__file__}: ts={datetime.now()}, user={os.getenv('USER')}")
    y, pred, score, ds = load_scored()
    by = {name.upper(): stats(y[ds == name], pred[ds == name], score[ds == name]) for name in ['gpqa', 'lsat']}
    by['GPQA + LSAT'] = stats(y, pred, score)
    by['MATH'] = math_row()
    logger.info(by)
    json.dump(by, open(OUT_JSON, 'w'), indent=1, default=float)
    tex = to_tex(by)
    sys.path.insert(0, ROOT)
    from analysis.scripts.common import keep_caption
    tex = keep_caption(OUT, tex)   # read the existing caption before truncating the file
    open(OUT, 'w').write(tex)
    logger.info(f"wrote {OUT} and {OUT_JSON}")
