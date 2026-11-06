"""
compare_outputs.py: Compare regenerated outputs (.tex / .csv / .json) against reference copies and classify each pair
as byte-identical, identical without '%' comments (tex), numerically equal within tolerance, or different.
Writes a CSV report.

Usage: python analysis/compare_outputs.py --pairs pairs.tsv --out report.csv [--tol 1e-9]
       pairs.tsv: one "regenerated_path<TAB>reference_path" per line.
"""

import argparse
import json
import logging
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
NUM = re.compile(r'[-+]?\d*\.\d+|[-+]?\d+')


def strip_tex_comments(text: str) -> str:
    """Drop full-line '%' comments and trailing whitespace (keeps escaped \\%)."""
    out = []
    for line in text.splitlines():
        if line.lstrip().startswith('%'):
            continue
        out.append(line.rstrip())
    return '\n'.join(out).strip()


def numbers(text: str) -> list:
    return [float(x) for x in NUM.findall(text)]


def compare_csv(a: str, b: str, tol: float) -> tuple:
    """Compare two CSVs on shared columns in row order; return (status, detail)."""
    x, y = pd.read_csv(a), pd.read_csv(b)
    if x.shape[0] != y.shape[0]:
        return 'DIFF', f'rows {x.shape[0]} vs {y.shape[0]}'
    cols = [c for c in y.columns if c in x.columns]
    missing = sorted(set(y.columns) ^ set(x.columns))
    worst, bad = 0.0, []
    for c in cols:
        xs, ys = x[c], y[c]
        if pd.api.types.is_numeric_dtype(xs) and pd.api.types.is_numeric_dtype(ys):
            d = np.abs(xs.astype(float).values - ys.astype(float).values)
            both_nan = np.isnan(xs.astype(float).values) & np.isnan(ys.astype(float).values)
            d = np.where(both_nan, 0.0, d)
            m = float(np.nanmax(d)) if len(d) else 0.0
            if np.isnan(d).any():
                bad.append(f'{c}: NaN mismatch')
            if m > tol:
                bad.append(f'{c}: max|d|={m:.3g}')
            worst = max(worst, m if not np.isnan(m) else np.inf)
        elif not (xs.astype(str).values == ys.astype(str).values).all():
            bad.append(f'{c}: strings differ')
    detail = f'max|d|={worst:.3g}' + (f'; column set differs: {missing}' if missing else '')
    return ('NUMERIC_EQUAL' if not bad else 'DIFF'), (detail if not bad else '; '.join(bad[:6]) + ('; ...' if len(bad) > 6 else ''))


def compare_tex(a: str, b: str, tol: float) -> tuple:
    ta, tb = open(a).read(), open(b).read()
    sa, sb = strip_tex_comments(ta), strip_tex_comments(tb)
    if sa == sb:
        return 'IDENTICAL_NO_COMMENTS', ''
    na, nb = numbers(sa), numbers(sb)
    if len(na) == len(nb) and all(abs(p - q) <= tol for p, q in zip(na, nb)):
        return 'NUMBERS_EQUAL_TEXT_DIFF', 'same numbers in the same order; non-numeric text differs (caption/format)'
    k = next((i for i, (p, q) in enumerate(zip(na, nb)) if abs(p - q) > tol), min(len(na), len(nb)))
    return 'DIFF', f'{len(na)} vs {len(nb)} numbers; first difference at #{k}: ' \
                   f'{na[k] if k < len(na) else None} vs {nb[k] if k < len(nb) else None}'


def compare(a: str, b: str, tol: float) -> tuple:
    """Classify one (regenerated, reference) pair; return (status, detail)."""
    if not os.path.exists(a):
        return 'MISSING_REGENERATED', ''
    if not os.path.exists(b):
        return 'MISSING_REFERENCE', ''
    if open(a, 'rb').read() == open(b, 'rb').read():
        return 'BYTE_IDENTICAL', ''
    if a.endswith('.csv'):
        return compare_csv(a, b, tol)
    if a.endswith('.tex'):
        return compare_tex(a, b, tol)
    if a.endswith('.json'):
        ja, jb = json.load(open(a)), json.load(open(b))
        na, nb = numbers(json.dumps(ja, sort_keys=True)), numbers(json.dumps(jb, sort_keys=True))
        same = len(na) == len(nb) and all(abs(p - q) <= tol for p, q in zip(na, nb))
        return ('NUMBERS_EQUAL_TEXT_DIFF' if same else 'DIFF'), 'json'
    return 'DIFF', 'binary/other'


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    logger.info(f"Starting compare_outputs: timestamp={datetime.now()}, user={os.getenv('USER')}")
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tol', type=float, default=1e-9)
    args = ap.parse_args()
    rows = []
    for line in open(args.pairs):
        if not line.strip() or line.startswith('#'):
            continue
        a, b = line.rstrip('\n').split('\t')[:2]
        st, det = compare(a, b, args.tol)
        rows.append(dict(regenerated=a, reference=b, status=st, detail=det))
        logger.info(f"{st:24s} {os.path.basename(a)} {det}")
    pd.DataFrame(rows).to_csv(args.out, index=False)
    logger.info(pd.DataFrame(rows).status.value_counts().to_string())
