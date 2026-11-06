"""
Count backtracking steps with Gemini 2.5 Pro and Gemini 3.1 Pro (Gemini Batch API) on a new stratified sample: per_cell
traces per (dataset, teacher), excluding the 504 traces judged by multi_judge_backtracking.py. Same rubric and prompt.
Needs GEMINI_API_KEY.

Usage:
    python appendix/backtracking_batch_subsample.py submit [--per_cell 20]
    python appendix/backtracking_batch_subsample.py collect
"""
import argparse
import json
import logging
import os
import sqlite3
import sys
import zlib
from datetime import datetime

import pandas as pd

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))   # release root
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis import paths as _P  # noqa: E402
PANEL = _P.data('appendix', 'judge_panel')   # inputs and results under the data root
from src.utils.prompts import system_instruction_backtracking
from src.scripts.analyze_backtracking import build_backtracking_prompt
from multi_judge_backtracking import parse_judge_json

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

DB_PATH = _P.DB_PATH
OUT_DIR = os.path.join(PANEL, 'subsample_720')
SAMPLE_504 = os.path.join(PANEL, 'sample_504', 'judgments_504.csv')
JUDGES = ['gemini-2.5-pro', 'gemini-3.1-pro-preview']
# Batch-API USD per 1M tokens (input, output), from ai.google.dev/gemini-api/docs/pricing; used for cost logging only.
PRICE = {'gemini-2.5-pro': (0.625, 5.0), 'gemini-3.1-pro-preview': (1.0, 6.0)}


def key_of(r) -> str:
    """Stable request key for one trace."""
    return f'{r.dataset}|{r.model}|{int(r.trace_index)}'


def draw_sample(per_cell: int, seed: int) -> pd.DataFrame:
    """Sample per_cell traces per (dataset, teacher) among traces with a Gemini Flash count, excluding the 504 sample."""
    prev = pd.read_csv(SAMPLE_504)
    teachers = sorted(prev.model.unique())
    conn = sqlite3.connect(DB_PATH)
    q = ("SELECT dataset, model, trace_index, num_backtracking_steps AS flash_count FROM backtracking_results "
         "WHERE error IS NULL AND dataset IN ('math','gpqa','lsat') AND model IN (%s)" % ','.join('?' * len(teachers)))
    pool = pd.read_sql(q, conn, params=teachers)
    seen = set(map(key_of, prev.itertuples()))
    pool = pool[~pool.apply(key_of, axis=1).isin(seen)]
    samp = pool.groupby(['dataset', 'model'], group_keys=False).apply(lambda g: g.sample(min(per_cell, len(g)), random_state=seed))
    texts = []
    for r in samp.itertuples():
        t = conn.execute("SELECT trace_text FROM traces WHERE dataset=? AND model=? AND trace_index=?",
                         (r.dataset, r.model, int(r.trace_index))).fetchone()
        texts.append(zlib.decompress(t[0]).decode('utf-8') if t and t[0] else None)
    samp['trace_text'] = texts
    samp = samp.dropna(subset=['trace_text']).reset_index(drop=True)
    logger.info(f"sample: {len(samp)} traces over {samp.groupby(['dataset', 'model']).ngroups} cells (504 sample excluded)")
    return samp


def submit(args):
    """Write the shared JSONL request file, upload it once, and create one batch job per judge."""
    import google.genai as genai
    os.makedirs(OUT_DIR, exist_ok=True)
    samp = draw_sample(args.per_cell, args.seed)
    samp.drop(columns=['trace_text']).to_csv(os.path.join(OUT_DIR, 'sample.csv'), index=False)
    path = os.path.join(OUT_DIR, 'requests.jsonl')
    with open(path, 'w') as f:
        for r in samp.itertuples():
            f.write(json.dumps({'key': key_of(r), 'request': {
                'contents': [{'role': 'user', 'parts': [{'text': build_backtracking_prompt(r.trace_text)}]}],
                'system_instruction': {'parts': [{'text': system_instruction_backtracking[r.dataset]}]},
                'generation_config': {'temperature': 0.0, 'max_output_tokens': 16384}}}) + '\n')
    client = genai.Client(api_key=os.environ['GEMINI_API_KEY'])
    up = client.files.upload(file=path, config={'display_name': 'bt_subsample_requests', 'mime_type': 'jsonl'})
    jobs = {}
    for judge in JUDGES:
        job = client.batches.create(model=judge, src=up.name, config={'display_name': f'bt_subsample_{judge}'})
        jobs[judge] = job.name
        logger.info(f"{judge}: batch {job.name} state {job.state}")
    json.dump({'jobs': jobs, 'file': up.name, 'n': len(samp), 'per_cell': args.per_cell, 'seed': args.seed,
               'submitted': str(datetime.now())}, open(os.path.join(OUT_DIR, 'jobs.json'), 'w'), indent=1)


def collect(args):
    """Poll each batch job; when done, download results, parse counts and usage, and write judgments.csv."""
    import google.genai as genai
    client = genai.Client(api_key=os.environ['GEMINI_API_KEY'])
    meta = json.load(open(os.path.join(OUT_DIR, 'jobs.json')))
    samp = pd.read_csv(os.path.join(OUT_DIR, 'sample.csv'))
    samp['key'] = samp.apply(key_of, axis=1)
    total = 0.0
    for judge, name in meta['jobs'].items():
        job = client.batches.get(name=name)
        logger.info(f"{judge}: {job.state}")
        if job.state.name != 'JOB_STATE_SUCCEEDED':
            continue
        raw = client.files.download(file=job.dest.file_name).decode('utf-8')
        open(os.path.join(OUT_DIR, f'raw_{judge}.jsonl'), 'w').write(raw)
        recs = []
        for line in raw.splitlines():
            o = json.loads(line)
            resp = o.get('response') or {}
            u = resp.get('usageMetadata', {})
            text = ''.join(p.get('text', '') for c in resp.get('candidates', [])[:1]
                           for p in c.get('content', {}).get('parts', []) if not p.get('thought'))
            recs.append({'key': o['key'], 'count': parse_judge_json(text) if text else None,
                         'in': u.get('promptTokenCount', 0), 'out': u.get('candidatesTokenCount', 0),
                         'think': u.get('thoughtsTokenCount', 0), 'error': json.dumps(o['error']) if o.get('error') else None})
        d = pd.DataFrame(recs)
        pi, po = PRICE[judge]
        usd = (d['in'].sum() * pi + (d.out.sum() + d.think.sum()) * po) / 1e6
        total += usd
        col = judge.replace('-', '_').replace('.', '_')
        samp = samp.merge(d.rename(columns={c: f'{c}_{col}' for c in d.columns if c != 'key'}), on='key', how='left')
        logger.info(f"{judge}: {len(d)} results, parse fail {d['count'].isna().sum()}, errors {d.error.notna().sum()}, "
                    f"mean think {d.think.mean():.0f}, ${usd:.2f} batch")
    samp.to_csv(os.path.join(OUT_DIR, 'judgments.csv'), index=False)
    logger.info(f"collected; batch spend so far ${total:.2f}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['submit', 'collect'])
    ap.add_argument('--per_cell', type=int, default=20)
    ap.add_argument('--seed', type=int, default=1026)
    a = ap.parse_args()
    logger.info(f"Starting {__name__}: ts={datetime.now()}, user={os.getenv('USER')}, mode={a.mode}")
    submit(a) if a.mode == 'submit' else collect(a)
