"""
Count backtracking steps with Gemini 2.5 Pro and Gemini 3.1 Pro (Gemini Batch API) on all teacher traces that have a
Gemini Flash count, using the same prompt as backtracking_batch_subsample.py. Requests are split into chunks that fit the
API's enqueued-token limit, and submission stops at a per-judge USD cap. Needs GEMINI_API_KEY.

Modes:
  plan  : list the traces not already judged in the 504- and 720-trace samples, shuffle them (so stopping at the cap
          leaves a random remainder), chunk them and estimate per-chunk cost.
  run   : poll loop; collect finished chunks and submit the next one while actual + in-flight + next-chunk estimated cost
          stays within --cap_usd and in-flight tokens within --max_inflight.
  merge : write judgments.csv from all collected chunks plus the 504- and 720-trace samples.

Usage:
    python appendix/backtracking_batch_full.py plan|run|merge [--cap_usd 1000]
"""
import argparse
import json
import logging
import os
import sqlite3
import sys
import time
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
from backtracking_batch_subsample import DB_PATH, JUDGES, PRICE, SAMPLE_504, key_of

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

OUT_DIR = PANEL   # chunk files, state and the merged judgments.csv
SUB = os.path.join(PANEL, 'subsample_720', 'judgments.csv')
STATE = os.path.join(OUT_DIR, 'state.json')
TERMINAL = {'JOB_STATE_SUCCEEDED', 'JOB_STATE_FAILED', 'JOB_STATE_CANCELLED', 'JOB_STATE_EXPIRED'}


def col(judge: str) -> str:
    """Column suffix for a judge name."""
    return judge.replace('-', '_').replace('.', '_')


def load_state() -> dict:
    """Per-judge chunk state: {judge: {chunk: {job, status, tries, est_usd, usd}}}, plus uploaded files."""
    return json.load(open(STATE)) if os.path.exists(STATE) else {'files': {}, **{j: {} for j in JUDGES}}


def save_state(s: dict):
    """Atomic write of the state file."""
    tmp = STATE + '.tmp'
    json.dump(s, open(tmp, 'w'), indent=1)
    os.replace(tmp, STATE)


def request_line(key: str, dataset: str, text: str) -> str:
    """One Batch-API request, identical to the subsample call."""
    return json.dumps({'key': key, 'request': {
        'contents': [{'role': 'user', 'parts': [{'text': build_backtracking_prompt(text)}]}],
        'system_instruction': {'parts': [{'text': system_instruction_backtracking[dataset]}]},
        'generation_config': {'temperature': 0.0, 'max_output_tokens': 16384}}})


def plan(args):
    """Build the shuffled, chunked work list and the per-chunk cost estimates (plan.csv)."""
    os.makedirs(os.path.join(OUT_DIR, 'requests'), exist_ok=True)
    prev, sub = pd.read_csv(SAMPLE_504), pd.read_csv(SUB)
    teachers = sorted(prev.model.unique())
    conn = sqlite3.connect(DB_PATH)
    q = ("SELECT dataset, model, trace_index, num_backtracking_steps AS flash_count FROM backtracking_results "
         "WHERE error IS NULL AND dataset IN ('math','gpqa','lsat') AND model IN (%s)" % ','.join('?' * len(teachers)))
    pool = pd.read_sql(q, conn, params=teachers)
    pool['key'] = pool.apply(key_of, axis=1)
    done = set(map(key_of, prev.itertuples())) | set(sub.key)
    # Estimate input tokens from characters, calibrated on the 720-trace subsample (same prompt construction).
    chars = {}
    for r in pool.itertuples():
        t = conn.execute("SELECT trace_text FROM traces WHERE dataset=? AND model=? AND trace_index=?",
                         (r.dataset, r.model, int(r.trace_index))).fetchone()
        if t and t[0]:
            text = zlib.decompress(t[0]).decode('utf-8')
            chars[r.key] = len(build_backtracking_prompt(text)) + len(system_instruction_backtracking[r.dataset])
    pool['chars'] = pool.key.map(chars)
    s = sub.merge(pool[['key', 'chars']], on='key')
    tpc = s[f'in_{col(JUDGES[0])}'].sum() / s.chars.sum()
    work = pool[~pool.key.isin(done) & pool.chars.notna()].sample(frac=1, random_state=args.seed).reset_index(drop=True)
    work['est_in'] = (work.chars * tpc * 1.05).round().astype(int)
    work['chunk'] = (work.est_in.cumsum() // args.chunk_tokens).astype(int)
    # Per-dataset mean billed output (visible + thinking) from the subsample, x1.25 margin.
    for j in JUDGES:
        out = (sub[f'out_{col(j)}'] + sub[f'think_{col(j)}']).groupby(sub.dataset).mean()
        pi, po = PRICE[j]
        work[f'est_usd_{col(j)}'] = (work.est_in * pi + work.dataset.map(out) * 1.25 * po) / 1e6
    work.drop(columns=['chars']).to_csv(os.path.join(OUT_DIR, 'plan.csv'), index=False)
    logger.info(f"pool {len(pool)}, already judged {len(pool) - len(work)}, to judge {len(work)} "
                f"({work.dataset.value_counts().to_dict()}), tokens/char {tpc:.3f}, {work.chunk.nunique()} chunks, "
                f"est input {work.est_in.sum() / 1e6:.0f}M per judge")
    for j in JUDGES:
        logger.info(f"{j}: est ${work[f'est_usd_{col(j)}'].sum():.0f} batch (output x1.25 margin)")


def chunk_file(client, s: dict, work: pd.DataFrame, c: int) -> str:
    """Upload the request JSONL for chunk c once (re-upload if older than 40 h; files expire at 48 h)."""
    f = s['files'].get(str(c))
    if f and time.time() - f['t'] < 40 * 3600:
        return f['name']
    conn = sqlite3.connect(DB_PATH)
    path = os.path.join(OUT_DIR, 'requests', f'chunk_{c:03d}.jsonl')
    with open(path, 'w') as fh:
        for r in work[work.chunk == c].itertuples():
            t = conn.execute("SELECT trace_text FROM traces WHERE dataset=? AND model=? AND trace_index=?",
                             (r.dataset, r.model, int(r.trace_index))).fetchone()
            fh.write(request_line(r.key, r.dataset, zlib.decompress(t[0]).decode('utf-8')) + '\n')
    up = client.files.upload(file=path, config={'display_name': f'bt_full_chunk_{c:03d}', 'mime_type': 'jsonl'})
    s['files'][str(c)] = {'name': up.name, 't': time.time()}
    return up.name


def collect_job(client, judge: str, c: int, rec: dict):
    """Download a succeeded chunk, save raw JSONL, and record actual batch USD from usageMetadata."""
    job = client.batches.get(name=rec['job'])
    raw = client.files.download(file=job.dest.file_name).decode('utf-8')
    open(os.path.join(OUT_DIR, f'raw_{col(judge)}_{c:03d}.jsonl'), 'w').write(raw)
    pi, po = PRICE[judge]
    usd, n, err = 0.0, 0, 0
    for line in raw.splitlines():
        o = json.loads(line)
        u = (o.get('response') or {}).get('usageMetadata', {})
        usd += (u.get('promptTokenCount', 0) * pi + (u.get('candidatesTokenCount', 0) + u.get('thoughtsTokenCount', 0)) * po) / 1e6
        n += 1
        err += bool(o.get('error'))
    rec.update(status='collected', usd=usd, n=n, errors=err)


def run(args):
    """Poll loop: collect finished chunks and submit new ones within the in-flight token limit and the USD cap."""
    import google.genai as genai
    client = genai.Client(api_key=os.environ['GEMINI_API_KEY'])
    work = pd.read_csv(os.path.join(OUT_DIR, 'plan.csv'))
    chunks = sorted(work.chunk.unique())
    est_in = work.groupby('chunk').est_in.sum()
    s = load_state()
    while True:
        busy = False
        for j in JUDGES:
            st = s[j]
            est_usd = work.groupby('chunk')[f'est_usd_{col(j)}'].sum()
            for c, rec in st.items():
                if rec['status'] != 'submitted':
                    continue
                state = client.batches.get(name=rec['job']).state.name
                if state == 'JOB_STATE_SUCCEEDED':
                    collect_job(client, j, int(c), rec)
                    logger.info(f"{j} chunk {c}: collected n={rec['n']} errors={rec['errors']} ${rec['usd']:.2f} (est ${rec['est_usd']:.2f})")
                elif state in TERMINAL:
                    rec['status'] = 'failed'
                    logger.warning(f"{j} chunk {c}: {state} (try {rec['tries']})")
            spent = sum(r.get('usd', 0) for r in st.values())
            inflight = [int(c) for c, r in st.items() if r['status'] == 'submitted']
            committed = spent + sum(st[str(c)]['est_usd'] for c in inflight)
            tok = sum(est_in[c] for c in inflight)
            todo = [c for c in chunks if st.get(str(c), {}).get('status') in (None, 'failed')
                    and st.get(str(c), {}).get('tries', 0) < 3]
            for c in todo:
                if tok + est_in[c] > args.max_inflight or len(inflight) >= args.max_jobs:
                    break
                if committed + est_usd[c] > args.cap_usd:
                    logger.warning(f"{j}: cap ${args.cap_usd} would be exceeded by chunk {c} "
                                   f"(spent ${spent:.2f}, committed ${committed:.2f}, chunk est ${est_usd[c]:.2f}); not submitting")
                    break
                try:
                    job = client.batches.create(model=j, src=chunk_file(client, s, work, c),
                                                config={'display_name': f'bt_full_{j}_{c:03d}'})
                except Exception as e:
                    logger.warning(f"{j} chunk {c}: create failed ({str(e)[:200]}); retry next poll")
                    break
                st[str(c)] = {'job': job.name, 'status': 'submitted', 'tries': st.get(str(c), {}).get('tries', 0) + 1,
                              'est_usd': float(est_usd[c]), 'submitted': str(datetime.now())}
                inflight.append(c)
                tok += est_in[c]
                committed += est_usd[c]
                logger.info(f"{j} chunk {c}: submitted {job.name} ({est_in[c] / 1e6:.2f}M tok, est ${est_usd[c]:.2f})")
            save_state(s)
            n_done = sum(r['status'] == 'collected' for r in st.values())
            logger.info(f"{j}: {n_done}/{len(chunks)} chunks collected, spent ${spent:.2f}, in flight {len(inflight)}")
            busy |= bool(inflight) or (bool(todo) and committed + est_usd[todo[0]] <= args.cap_usd)
        if not busy:
            logger.info("nothing in flight and nothing submittable; exiting")
            return
        time.sleep(args.poll)


def merge(args):
    """Write judgments.csv: one row per trace with both judges' counts, including the 504- and 720-trace samples."""
    work = pd.read_csv(os.path.join(OUT_DIR, 'plan.csv'))
    out = work[['key', 'dataset', 'model', 'trace_index', 'flash_count']].assign(source='full')
    for j in JUDGES:
        recs = []
        for c in sorted(work.chunk.unique()):
            p = os.path.join(OUT_DIR, f'raw_{col(j)}_{c:03d}.jsonl')
            if not os.path.exists(p):
                continue
            for line in open(p):
                o = json.loads(line)
                resp = o.get('response') or {}
                text = ''.join(pt.get('text', '') for cd in resp.get('candidates', [])[:1]
                               for pt in cd.get('content', {}).get('parts', []) if not pt.get('thought'))
                recs.append({'key': o['key'], f'count_{col(j)}': parse_judge_json(text) if text else None})
        out = out.merge(pd.DataFrame(recs, columns=['key', f'count_{col(j)}']), on='key', how='left')
    prev, sub = pd.read_csv(SAMPLE_504), pd.read_csv(SUB)
    prev['key'] = prev.apply(key_of, axis=1)
    keep = ['key', 'dataset', 'model', 'trace_index', 'flash_count'] + [f'count_{col(j)}' for j in JUDGES]
    out = pd.concat([out, prev[keep].assign(source='july504'), sub[keep].assign(source='sub720')], ignore_index=True)
    out.to_csv(os.path.join(OUT_DIR, 'judgments.csv'), index=False)
    logger.info(f"judgments.csv: {len(out)} rows; non-null " + ', '.join(f"{j} {out[f'count_{col(j)}'].notna().sum()}" for j in JUDGES))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['plan', 'run', 'merge'])
    ap.add_argument('--seed', type=int, default=1030)
    ap.add_argument('--chunk_tokens', type=int, default=4_000_000, help='est. input tokens per chunk (keep below the account enqueued-token limit; 5M for the account used)')
    ap.add_argument('--max_inflight', type=int, default=4_500_000, help='est. enqueued input tokens per judge')
    ap.add_argument('--max_jobs', type=int, default=1)
    ap.add_argument('--cap_usd', type=float, default=1000.0, help='hard batch-USD cap per judge (actual + in-flight est.)')
    ap.add_argument('--poll', type=int, default=300)
    a = ap.parse_args()
    logger.info(f"Starting {__name__}: ts={datetime.now()}, user={os.getenv('USER')}, args={vars(a)}")
    {'plan': plan, 'run': run, 'merge': merge}[a.mode](a)
