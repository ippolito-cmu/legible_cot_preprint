"""
Re-count backtracking steps with additional LLM judges on a fixed 504-trace sample (the traces of the redundancy-rubric
sample), for comparison with the Gemini 2.5 Flash counts stored in the traces DB. Gemini models need GEMINI_API_KEY;
models whose name starts with "gpt" or "o" use the OpenAI API. Results are appended as count_<judge> columns, and judges
already present are skipped.

Usage:
    python appendix/multi_judge_backtracking.py --judges gemini-2.5-pro gemini-3.1-pro-preview
"""

import argparse
import json
import logging
import os
import sqlite3
import sys
import zlib
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

import pandas as pd

from src.utils.prompts import system_instruction_backtracking
from src.scripts.analyze_backtracking import build_backtracking_prompt

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))   # release root
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis import paths as _P  # noqa: E402
PANEL = _P.data('appendix', 'judge_panel')   # inputs and results under the data root
DB_PATH = _P.DB_PATH
OUT_DIR = os.path.join(PANEL, 'sample_504')
os.makedirs(OUT_DIR, exist_ok=True)
PATH = os.path.join(OUT_DIR, 'judgments_504.csv')


def parse_judge_json(text):
    try:
        s = text[text.index('{'):text.rindex('}') + 1]
        obj = json.loads(s)
        steps = obj.get('backtracking_steps') or obj.get('steps') or []
        if isinstance(steps, list):
            return len(steps)
        return int(obj.get('num_backtracking_steps', 0))
    except Exception:
        return None


def load_sample():
    conn = sqlite3.connect(DB_PATH)
    prev = pd.read_csv(os.path.join(PANEL, 'rubric_redundancy', 'rubric_judgments.csv'))
    rows = []
    for _, r in prev.iterrows():
        bt = conn.execute("SELECT num_backtracking_steps FROM backtracking_results WHERE dataset=? AND model=? AND trace_index=? AND error IS NULL",
                          (r.dataset, r.model, int(r.trace_index))).fetchone()
        t = conn.execute("SELECT trace_text FROM traces WHERE dataset=? AND model=? AND trace_index=?",
                         (r.dataset, r.model, int(r.trace_index))).fetchone()
        if not t or not t[0]:
            continue
        rows.append({'dataset': r.dataset, 'model': r.model, 'trace_index': int(r.trace_index),
                     'flash_count': bt[0] if bt else None,
                     'trace_text': zlib.decompress(t[0]).decode('utf-8')})
    df = pd.DataFrame(rows)
    logger.info(f"unified sample: {len(df)} traces; flash coverage {df.flash_count.notna().mean():.1%}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--judges', nargs='+', required=True)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    logger.info(f"Starting multi_judge_v2: ts={datetime.now()}, user={os.getenv('USER')}")
    samp = load_sample()
    if os.path.exists(PATH):
        prev = pd.read_csv(PATH)
        keep = [c for c in prev.columns if c.startswith('count_')]
        samp = samp.merge(prev[['dataset', 'model', 'trace_index'] + keep],
                          on=['dataset', 'model', 'trace_index'], how='left')
        logger.info(f"resumed with prior judge columns: {keep}")

    import google.genai as genai
    from google.genai import types as gtypes
    gclient = genai.Client(api_key=os.environ['GEMINI_API_KEY'])
    lock = Lock()

    for judge in args.judges:
        col = 'count_' + judge.replace('-', '_').replace('.', '_').replace('/', '_')
        if col in samp.columns and samp[col].notna().mean() > 0.9:
            logger.info(f"skip {judge} (done)")
            continue
        samp[col] = samp.get(col)

        def call(i_row):
            i, row = i_row
            if judge.startswith(('gpt', 'o')):
                from openai import OpenAI
                oc = OpenAI()
                resp = oc.chat.completions.create(model=judge, messages=[
                    {'role': 'system', 'content': system_instruction_backtracking[row.dataset]},
                    {'role': 'user', 'content': build_backtracking_prompt(row.trace_text)}])
                return i, parse_judge_json(resp.choices[0].message.content or '')
            resp = gclient.models.generate_content(
                model=judge, contents=build_backtracking_prompt(row.trace_text),
                config=gtypes.GenerateContentConfig(
                    system_instruction=system_instruction_backtracking[row.dataset],
                    temperature=0.0, max_output_tokens=16384))
            return i, parse_judge_json(resp.text or '')

        todo = [(i, r) for i, r in samp.iterrows() if pd.isna(samp.at[i, col])]
        logger.info(f"{judge}: {len(todo)} to judge")
        n_err = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(call, t): t[0] for t in todo}
            done = 0
            for fu in as_completed(futs):
                try:
                    i, v = fu.result()
                    with lock:
                        samp.at[i, col] = v
                except Exception as e:
                    n_err += 1
                    if n_err <= 5:
                        logger.warning(str(e)[:100])
                done += 1
                if done % 50 == 0:
                    logger.info(f"{judge}: {done}/{len(todo)} (err={n_err})")
                    samp.drop(columns=['trace_text']).to_csv(PATH, index=False)
        samp.drop(columns=['trace_text']).to_csv(PATH, index=False)
        logger.info(f"{judge} done (errors={n_err})")
    logger.info("All judges done.")


if __name__ == '__main__':
    main()
