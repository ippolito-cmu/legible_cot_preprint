"""
common.py: Shared loaders and statistics for the table builders in analysis/scripts.
Scope: the 12 paper teachers x {math, gpqa, lsat} x {Phi-3-Mini, Llama-3.2-1B}. Teacher correctness is traces.score;
MATH answers are graded with math_equal (src/utils/math_parser.py).
"""

import glob
import logging
import os
import pickle
import sqlite3
import subprocess
import sys
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

CODE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, CODE_ROOT)
sys.path.insert(0, os.path.join(CODE_ROOT, 'analysis', 'lib'))   # helpers in analysis/lib

from analysis import paths as P  # noqa: E402
import curve_analyses as CURVES  # right-edge-binned transfer-utility curve

logger = logging.getLogger(__name__)


ROOT = P.DATA_ROOT          # data bundle root (inputs)
DB_PATH = P.DB_PATH
CACHE = P.CACHE              # regenerated caches ($LEGIVAL_OUT_ROOT/cache)
RESULTS = P.RESULTS          # regenerated result CSVs ($LEGIVAL_OUT_ROOT/results)
TEX = P.TEX                  # regenerated LaTeX tables / figures ($LEGIVAL_OUT_ROOT/tex)
DATASETS = ['math', 'gpqa', 'lsat']
STUDENTS = {'phi': 'microsoft_phi_3_mini_128k', 'llama': 'meta_llama_llama_3_2_1b'}
PAPER_TEACHERS = list(CURVES.PAPER_TEACHERS)
MISMATCHED = ['Qwen_Qwen3-4B', 'Qwen_Qwen3-8B', 'openai_gpt-oss-20b', 'openai_gpt-oss-120b']
PU_COLS = ['teacher_model', 'trace_index', 'num_steps', 'total_steps', 'percentage_complete',
           'score', 'teacher_score', 'extracted_answer']
N_PERM = 100_000
SEED = 20261019


def setup_logging(name: str) -> None:
    """Log to the console and to $LEGIVAL_OUT_ROOT/logs/<name>_<timestamp>.log, and emit a run header."""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(
                            os.path.join(P.LOG_DIR, f'{name}_{datetime.now():%Y%m%d_%H%M%S}.log'))])
    logger.info(f"Starting {name}: timestamp={datetime.now()}, user={os.getenv('USER')}, "
                f"git={git_hash()}, project=Legi-Val-1")


def git_hash() -> str:
    """Short HEAD hash of the repo, or 'unknown'."""
    try:
        return subprocess.check_output(['git', '-C', CODE_ROOT, 'rev-parse', '--short', 'HEAD'], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return 'unknown'


def connect() -> sqlite3.Connection:
    """Open the main DB read-only."""
    return sqlite3.connect(f'file:{DB_PATH}?mode=ro', uri=True)


def _in(vals) -> str:
    return ','.join(f"'{v}'" for v in vals)


def traces_meta(conn, ds: str) -> pd.DataFrame:
    """Teacher-side metadata (model, trace_index, t_score, t_answer, ground_truth) for the paper teachers."""
    return pd.read_sql_query(
        f"SELECT model, trace_index, score AS t_score, extracted_answer AS t_answer, ground_truth "
        f"FROM traces WHERE dataset=? AND model IN ({_in(PAPER_TEACHERS)})", conn, params=(ds,))


def _caption_span(tex: str):
    """(start, end) of the first \\caption{...} argument incl. braces (balanced), or None."""
    i = tex.find('\\caption{')
    if i < 0:
        return None
    j, depth = i + len('\\caption'), 0
    for k in range(j, len(tex)):
        depth += {'{': 1, '}': -1}.get(tex[k], 0) if tex[k - 1] != '\\' else 0
        if depth == 0:
            return j, k + 1
    return None


CAPTION_STUB = 'Generated caption. '   # prefix of builder-written captions; marks a caption as not final


def is_stub_caption(caption: str) -> bool:
    """True for a builder-written caption (CAPTION_STUB prefix, or the older 'TODO(' marker)."""
    return CAPTION_STUB in caption or 'TODO(' in caption


def keep_caption(path: str, tex: str) -> str:
    """Swap in the caption of the same-named existing table ($LEGIVAL_PAPER_TEX, else `path` itself), if it has a final
    caption; otherwise return tex unchanged."""
    src = os.path.join(P.PAPER_TEX, os.path.basename(path)) if P.PAPER_TEX else path
    if not os.path.exists(src):
        return tex
    old = open(src).read()
    so, sn = _caption_span(old), _caption_span(tex)
    if not so or not sn or is_stub_caption(old[so[0]:so[1]]):
        return tex
    return tex[:sn[0]] + old[so[0]:so[1]] + tex[sn[1]:]


def trace_texts(conn, ds: str):
    """Yield (model, trace_index, text, ground_truth, score) for paper teachers."""
    for m, i, raw, gt, sc in conn.execute(
            f"SELECT model, trace_index, trace_text, ground_truth, score FROM traces "
            f"WHERE dataset=? AND model IN ({_in(PAPER_TEACHERS)})", (ds,)):
        try:
            t = zlib.decompress(raw).decode('utf-8') if isinstance(raw, bytes) else (raw or '')
        except Exception:
            t = ''
        yield m, i, t, gt, sc


GRADE_TIMEOUT_S = 10          # grading timeout per pair; a timeout scores 0
GRADE_MEM_BYTES = 6 * 2 ** 30  # per-worker address-space cap; a sympy blow-up scores 0 instead of OOM-killing the job


class _GradeTimeout(Exception):
    pass


def _grade_worker_init():
    import resource
    import signal
    resource.setrlimit(resource.RLIMIT_AS, (GRADE_MEM_BYTES, GRADE_MEM_BYTES))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(_GradeTimeout()))


def _paper_grade(pair):
    """Grade one (answer, gold) pair with math_equal; returns (pair, score, status)."""
    import signal
    from src.utils import math_parser as pmp
    a, g = pair
    signal.alarm(GRADE_TIMEOUT_S)
    try:
        return pair, int(bool(pmp.math_equal(a, g))), 'ok'
    except _GradeTimeout:
        return pair, 0, 'timeout'
    except MemoryError:
        return pair, 0, 'memory'
    except Exception:
        return pair, 0, 'error'
    finally:
        signal.alarm(0)


def paper_grade_pairs(pairs, workers: int = 16, ckpt: str = None) -> dict:
    """Grade (answer, gold) MATH pairs with math_equal; returns {(answer, gold): 0/1}.

    A pair that exceeds the timeout scores 0 and its worker is killed. `ckpt` is an optional checkpoint pickle.
    """
    from pebble import ProcessPool
    from concurrent.futures import TimeoutError as FTimeout
    res, status = (pickle.load(open(ckpt, 'rb')) if ckpt and os.path.exists(ckpt) else ({}, {}))
    todo = [p for p in pairs if p not in res]
    logger.info(f"grading {len(todo)} pairs ({len(res)} from checkpoint)")
    with ProcessPool(max_workers=workers, max_tasks=2000, initializer=_grade_worker_init) as pool:
        it = pool.map(_paper_grade, todo, timeout=GRADE_TIMEOUT_S + 5).result()
        for k, p in enumerate(todo):
            try:
                _, s, st = next(it)
            except FTimeout:
                s, st = 0, 'timeout_killed'
            except StopIteration:
                break
            except Exception:
                s, st = 0, 'error'
            res[p] = s
            status[st] = status.get(st, 0) + 1
            if ckpt and (k + 1) % 20000 == 0:
                pickle.dump((res, status), open(ckpt, 'wb'))
    if ckpt:
        pickle.dump((res, status), open(ckpt, 'wb'))
    logger.info(f"paper-grader status counts: {status}")
    return res


def load_pu(conn, ds: str, stu: str) -> pd.DataFrame:
    """Per-prefix rows (PU_COLS) for the paper teachers and one student ('phi' or 'llama'); scores as floats."""
    df = pd.read_sql_query(f"SELECT {','.join(PU_COLS)} FROM pu_{ds}_{STUDENTS[stu]} "
                           f"WHERE teacher_model IN ({_in(PAPER_TEACHERS)})", conn)
    df['score'] = df.score.astype(float)
    df['teacher_score'] = df.teacher_score.astype(float)
    return df


def rows_by_trace(df: pd.DataFrame, col: str = 'score', exclude_zero: bool = True) -> dict:
    """Group PU rows into trace_index -> [(percentage_complete, value)] (0-step solo rows excluded)."""
    if exclude_zero:
        df = df[df.num_steps > 0]
    out = defaultdict(list)
    for t, p, s in zip(df.trace_index, df.percentage_complete, df[col]):
        out[t].append((float(p), float(s)))
    return out


def teacher_curve(df: pd.DataFrame, interp: bool = True, carry: bool = True) -> np.ndarray:
    """Teacher-level TU curve over the 50-bin right-edge grid (trace-weighted mean per bin; NaN = undefined)."""
    M, _, _ = CURVES.trace_curve_matrix(rows_by_trace(df), interp=interp, carry=carry)
    with np.errstate(invalid='ignore'):
        return np.nanmean(M, axis=0) if len(M) else np.full(CURVES.NBINS, np.nan)


def fotu_from_curve(curve: np.ndarray, max_pct: float = 100.0) -> float:
    """Mean of defined curve bins with right edge <= max_pct (FOTU when max_pct=100)."""
    sel = curve[CURVES.GRID <= max_pct + 1e-9]
    sel = sel[~np.isnan(sel)]
    return float(sel.mean()) if sel.size else np.nan


def perm_spearman(x, y, n: int = N_PERM, seed: int = SEED):
    """Spearman rho with a two-sided label-permutation p-value; returns (rho, p)."""
    from scipy.stats import rankdata
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = (rx - rx.mean()) / rx.std(), (ry - ry.mean()) / ry.std()
    rho = float((rx * ry).mean())
    rng = np.random.default_rng(seed)
    P = rng.permuted(np.tile(ry, (n, 1)), axis=1)
    null = (P * rx).mean(axis=1)
    return rho, float((np.abs(null) >= abs(rho) - 1e-12).mean())
