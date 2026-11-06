"""
paths.py: Resolves input data, output and optional resource locations for all analysis scripts.

Environment variables (all optional except LEGIVAL_DATA_ROOT when ./data does not exist):
  LEGIVAL_DATA_ROOT  root of the released data bundle (layout in README.md, "Data")
  LEGIVAL_DB         SQLite trace database (default: $LEGIVAL_DATA_ROOT/db/traces_paper_full.db, the merged paper DB)
  LEGIVAL_OUT_ROOT   where regenerated outputs go (default: ./regenerated); subdirs tex/, results/, cache/, logs/
  LEGIVAL_PAPER_TEX  optional directory of the paper's .tex tables; builders copy captions from same-named files,
                     and build_monitor.py compares its monitor tables against them
  LEGIVAL_FONT_DIR   optional directory of .ttf files (Volkhov, Ubuntu Mono) used by the figure builders
"""

import logging
import os

logger = logging.getLogger(__name__)


CODE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_ROOT = os.path.abspath(os.environ.get('LEGIVAL_DATA_ROOT', os.path.join(CODE_ROOT, 'data')))
DB_PATH = os.path.abspath(os.environ.get('LEGIVAL_DB', os.path.join(DATA_ROOT, 'db', 'traces_paper_full.db')))
OUT_ROOT = os.path.abspath(os.environ.get('LEGIVAL_OUT_ROOT', os.path.join(CODE_ROOT, 'regenerated')))
TEX = os.path.join(OUT_ROOT, 'tex')
RESULTS = os.path.join(OUT_ROOT, 'results')
CACHE = os.path.join(OUT_ROOT, 'cache')
LOG_DIR = os.path.join(OUT_ROOT, 'logs')
PAPER_TEX = os.environ.get('LEGIVAL_PAPER_TEX') or None
FONT_DIR = os.environ.get('LEGIVAL_FONT_DIR') or None

for _d in (TEX, RESULTS, CACHE, LOG_DIR):
    os.makedirs(_d, exist_ok=True)


def data(*parts: str) -> str:
    """Absolute path of a file inside the data bundle (not checked for existence)."""
    return os.path.join(DATA_ROOT, *parts)


def rel(path: str) -> str:
    """Return '$DATA/...', '$OUT/...' or '$CODE/...' for provenance strings, or the basename for other paths."""
    p = os.path.abspath(path)
    for root, tag in ((OUT_ROOT, '$OUT'), (DATA_ROOT, '$DATA'), (CODE_ROOT, '$CODE')):
        if p == root or p.startswith(root + os.sep):
            return tag + p[len(root):]
    return os.path.basename(p)
