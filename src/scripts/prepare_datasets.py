"""Fetch and check the three evaluation datasets (MATH, GPQA main, LSAT-AR).

MATH is materialised as the local copy ./math_consolidated_test that src/utils.load_dataset reads; GPQA and LSAT-AR are
loaded through the Hugging Face cache. Every dataset is checked against the content hash of the copy used in the paper.

Sources:
  math  DigitalLearningGmbH/MATH-lighteval, split test, revision 0530c786...: 5,000 problems, identical (rows, order,
        fields) to the paper's math_consolidated_test (columns problem, level, type, solution).
  gpqa  Idavidrein/gpqa, config gpqa_main, split train (448 questions; gated: accept the terms on the Hub, set HF_TOKEN).
        Answer letters are shuffled at generation time with random.seed(42) (src/utils.get_question_answer).
  lsat  tasksource/lsat-ar, split train: all 1,585 items (no subsetting).

Usage:
    python src/scripts/prepare_datasets.py [--datasets math,gpqa,lsat] [--out_dir .]
"""

import argparse
import hashlib
import json
import logging
import os
import sys
from datetime import datetime

import datasets

logger = logging.getLogger(__name__)
SPECS = {
    "math": dict(path="DigitalLearningGmbH/MATH-lighteval", name=None, split="test",
                 revision="0530c78699ea5e8eb5530600900e1f328b48acad", n=5000,
                 sha256="804b82e41b90de44fab144ab186dc52d0edea39f67085a065e9a18b289f65113"),
    "gpqa": dict(path="Idavidrein/gpqa", name="gpqa_main", split="train", revision=None, n=448,
                 sha256="670203956c5821a0e7296efcc5a6537cfdffbad6c90d32ad90ef015d0b227fd9"),
    "lsat": dict(path="tasksource/lsat-ar", name=None, split="train", revision=None, n=1585,
                 sha256="41776483bc57f66a67f454d9d459e534d69f77a9098625db04ee3490f91be410"),
}
MATH_COLUMNS = ["problem", "level", "type", "solution"]



def content_sha256(ds: datasets.Dataset) -> str:
    """Order-sensitive SHA-256 over the JSON of every row (keys sorted)."""
    m = hashlib.sha256()
    for row in ds:
        m.update(json.dumps(row, sort_keys=True, ensure_ascii=False, default=str).encode())
    return m.hexdigest()



def prepare(name: str, out_dir: str, math_parquet: str = None) -> bool:
    """Load one dataset (saving MATH to out_dir) and return True if its row count and hash match the paper copy.

    math_parquet optionally points to a local MATH-lighteval test parquet for offline use.
    """
    s = SPECS[name]
    if name == "math" and math_parquet:
        ds = datasets.load_dataset("parquet", data_files=math_parquet, split="train")
    else:
        ds = datasets.load_dataset(s["path"], s["name"], split=s["split"], revision=s["revision"])
    if name == "math":
        ds = ds.select_columns(MATH_COLUMNS)
        target = os.path.join(out_dir, "math_consolidated_test")
        ds.save_to_disk(target)
        ds = datasets.load_from_disk(target)
        logger.info(f"math: saved {len(ds)} problems -> {target}")
    digest = content_sha256(ds)
    ok = len(ds) == s["n"] and digest == s["sha256"]
    logger.info(f"{name}: n={len(ds)} (expected {s['n']}), sha256 {'matches' if ok else 'DIFFERS from'} the paper copy")
    return ok



if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Fetch and verify MATH / GPQA / LSAT-AR")
    ap.add_argument("--datasets", default="math,gpqa,lsat")
    ap.add_argument("--out_dir", default=".")
    ap.add_argument("--math_parquet", default=None,
                    help="optional local data/test-00000-of-00001.parquet of MATH-lighteval (skips the Hub)")
    args = ap.parse_args()
    logger.info(f"Starting {__name__}: timestamp={datetime.now()}, user={os.getenv('USER')}")
    results = {d: prepare(d, args.out_dir, args.math_parquet) for d in args.datasets.split(",")}
    sys.exit(0 if all(results.values()) else 1)
