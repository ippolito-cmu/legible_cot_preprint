"""Merge per-shard trace pkl files from generate_traces.py into a single pkl.

Usage:
    python -m src.scripts.merge_trace_shards --input_pattern "traces_*_shard*.pkl" --output_file traces.pkl
"""

import argparse
import glob
import logging
import pickle
from datetime import datetime
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

LIST_FIELDS = ["questions", "completions", "traces", "extracted_answers",
               "scores", "scores_boosted", "ground_truth_answers", "indices"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_pattern", required=True, help="Glob pattern for shard pkls.")
    parser.add_argument("--output_file", required=True, help="Path for merged output pkl.")
    args = parser.parse_args()

    shard_files = sorted(glob.glob(args.input_pattern))
    if not shard_files:
        raise FileNotFoundError(f"No files matched: {args.input_pattern}")
    logger.info(f"Merging {len(shard_files)} shards: {shard_files}")

    merged_data = {f: [] for f in LIST_FIELDS}
    base_metadata = None

    for path in shard_files:
        with open(path, "rb") as f:
            shard = pickle.load(f)
        if base_metadata is None:
            base_metadata = dict(shard["metadata"])
        for field in LIST_FIELDS:
            merged_data[field].extend(shard["data"][field])
        logger.info(f"  {path}: {len(shard['data']['scores'])} traces")

    n = len(merged_data["scores"])
    correct = sum(merged_data["scores"])
    base_metadata["average_score"] = correct / n if n else 0
    base_metadata["average_boosted_score"] = sum(merged_data.get("scores_boosted", merged_data["scores"])) / n if n else 0
    base_metadata["merged_from_shards"] = shard_files
    base_metadata["collected_on"] = datetime.now().isoformat()

    out = Path(args.output_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"metadata": base_metadata, "data": merged_data}, f)

    logger.info(f"Merged {n} traces (accuracy={base_metadata['average_score']:.3f}) -> {out}")


if __name__ == "__main__":
    main()
