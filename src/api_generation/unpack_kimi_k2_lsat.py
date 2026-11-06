"""Convert the per-request Kimi-K2-Thinking responses from run_kimi_k2_fireworks.py into an LSAT-AR trace pickle.

Reads cache/lsat-<N>.json next to this script and writes outputs/traces/lsat/traces_moonshotai_kimi-k2-thinking.pkl
in the same layout as src/scripts/generate_traces.py. Each completion is stored as
"<think>{reasoning_content}</think>\\n{content}" so the standard Kimi extractors apply.
Usage: python src/api_generation/unpack_kimi_k2_lsat.py
"""

import json
import os
import pickle
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.utils import load_dataset, get_question_answer
from src.utils.extractors import extract_answer
from src.utils.graders import grade_answer
from src.utils.prompts import REASONING_SYSTEM_PROMPTS


DATASET_NAME = "lsat"
CACHE_DIR    = Path(__file__).parent / "cache"
OUTPUT_DIR   = Path(__file__).parent.parent.parent / "outputs" / "traces" / "lsat"
OUTPUT_FILE  = "traces_moonshotai_kimi-k2-thinking.pkl"

MODEL_NAME_FOR_EXTRACTION = "kimi-k2-thinking"
MODEL_NAME_DISPLAY        = "moonshotai/kimi-k2-thinking"

SAMPLING_PARAMS = {"max_tokens": 8192, "temperature": 1.0, "top_p": 0.95}


def load_cache(cache_dir: Path) -> dict[int, dict]:
    """Return {dataset index: {'content', 'reasoning'}} from the lsat-<N>.json cache files."""
    result = {}
    for path in cache_dir.glob("lsat-*.json"):
        idx = int(path.stem.split("-")[1])
        with open(path) as f:
            data = json.load(f)
        msg = data["choices"][0]["message"]
        result[idx] = {
            "content":   msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or "",
        }
    return result


def build_pickle(
    cache: dict[int, dict],
    questions: list[str],
    ground_truths: list[str],
) -> dict:
    """Build the trace pickle dict; all lists follow dataset order, with empty entries for missing indices."""
    n = len(questions)
    assert len(ground_truths) == n

    missing = [i for i in range(n) if i not in cache]
    if missing:
        print(f"WARNING: {len(missing)} indices missing from cache: {missing[:10]}...")

    completions_list        = []
    traces_list             = []
    extracted_answers_list  = []
    scores_list             = []
    scores_boosted_list     = []

    for i in range(n):
        if i not in cache:
            completions_list.append("")
            traces_list.append("")
            extracted_answers_list.append(None)
            scores_list.append(0)
            scores_boosted_list.append(0)
            continue

        content   = cache[i]["content"]
        reasoning = cache[i]["reasoning"]

        completion = f"<think>{reasoning}</think>\n{content}"

        trace = reasoning.strip()

        extracted_answer = extract_answer(completion, DATASET_NAME, MODEL_NAME_FOR_EXTRACTION)

        gt    = ground_truths[i]
        score = grade_answer(DATASET_NAME, extracted_answer, gt)
        score_boosted = 1 if (gt in trace or score == 1) else 0

        completions_list.append(completion)
        traces_list.append(trace)
        extracted_answers_list.append(extracted_answer)
        scores_list.append(score)
        scores_boosted_list.append(score_boosted)

        if (i + 1) % 200 == 0:
            print(f"  Processed {i+1}/{n}...")

    avg_score   = sum(scores_list) / n
    avg_boosted = sum(scores_boosted_list) / n
    print(f"Average score: {avg_score:.4f}  |  Average boosted: {avg_boosted:.4f}")

    return {
        "metadata": {
            "model_name":           MODEL_NAME_DISPLAY,
            "dataset_name":         DATASET_NAME,
            "collected_on":         str(datetime.now()),
            "average_score":        avg_score,
            "average_boosted_score": avg_boosted,
            "system_prompt":        REASONING_SYSTEM_PROMPTS[DATASET_NAME],
            "sampling_params":      SAMPLING_PARAMS,
        },
        "data": {
            "questions":          questions,
            "completions":        completions_list,
            "traces":             traces_list,
            "extracted_answers":  extracted_answers_list,
            "scores":             scores_list,
            "scores_boosted":     scores_boosted_list,
            "ground_truth_answers": ground_truths,
        },
    }


def main():
    print(f"Loading {DATASET_NAME} dataset...")
    dataset = load_dataset(DATASET_NAME)
    n = len(dataset)
    print(f"Loaded {n} examples.")

    questions, ground_truths = [], []
    for item in dataset:
        q, gt = get_question_answer(DATASET_NAME, item)
        questions.append(q)
        ground_truths.append(gt)

    print(f"Loading cache from {CACHE_DIR}...")
    cache = load_cache(CACHE_DIR)
    print(f"Loaded {len(cache)} cached responses ({n - len(cache)} missing).")

    print(f"\nBuilding pickle (n={n})...")
    pkl = build_pickle(cache, questions, ground_truths)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / OUTPUT_FILE
    with open(out_path, "wb") as f:
        pickle.dump(pkl, f)
    print(f"\nSaved: {out_path}")

    # Sanity check
    with open(out_path, "rb") as f:
        check = pickle.load(f)
    assert len(check["data"]["questions"]) == n
    assert len(check["data"]["traces"]) == n
    assert check["data"]["questions"][0] == questions[0], "Index 0 question mismatch!"

    # Spot-check a cached entry
    sample_idx = sorted(cache.keys())[0]
    print(f"\nSpot check — index {sample_idx}:")
    print(f"  extracted_answer : {check['data']['extracted_answers'][sample_idx]}")
    print(f"  ground_truth     : {ground_truths[sample_idx]}")
    print(f"  score            : {check['data']['scores'][sample_idx]}")
    print(f"  trace[:100]      : {check['data']['traces'][sample_idx][:100]}")
    print(f"\nMetadata: {check['metadata']}")
    print("Sanity check passed.")


if __name__ == "__main__":
    main()
