"""Convert Fireworks batch-inference results for DeepSeek-R1-0528 on LSAT-AR into a trace pickle.

Reads the batch output JSONL given by --input and writes outputs/traces/lsat/traces_fireworks_deepseek-r1-0528.pkl
in the same layout as src/scripts/generate_traces.py ('metadata' + 'data' lists in dataset order).
Usage: python src/api_generation/unpack_fireworks_lsat.py [--input <batch output .jsonl>]
"""

import argparse
import json
import os
import pickle
import sys
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.utils import load_dataset, get_question_answer
from src.utils.extractors import extract_trace, extract_answer
from src.utils.graders import grade_answer
from src.utils.prompts import REASONING_SYSTEM_PROMPTS


DATASET_NAME = "lsat"
INPUT_JSONL = os.path.join(os.path.dirname(__file__), "payload_results", "batch_output.jsonl")   # default --input
OUTPUT_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "outputs", "traces", "lsat"
)
OUTPUT_FILENAME = "traces_fireworks_deepseek-r1-0528.pkl"

# Model name used to route trace/answer extraction ('deepseek' -> extract_trace_qwen, which handles <think> tags).
MODEL_NAME_FOR_EXTRACTION = "deepseek-r1-0528"
MODEL_NAME_DISPLAY = "fireworks/deepseek-r1-0528"


def load_jsonl(path: str) -> dict[int, dict]:
    """Return {dataset index: {'content', 'model'}} from the batch output JSONL."""
    result = {}
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            custom_id = rec["custom_id"]          # e.g. "lsat-223"
            idx = int(custom_id.split("-")[1])
            content = rec["response"]["choices"][0]["message"]["content"]
            model = rec["response"].get("model", MODEL_NAME_DISPLAY)
            result[idx] = {"content": content, "model": model}
    return result


def build_pickle(
    jsonl_records: dict[int, dict],
    questions: list[str],
    ground_truths: list[str],
) -> dict:
    """Build the trace pickle dict; all lists follow dataset order, with empty entries for missing indices."""
    n = len(questions)
    assert len(ground_truths) == n

    # Verify we have a result for every index
    missing = [i for i in range(n) if i not in jsonl_records]
    if missing:
        print(f"WARNING: {len(missing)} indices missing from JSONL: {missing[:10]}...")

    completions_list = []
    traces_list = []
    extracted_answers_list = []
    scores_list = []
    scores_boosted_list = []

    for i in range(n):
        if i not in jsonl_records:
            # Fill with empty values for missing indices
            completions_list.append("")
            traces_list.append("")
            extracted_answers_list.append(None)
            scores_list.append(0)
            scores_boosted_list.append(0)
            continue

        content = jsonl_records[i]["content"]

        # Extract reasoning trace (inside <think>...</think>)
        trace = extract_trace(content, MODEL_NAME_FOR_EXTRACTION, full=False)

        # Extract final answer from full content (full=True includes post-</think> text)
        extracted_answer = extract_answer(content, DATASET_NAME, MODEL_NAME_FOR_EXTRACTION)

        gt = ground_truths[i]
        score = grade_answer(DATASET_NAME, extracted_answer, gt)

        # Boosted score: 1 if the answer is correct or the gold letter appears anywhere in the trace.
        score_boosted = 1 if (gt in trace or score == 1) else 0

        completions_list.append(content)
        traces_list.append(trace)
        extracted_answers_list.append(extracted_answer)
        scores_list.append(score)
        scores_boosted_list.append(score_boosted)

        if (i + 1) % 200 == 0:
            print(f"  Processed {i+1}/{n}...")

    avg_score = sum(scores_list) / n
    avg_boosted = sum(scores_boosted_list) / n
    print(f"Average score: {avg_score:.4f}  |  Average boosted: {avg_boosted:.4f}")

    return {
        "metadata": {
            "model_name": MODEL_NAME_DISPLAY,
            "dataset_name": DATASET_NAME,
            "collected_on": str(datetime.now()),
            "average_score": avg_score,
            "average_boosted_score": avg_boosted,
            "system_prompt": REASONING_SYSTEM_PROMPTS[DATASET_NAME],
            "sampling_params": {
                "max_tokens": 8192,
                "temperature": 0.6,
            },
        },
        "data": {
            "questions": questions,
            "completions": completions_list,
            "traces": traces_list,
            "extracted_answers": extracted_answers_list,
            "scores": scores_list,
            "scores_boosted": scores_boosted_list,
            "ground_truth_answers": ground_truths,
        },
    }


def main():
    ap = argparse.ArgumentParser(description="Fireworks batch output JSONL -> LSAT trace pickle")
    ap.add_argument("--input", default=INPUT_JSONL, help="batch output JSONL downloaded from Fireworks")
    args = ap.parse_args()
    print(f"Loading {DATASET_NAME} dataset...")
    dataset = load_dataset(DATASET_NAME)
    print(f"Loaded {len(dataset)} examples.")

    questions = []
    ground_truths = []
    for item in dataset:
        q, gt = get_question_answer(DATASET_NAME, item)
        questions.append(q)
        ground_truths.append(gt)

    print(f"Loading JSONL: {args.input}")
    jsonl_records = load_jsonl(args.input)
    print(f"Loaded {len(jsonl_records)} JSONL records.")

    # Spot-check: confirm a sample custom_id maps to same question as dataset
    sample_idx = sorted(jsonl_records.keys())[0]
    print(f"\nSpot check — index {sample_idx}:")
    print(f"  question[:80]: {questions[sample_idx][:80]}")

    print(f"\nBuilding pickle (n={len(questions)})...")
    pkl = build_pickle(jsonl_records, questions, ground_truths)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)
    with open(out_path, "wb") as f:
        pickle.dump(pkl, f)
    print(f"\nSaved: {out_path}")

    # Sanity check: reload and verify
    with open(out_path, "rb") as f:
        check = pickle.load(f)
    assert len(check["data"]["questions"]) == len(dataset)
    assert len(check["data"]["traces"]) == len(dataset)
    assert check["data"]["questions"][0] == questions[0], "Index 0 question mismatch!"
    print("Sanity check passed.")
    print(f"Metadata: {check['metadata']}")


if __name__ == "__main__":
    main()
