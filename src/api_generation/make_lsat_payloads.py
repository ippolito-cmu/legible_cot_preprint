"""Write Fireworks batch-inference JSONL payloads for LSAT-AR, one file per API-served teacher.

Outputs (next to this script): lsat_kimi_k2_thinking.jsonl (temperature 1.0, top_p 0.95, max_tokens 8192) and
lsat_deepseek.jsonl (temperature 0.6, max_tokens 8192). Each line has `custom_id` ("lsat-<dataset index>") and `body`.
Usage: python src/api_generation/make_lsat_payloads.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.utils import load_dataset, get_question_answer
from src.utils.prompts import REASONING_SYSTEM_PROMPTS

DATASET_NAME = "lsat"
OUTPUT_DIR = os.path.dirname(__file__)

MODELS = {
    "kimi_k2_thinking": {
        "filename": "lsat_kimi_k2_thinking.jsonl",
        "params": {
            "max_tokens": 8192,
            "temperature": 1.0,
            "top_p": 0.95,
        },
    },
    "deepseek": {
        "filename": "lsat_deepseek.jsonl",
        "params": {
            "max_tokens": 8192,
            "temperature": 0.6,
        },
    },
}


def build_messages(system_prompt: str, user_prompt: str) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def main():
    print(f"Loading {DATASET_NAME} dataset...")
    dataset = load_dataset(DATASET_NAME)
    system_prompt = REASONING_SYSTEM_PROMPTS[DATASET_NAME]
    print(f"Loaded {len(dataset)} examples.")

    # Build (orig_index, question) pairs in dataset order
    items = []
    for orig_idx, item in enumerate(dataset):
        question, _ = get_question_answer(DATASET_NAME, item)
        items.append((orig_idx, question))

    for model_key, cfg in MODELS.items():
        out_path = os.path.join(OUTPUT_DIR, cfg["filename"])
        params = cfg["params"]
        count = 0
        with open(out_path, "w") as f:
            for orig_idx, question in items:
                messages = build_messages(system_prompt, question)
                body = {"messages": messages, **params}
                record = {
                    "custom_id": f"lsat-{orig_idx}",
                    "body": body,
                }
                f.write(json.dumps(record) + "\n")
                count += 1
        print(f"Wrote {count} records to {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
