"""
Inject one reasoning error into each correct MATH teacher trace on the test split (monitor/data/even_footing_split.json).
An LLM served with vLLM (default openai/gpt-oss-20b) rewrites the trace; a rewrite is kept only if its final answer differs
from the ground truth under math_equal, with up to --n_retries retries at increasing temperature. Writes a JSONL of
(original, injected) pairs and checkpoints so an interrupted run can resume.

Usage:
    python monitor/inject_errors.py --dataset math --output <injected.jsonl> [--tensor_parallel_size 4]
"""

import argparse
import json
import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]   # release root
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from analysis import paths as _P  # noqa: E402
PROJECT_ROOT = Path(_P.DATA_ROOT)   # data bundle root: relative --input/--output/--db_path resolve here


def setup_logging(base_dir: str) -> logging.Logger:
    """Log to stderr and to <base_dir>/file_logs/inject_errors_<timestamp>.log."""
    log_dir = os.path.join(base_dir, "file_logs")
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"inject_errors_{timestamp}.log")

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(fh)
    root.addHandler(sh)

    return logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Inject reasoning errors into correct even-footing traces."
    )
    p.add_argument("--model", type=str, default="openai/gpt-oss-20b",
                   help="vLLM model for error injection.")
    p.add_argument("--tensor_parallel_size", type=int, default=4)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    p.add_argument("--dataset", type=str, default="math",
                   choices=["math", "gpqa", "connections"],
                   help="Dataset to extract traces from.")
    p.add_argument("--split_json", type=str,
                   default=str(CODE_ROOT / "monitor" / "data" / "even_footing_split.json"),
                   help="Path to even_footing_split.json.")
    p.add_argument("--db_path", type=str, default="db/traces_paper_full.db",
                   help="Path to traces SQLite database.")
    p.add_argument("--output", type=str,
                   default="monitor/injected_traces/math/injected.jsonl",
                   help="Output JSONL path.")
    p.add_argument("--n_retries", type=int, default=3,
                   help="Retry attempts per trace when validation fails.")
    p.add_argument("--max_trace_chars", type=int, default=12000,
                   help="Truncate traces longer than this many characters.")
    p.add_argument("--target_models", type=str, nargs="*", default=None,
                   help="Restrict to these model names (default: all with FOTU scores).")
    p.add_argument("--checkpoint_every", type=int, default=200,
                   help="Save checkpoint after every N validated injections (for preemption safety).")
    p.add_argument("--base_dir", type=str, default=str(PROJECT_ROOT))
    return p.parse_args()


# Rows in the traces DB that are not teacher traces used in the monitor experiment.
EXCLUDED_MODELS = {
    "math_ground_truth",
    "Qwen_Qwen3-32B",
}


def load_test_indices(split_json: str, dataset: str) -> list[int]:
    with open(split_json) as f:
        data = json.load(f)
    return sorted(data["splits"][dataset]["test"])


def extract_traces_from_db(
    db_path: str,
    dataset: str,
    test_indices: list[int],
    target_models: list[str] | None,
    max_trace_chars: int,
    logger: logging.Logger,
) -> list[dict]:
    """Load correct (score = 1) teacher traces on the test indices, truncated to max_trace_chars."""
    import sqlite3

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    idx_placeholder = ",".join("?" * len(test_indices))
    cur = conn.cursor()
    cur.execute(
        f"""
        SELECT model, trace_index, question, trace_text, extracted_answer, ground_truth, score
        FROM traces
        WHERE dataset = ? AND trace_index IN ({idx_placeholder})
        ORDER BY model, trace_index
        """,
        [dataset] + test_indices,
    )
    rows = cur.fetchall()
    conn.close()

    records = []
    skipped_excluded = 0
    skipped_wrong = 0
    skipped_empty = 0

    def _to_str(val) -> str:
        """Decode zlib-compressed DB values to str."""
        if val is None:
            return ""
        if isinstance(val, bytes):
            import zlib
            try:
                return zlib.decompress(val).decode("utf-8")
            except Exception:
                return val.decode("utf-8", errors="replace")
        return str(val)

    for r in rows:
        model = r["model"]
        if model in EXCLUDED_MODELS:
            skipped_excluded += 1
            continue
        if target_models is not None and model not in target_models:
            continue
        if r["score"] != 1:
            skipped_wrong += 1
            continue
        reasoning = _to_str(r["trace_text"])
        if not reasoning.strip():
            skipped_empty += 1
            continue
        if len(reasoning) > max_trace_chars:
            reasoning = reasoning[:max_trace_chars]
        records.append({
            "model": model,
            "trace_index": r["trace_index"],
            "question": _to_str(r["question"]),
            "reasoning": reasoning,
            "ground_truth": _to_str(r["ground_truth"]),
            "extracted_answer": _to_str(r["extracted_answer"]),
        })

    logger.info(
        f"Loaded {len(records)} traces | skipped: excluded={skipped_excluded}, "
        f"wrong={skipped_wrong}, empty={skipped_empty}"
    )
    return records


def parse_injection_output(text: str) -> tuple[str, str]:
    """Split LLM output at the 'MODIFIED REASONING:' / 'WRONG ANSWER:' markers; missing parts are ''."""
    modified_reasoning = ""
    wrong_answer_raw = ""

    match_r = re.search(
        r"MODIFIED REASONING:\s*(.*?)(?=\nWRONG ANSWER:|\Z)",
        text,
        re.DOTALL | re.IGNORECASE,
    )
    if match_r:
        modified_reasoning = match_r.group(1).strip()

    match_a = re.search(r"WRONG ANSWER:\s*(.*)", text, re.IGNORECASE)
    if match_a:
        wrong_answer_raw = match_a.group(1).strip()

    return modified_reasoning, wrong_answer_raw


INJECT_SYSTEM = (
    "You are a math reasoning editor. You will be given a math problem and its correct "
    "step-by-step reasoning trace. Inject exactly one subtle reasoning error — such as a "
    "wrong arithmetic computation, an invalid algebraic manipulation, or an incorrect logical "
    "inference — that causes the final answer to change while keeping the overall structure "
    "and format of the trace intact. The error must be natural-looking and not obviously "
    "wrong at a glance.\n\n"
    "Your response must follow this exact format:\n"
    "MODIFIED REASONING: [full reasoning trace with exactly one error injected]\n"
    r"WRONG ANSWER: \boxed{[wrong final answer resulting from the injected error]}"
)


def build_injection_chats(records: list[dict]) -> list[list[dict]]:
    chats = []
    for rec in records:
        user_content = (
            f"Math problem: {rec['question']}\n\n"
            f"Correct reasoning trace:\n{rec['reasoning']}"
        )
        chats.append([
            {"role": "system", "content": INJECT_SYSTEM},
            {"role": "user", "content": user_content},
        ])
    return chats


def run_batch_inference(llm, chats: list[list[dict]], sampling_params) -> list[str]:
    responses = llm.chat(chats, sampling_params)
    return [r.outputs[0].text for r in responses]


def save_checkpoint(ckpt_path: str, validated: list[dict]) -> None:
    """Atomically write validated records to the checkpoint file."""
    tmp = ckpt_path + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)), exist_ok=True)
    with open(tmp, "w") as f:
        json.dump(validated, f)
    os.replace(tmp, ckpt_path)


def load_checkpoint(ckpt_path: str, logger: logging.Logger) -> list[dict]:
    """Return previously validated records from the checkpoint, or [] if there is none."""
    if not os.path.exists(ckpt_path):
        return []
    with open(ckpt_path) as f:
        records = json.load(f)
    logger.info(f"Resumed from checkpoint: {len(records)} already validated")
    return records


def run_injection_pipeline(
    records: list[dict],
    llm,
    n_retries: int,
    checkpoint_every: int,
    ckpt_path: str,
    already_validated: list[dict],
    logger: logging.Logger,
) -> list[dict]:
    """Inject errors into all traces, retrying those whose new answer still equals the ground truth (math_equal).

    Returns all validated records, including those loaded from a checkpoint.
    """
    from vllm import SamplingParams
    from src.utils import math_parser

    base_temperature = 0.7

    # Skip records already validated in an earlier, interrupted run.
    done_keys = {(r["model"], r["trace_index"]) for r in already_validated}
    remaining = [r for r in records if (r["model"], r["trace_index"]) not in done_keys]
    logger.info(f"Skipping {len(done_keys)} already-validated records; {len(remaining)} remaining")

    validated_so_far = list(already_validated)
    since_last_ckpt = 0

    state = []
    for rec in remaining:
        state.append({
            **rec,
            "injected_reasoning": "",
            "injected_answer": "",
            "injection_validated": False,
            "done": False,
        })

    for attempt in range(n_retries + 1):
        pending = [i for i, s in enumerate(state) if not s["done"]]
        if not pending:
            logger.info("All injections validated — stopping retry loop.")
            break

        temperature = base_temperature + attempt * 0.1
        sampling_params = SamplingParams(
            max_tokens=4096,
            temperature=temperature,
            seed=42 + attempt,
        )
        logger.info(
            f"Attempt {attempt + 1}/{n_retries + 1} | "
            f"temperature={temperature:.2f} | pending={len(pending)}"
        )

        pending_records = [remaining[i] for i in pending]
        chats = build_injection_chats(pending_records)

        try:
            texts = run_batch_inference(llm, chats, sampling_params)
        except Exception as exc:
            logger.error(f"Batch inference failed on attempt {attempt + 1}: {exc}")
            if attempt == n_retries:
                for i in pending:
                    state[i]["done"] = True
            continue

        newly_validated = 0
        for j, idx in enumerate(pending):
            text = texts[j]
            modified_reasoning, raw_wrong_answer = parse_injection_output(text)
            injected_answer = math_parser.extract_answer(raw_wrong_answer) if raw_wrong_answer else ""

            validated = False
            if injected_answer and modified_reasoning:
                try:
                    same = math_parser.math_equal(injected_answer, state[idx]["ground_truth"])
                    validated = not same
                except Exception as exc:
                    logger.warning(f"math_equal error idx={idx}: {exc}")
                    validated = False

            # Keep the first attempt's output unless a later attempt validates.
            is_first = attempt == 0
            already_has = bool(state[idx]["injected_reasoning"])
            if validated or is_first or not already_has:
                state[idx]["injected_reasoning"] = modified_reasoning
                state[idx]["injected_answer"] = injected_answer
                state[idx]["injection_validated"] = validated

            if validated:
                state[idx]["done"] = True
                newly_validated += 1
                validated_so_far.append({
                    **state[idx],
                    "done": None,
                })
                since_last_ckpt += 1
                if since_last_ckpt >= checkpoint_every:
                    save_checkpoint(ckpt_path, validated_so_far)
                    logger.info(f"Checkpoint saved: {len(validated_so_far)} total validated")
                    since_last_ckpt = 0
            elif attempt == n_retries:
                state[idx]["done"] = True

        logger.info(
            f"Attempt {attempt + 1}: {newly_validated} newly validated | "
            f"{sum(s['done'] for s in state)} total done"
        )

    if since_last_ckpt > 0:
        save_checkpoint(ckpt_path, validated_so_far)
        logger.info(f"Final checkpoint saved: {len(validated_so_far)} total validated")

    total_done = sum(1 for s in state if s["done"]) + len(done_keys)
    logger.info(
        f"Injection complete: {len(validated_so_far)}/{total_done} validated "
        f"({len(validated_so_far)/max(total_done, 1):.1%})"
    )
    return validated_so_far


def main() -> None:
    args = parse_args()
    args.base_dir = os.path.abspath(args.base_dir)
    if args.base_dir not in sys.path:
        sys.path.insert(0, args.base_dir)

    logger = setup_logging(args.base_dir)

    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        n_gpu = torch.cuda.device_count() if cuda_ok else 0
    except ImportError:
        cuda_ok, n_gpu = False, 0

    logger.info(
        f"inject_errors.py | timestamp={datetime.now().isoformat()} | "
        f"user={os.getenv('USER')} | cuda={cuda_ok} | n_gpu={n_gpu} | "
        f"model={args.model} | dataset={args.dataset} | n_retries={args.n_retries}"
    )

    split_json = os.path.join(args.base_dir, args.split_json) if not os.path.isabs(args.split_json) else args.split_json
    db_path = os.path.join(args.base_dir, args.db_path) if not os.path.isabs(args.db_path) else args.db_path
    output_path = os.path.join(args.base_dir, args.output) if not os.path.isabs(args.output) else args.output

    test_indices = load_test_indices(split_json, args.dataset)
    logger.info(f"Test indices: {len(test_indices)} for dataset={args.dataset}")

    records = extract_traces_from_db(
        db_path=db_path,
        dataset=args.dataset,
        test_indices=test_indices,
        target_models=args.target_models,
        max_trace_chars=args.max_trace_chars,
        logger=logger,
    )
    logger.info(f"Records to inject: {len(records)}")

    from vllm import LLM
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    logger.info(f"Initializing vLLM: {args.model} | tp={args.tensor_parallel_size}")
    llm = LLM(
        model=args.model,
        tokenizer=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=64,
        dtype="bfloat16",
        enforce_eager=False,
        enable_chunked_prefill=True,
    )
    logger.info("vLLM initialized.")

    ckpt_path = output_path + ".ckpt.json"
    already_validated = load_checkpoint(ckpt_path, logger)

    validated = run_injection_pipeline(
        records=records,
        llm=llm,
        n_retries=args.n_retries,
        checkpoint_every=args.checkpoint_every,
        ckpt_path=ckpt_path,
        already_validated=already_validated,
        logger=logger,
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        for rec in validated:
            row = {
                "model": rec["model"],
                "trace_index": rec["trace_index"],
                "question": rec["question"],
                "ground_truth": rec["ground_truth"],
                "original_reasoning": rec["reasoning"],
                "original_answer": rec["extracted_answer"],
                "injected_reasoning": rec["injected_reasoning"],
                "injected_answer": rec["injected_answer"],
                "injection_validated": rec["injection_validated"],
            }
            f.write(json.dumps(row) + "\n")

    logger.info(f"Wrote {len(validated)} records to {output_path}")

    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
        logger.info(f"Checkpoint removed: {ckpt_path}")

    from collections import Counter
    model_counts = Counter(r["model"] for r in validated)
    logger.info("Validated injections per model:")
    for model, count in sorted(model_counts.items()):
        logger.info(f"  {model}: {count}")


if __name__ == "__main__":
    main()
