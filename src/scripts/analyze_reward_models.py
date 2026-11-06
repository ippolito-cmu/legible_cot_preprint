"""Score every trace in `outputs/traces/<dataset>/traces_<teacher_model>.pkl` with a Hugging Face reward model,
producing one scalar reward per trace. Supports sharding (merge with merge_reward_model_shards.py).

Usage (single shard):
  python3 -m src.scripts.analyze_reward_models \
    --teacher_model "Qwen/QwQ-32B" \
    --dataset_name math \
    --reward_models OpenAssistant/reward-model-deberta-v3-large-v2

Sharded usage:
  python3 -m src.scripts.analyze_reward_models ... --num_shards 4 --shard_id 0

The reward model is loaded with `AutoModelForSequenceClassification`; `--logit_strategy` turns its logits into a
scalar. The scored text defaults to "Human: <question>\nAssistant: <trace>" (see `--input_mode`,
`--include_system_prompt`).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import os.path as osp
import pickle
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ML imports are optional so that --help works without torch/transformers installed.
try:
    import torch  # type: ignore
    from tqdm import tqdm
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

    _ML_DEPS_AVAILABLE = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    tqdm = None  # type: ignore
    AutoModelForSequenceClassification = None  # type: ignore
    AutoTokenizer = None  # type: ignore
    _ML_DEPS_AVAILABLE = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reward Model Analysis Script")

    # Trace selection
    parser.add_argument("--teacher_model", type=str, required=True, help="Teacher model name (e.g. 'Qwen/QwQ-32B')")
    parser.add_argument("--dataset_name", type=str, required=True, help="Dataset name (math|gpqa|connections|...)")
    parser.add_argument("--base_dir", type=str, default="outputs", help="Base directory containing outputs/traces")
    parser.add_argument("--trace_file", type=str, default=None, help="Optional explicit path to a traces_*.pkl")

    # Reward model
    parser.add_argument(
        "--reward_model",
        type=str,
        default=None,
        help=(
            "Single HF model ID to load. This script is designed to run one reward model per output. "
            "If omitted, uses a conservative default."
        ),
    )
    parser.add_argument(
        "--reward_models",
        type=str,
        nargs="+",
        default=None,
        help=(
            "DEPRECATED: Use --reward_model instead. If provided with exactly one value, it is treated as --reward_model. "
            "If multiple values are provided, this script will error to avoid producing non-RM-specific outputs."
        ),
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Pass trust_remote_code=True to HF loading (use only if you trust the repo).",
    )

    # Input construction
    parser.add_argument(
        "--input_mode",
        type=str,
        default="question_trace",
        choices=[
            "trace_only",
            "completion_only",
            "question_trace",
            "question_completion",
        ],
        help="How to build the text fed to the reward model.",
    )
    parser.add_argument(
        "--include_system_prompt",
        action="store_true",
        help="Include trace file's system_prompt (if present) in the scored text.",
    )

    # Scoring controls
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for reward model scoring")
    parser.add_argument("--max_length", type=int, default=2048, help="Tokenizer max_length (truncates long inputs)")
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Model dtype on GPU",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run on: 'auto' (cuda if available) or 'cpu' or 'cuda:0'",
    )
    parser.add_argument(
        "--device_map",
        type=str,
        default=None,
        help="Optional HF device_map (e.g. 'auto'). Useful for huge models.",
    )
    parser.add_argument(
        "--logit_strategy",
        type=str,
        default="auto",
        choices=["auto", "single", "class1", "diff_last_first"],
        help="How to convert logits -> scalar score.",
    )
    parser.add_argument(
        "--reward_transform",
        type=str,
        default="identity",
        choices=["identity", "sigmoid", "tanh"],
        help="Optional post-transform on scalar score.",
    )
    # --aggregate has no effect with a single reward model.
    parser.add_argument(
        "--aggregate",
        type=str,
        default="mean",
        choices=["mean", "min", "max", "first"],
        help="(Deprecated) Aggregation method. With a single reward model this has no effect.",
    )

    # Sharding
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of datapoints")
    parser.add_argument("--num_shards", type=int, default=1, help="Number of shards")
    parser.add_argument("--shard_id", type=int, default=0, help="Shard id (0-indexed)")
    parser.add_argument(
        "--checkpoint_interval",
        type=int,
        default=50,
        help="Save a resume checkpoint every N batches (0 = disabled). Enables safe preemption.",
    )

    # Output
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/reward_model_analysis",
        help="Base output directory for reward model analysis",
    )

    return parser.parse_args()


def _safe_model_dirname(model_id: str) -> str:
    return model_id.replace("/", "_")


def get_trace_path(base_dir: str, dataset_name: str, teacher_model: str) -> str:
    teacher_us = teacher_model.replace("/", "_")
    trace_path = osp.join(base_dir, "traces", dataset_name, f"traces_{teacher_us}.pkl")
    if not osp.exists(trace_path):
        raise FileNotFoundError(f"Trace file not found: {trace_path}")
    return trace_path


def load_pickle(path: str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        return pickle.load(f)


def chunked_indices(indices: Sequence[int], batch_size: int) -> Iterable[Sequence[int]]:
    for i in range(0, len(indices), batch_size):
        yield indices[i : i + batch_size]


def _resolve_device(device_arg: str) -> torch.device:
    if not _ML_DEPS_AVAILABLE:
        raise RuntimeError("Missing deps: install torch + transformers (and run inside the project venv).")
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _resolve_dtype(dtype_arg: str, device: torch.device) -> Optional[torch.dtype]:
    if not _ML_DEPS_AVAILABLE:
        raise RuntimeError("Missing deps: install torch + transformers (and run inside the project venv).")
    if dtype_arg == "auto":
        if device.type == "cuda":
            # fp16 for broad GPU compatibility.
            return torch.float16
        return None
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[dtype_arg]


def build_scoring_text(
    *,
    input_mode: str,
    include_system_prompt: bool,
    system_prompt: str,
    question: str,
    trace: str,
    completion: str,
) -> str:
    sys = (system_prompt or "").strip()
    q = (question or "").strip()

    if input_mode == "trace_only":
        body = (trace or "").strip()
        parts = []
        if include_system_prompt and sys:
            parts.append(f"System: {sys}")
        parts.append(body)
        return "\n".join([p for p in parts if p])

    if input_mode == "completion_only":
        body = (completion or "").strip()
        parts = []
        if include_system_prompt and sys:
            parts.append(f"System: {sys}")
        parts.append(body)
        return "\n".join([p for p in parts if p])

    if input_mode == "question_trace":
        a = (trace or "").strip()
        parts = []
        if include_system_prompt and sys:
            parts.append(f"System: {sys}")
        parts.append(f"Human: {q}")
        parts.append(f"Assistant: {a}")
        return "\n".join(parts)

    if input_mode == "question_completion":
        a = (completion or "").strip()
        parts = []
        if include_system_prompt and sys:
            parts.append(f"System: {sys}")
        parts.append(f"Human: {q}")
        parts.append(f"Assistant: {a}")
        return "\n".join(parts)

    raise ValueError(f"Unknown input_mode: {input_mode}")


def logits_to_score(logits: torch.Tensor, strategy: str) -> torch.Tensor:
    """Convert logits to a single scalar score per example."""
    if logits.ndim == 1:
        return logits

    if logits.ndim != 2:
        raise ValueError(f"Unexpected logits shape: {tuple(logits.shape)}")

    if strategy == "single":
        if logits.shape[1] != 1:
            raise ValueError("logit_strategy=single expects logits with shape [B,1]")
        return logits[:, 0]

    if strategy == "class1":
        if logits.shape[1] < 2:
            raise ValueError("logit_strategy=class1 expects at least 2 classes")
        return logits[:, 1]

    if strategy == "diff_last_first":
        if logits.shape[1] < 2:
            raise ValueError("logit_strategy=diff_last_first expects at least 2 classes")
        return logits[:, -1] - logits[:, 0]

    # auto
    if logits.shape[1] == 1:
        return logits[:, 0]
    if logits.shape[1] == 2:
        return logits[:, 1] - logits[:, 0]
    # Best-effort fallback: last class logit
    return logits[:, -1]


def transform_score(score: torch.Tensor, transform: str) -> torch.Tensor:
    if transform == "identity":
        return score
    if transform == "sigmoid":
        return torch.sigmoid(score)
    if transform == "tanh":
        return torch.tanh(score)
    raise ValueError(f"Unknown reward_transform: {transform}")


def aggregate_rewards(rewards_by_model: Dict[str, float], mode: str) -> float:
    vals = list(rewards_by_model.values())
    if not vals:
        return float("nan")
    if mode == "first":
        return float(vals[0])
    if mode == "mean":
        return float(np.mean(vals))
    if mode == "min":
        return float(np.min(vals))
    if mode == "max":
        return float(np.max(vals))
    raise ValueError(f"Unknown aggregate mode: {mode}")


def get_shard_path(args: argparse.Namespace, rm_safe: str) -> str:
    teacher_us = args.teacher_model.replace("/", "_")
    shard_dir = osp.join(args.output_dir, args.dataset_name, teacher_us, "shards")
    return osp.join(shard_dir, f"reward_model_{rm_safe}_shard{args.shard_id}of{args.num_shards}.pkl")


def get_checkpoint_path(args: argparse.Namespace, rm_safe: str) -> str:
    return get_shard_path(args, rm_safe)[:-4] + ".ckpt.pkl"


DEFAULT_REWARD_MODELS: List[str] = [
    "OpenAssistant/reward-model-deberta-v3-large-v2",
]


@dataclass
class LoadedRewardModel:
    model_id: str
    tokenizer: Any
    model: Any


def load_reward_model(
    model_id: str,
    *,
    device: torch.device,
    dtype: Optional[torch.dtype],
    device_map: Optional[str],
    trust_remote_code: bool,
) -> LoadedRewardModel:
    if not _ML_DEPS_AVAILABLE:
        raise RuntimeError("Missing deps: install torch + transformers (and run inside the project venv).")
    kwargs_tok = {"use_fast": True, "trust_remote_code": trust_remote_code}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs_tok)

    # Some checkpoints define no pad token, which batched padding requires.
    added_pad_token = False
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            added_pad_token = True

    # Default to right padding for sequence classification.
    if getattr(tokenizer, "padding_side", None) != "right":
        tokenizer.padding_side = "right"

    kwargs_model: Dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if dtype is not None:
        kwargs_model["torch_dtype"] = dtype
    if device_map is not None:
        kwargs_model["device_map"] = device_map

    model = AutoModelForSequenceClassification.from_pretrained(model_id, **kwargs_model)

    # If we had to add a new pad token, resize embeddings to match tokenizer.
    if added_pad_token:
        try:
            model.resize_token_embeddings(len(tokenizer))
        except Exception as e:
            raise RuntimeError(f"Failed to resize token embeddings after adding pad token for {model_id}: {e}")

    # Ensure model config knows the pad token id.
    if getattr(model, "config", None) is not None and getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    # If device_map is set, HF handles device placement.
    if device_map is None:
        model.to(device)

    model.eval()
    print(f"Loaded reward model: {model_id} on device {device} with dtype {dtype}")
    return LoadedRewardModel(model_id=model_id, tokenizer=tokenizer, model=model)


def analyze_reward_models(args: argparse.Namespace) -> Dict[str, Any]:
    if not _ML_DEPS_AVAILABLE:
        raise RuntimeError(
            "Missing required deps. Activate the repo environment (see run_*.sh) "
            "and ensure torch + transformers are installed."
        )
    trace_path = args.trace_file or get_trace_path(args.base_dir, args.dataset_name, args.teacher_model)
    traces_pkl = load_pickle(trace_path)

    data = traces_pkl.get("data", {})
    metadata = traces_pkl.get("metadata", {})

    system_prompt = metadata.get("system_prompt", "")

    questions: List[str] = data.get("questions", [])
    completions: List[str] = data.get("completions", [])
    traces: List[str] = data.get("traces", [])

    if not questions:
        raise ValueError("Trace pickle missing data['questions']")

    total = len(questions)
    if args.limit is not None:
        total = min(total, args.limit)

    if args.shard_id >= args.num_shards:
        raise ValueError(f"shard_id ({args.shard_id}) must be < num_shards ({args.num_shards})")

    # Interleaved sharding, as in pedagogical_utility.py.
    shard_indices = list(range(args.shard_id, total, args.num_shards))

    reward_model_id: Optional[str] = None
    if args.reward_model:
        reward_model_id = args.reward_model
    elif args.reward_models is not None:
        if len(args.reward_models) != 1:
            raise ValueError(
                "--reward_models is deprecated and must contain exactly one model id. "
                "Use --reward_model <id> and run one RM per invocation."
            )
        reward_model_id = args.reward_models[0]
    else:
        reward_model_id = DEFAULT_REWARD_MODELS[0]

    reward_model_safe = _safe_model_dirname(reward_model_id)
    reward_model_id_hash = hashlib.sha1(reward_model_id.encode("utf-8")).hexdigest()[:10]

    device = _resolve_device(args.device)
    dtype = _resolve_dtype(args.dtype, device)

    rm = load_reward_model(
        reward_model_id,
        device=device,
        dtype=dtype,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
    )

    # Resume from a partial checkpoint if one exists.
    ckpt_path = get_checkpoint_path(args, reward_model_safe)
    completed_set: set = set()
    results: List[Dict[str, Any]] = []

    if osp.exists(ckpt_path):
        print(f"Checkpoint found: {ckpt_path}")
        with open(ckpt_path, "rb") as _f:
            _ckpt = pickle.load(_f)
        completed_set = set(_ckpt.get("completed_indices", []))
        results = list(_ckpt.get("results", []))
        print(f"  Resuming: {len(completed_set)} indices already scored, {len(shard_indices) - len(completed_set)} remaining")
    else:
        print(f"No checkpoint found, scoring from scratch ({len(shard_indices)} indices)")

    remaining_indices = [i for i in shard_indices if i not in completed_set]

    with torch.no_grad():
        print("Starting reward model scoring...")
        batches = list(chunked_indices(remaining_indices, args.batch_size))
        for batch_num, batch_ids in enumerate(tqdm(batches, total=len(batches), desc="Scoring Batches")):
            texts: List[str] = []
            batch_meta: List[Tuple[int, str]] = []  # (index, question)
            for idx in batch_ids:
                q = questions[idx]
                t = traces[idx] if idx < len(traces) else ""
                c = completions[idx] if idx < len(completions) else ""
                text = build_scoring_text(
                    input_mode=args.input_mode,
                    include_system_prompt=args.include_system_prompt,
                    system_prompt=system_prompt,
                    question=q,
                    trace=t,
                    completion=c,
                )
                texts.append(text)
                batch_meta.append((idx, q))

            tok = rm.tokenizer
            model = rm.model

            enc = tok(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
            )

            # If device_map is used, tensors should stay on CPU and HF will move them.
            if args.device_map is None:
                enc = {k: v.to(device) for k, v in enc.items()}

            out = model(**enc)
            logits = out.logits
            scores = logits_to_score(logits, args.logit_strategy)
            scores = transform_score(scores, args.reward_transform)
            batch_scores = [float(x) for x in scores.detach().cpu().tolist()]

            for j, (idx, q) in enumerate(batch_meta):
                rm_reward = batch_scores[j]
                rewards_by_model = {reward_model_id: rm_reward}
                results.append(
                    {
                        "index": idx,
                        "question": q,
                        "rm_reward": rm_reward,
                        # Alias of rm_reward read by some downstream scripts.
                        "reward": rm_reward,
                        "reward_model": reward_model_id,
                        "rewards_by_model": rewards_by_model,
                    }
                )

            # Periodic checkpoint so an interrupted job can resume mid-shard.
            if args.checkpoint_interval > 0 and (batch_num + 1) % args.checkpoint_interval == 0:
                os.makedirs(osp.dirname(ckpt_path), exist_ok=True)
                with open(ckpt_path, "wb") as _cf:
                    pickle.dump(
                        {
                            "completed_indices": [r["index"] for r in results],
                            "results": results,
                            "checkpoint_at": datetime.now().isoformat(),
                        },
                        _cf,
                    )
                print(f"  Checkpoint saved ({len(results)} scored so far)")

    out = {
        "metadata": {
            "teacher_model": args.teacher_model,
            "dataset_name": args.dataset_name,
            "trace_file": trace_path,
            "trace_metadata": metadata,
            "reward_model": reward_model_id,
            "reward_model_safe": reward_model_safe,
            "reward_model_id_hash": reward_model_id_hash,
            "input_mode": args.input_mode,
            "include_system_prompt": bool(args.include_system_prompt),
            "logit_strategy": args.logit_strategy,
            "reward_transform": args.reward_transform,
            "aggregate": args.aggregate,
            "collected_on": datetime.now().isoformat(),
            "shard_info": {
                "num_shards": args.num_shards,
                "shard_id": args.shard_id,
                "num_datapoints": len(shard_indices),
                "interleaved": True,
            },
        },
        "data": results,
    }

    return out


def save_output(result: Dict[str, Any], args: argparse.Namespace) -> str:
    rm_safe = result["metadata"]["reward_model_safe"]
    out_path = get_shard_path(args, rm_safe)
    os.makedirs(osp.dirname(out_path), exist_ok=True)

    with open(out_path, "wb") as f:
        pickle.dump(result, f)

    ckpt_path = get_checkpoint_path(args, rm_safe)
    if osp.exists(ckpt_path):
        os.remove(ckpt_path)
        print(f"Checkpoint removed: {ckpt_path}")

    return out_path


def main() -> None:
    args = parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    # HF_TOKEN is read from the environment for gated reward models.
    hf_token = os.getenv("HF_TOKEN")
    if hf_token and "HF_HOME" not in os.environ:
        pass

    result = analyze_reward_models(args)
    out_path = save_output(result, args)

    rewards = [r.get("rm_reward") for r in result["data"] if isinstance(r.get("rm_reward"), (int, float))]
    if rewards:
        print(f"Saved shard to: {out_path}")
        print(f"Shard reward mean: {float(np.mean(rewards)):.4f} (n={len(rewards)})")
    else:
        print(f"Saved shard (empty) to: {out_path}")


if __name__ == "__main__":
    main()
