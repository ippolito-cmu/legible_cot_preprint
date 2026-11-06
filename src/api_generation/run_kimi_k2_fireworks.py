"""Send lsat_kimi_k2_thinking.jsonl (from make_lsat_payloads.py) to the Fireworks chat-completions API (kimi-k2-thinking).

Each raw response is saved as cache/<custom_id>.json next to this script; cached requests are skipped on re-run.
Needs FIREWORKS_API_KEY in the environment or in the .env file named by ENV_FILE.
Usage: python src/api_generation/run_kimi_k2_fireworks.py
"""

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from openai import OpenAI
from dotenv import load_dotenv


SCRIPT_DIR   = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
ENV_FILE     = PROJECT_ROOT / ".env"   # holds FIREWORKS_API_KEY; never committed

INPUT_JSONL  = SCRIPT_DIR / "lsat_kimi_k2_thinking.jsonl"
CACHE_DIR    = SCRIPT_DIR / "cache"

MODEL = "accounts/fireworks/models/kimi-k2-thinking"

# Fixed API params (non-sampling settings)
API_PARAMS = {
    "presence_penalty":  0,
    "frequency_penalty": 0,
}
# Sampling params (max_tokens, temperature, top_p) are read per-record from the payload body.

# OpenAI client is created after dotenv is loaded in main(); passed to workers via closure.
_client: OpenAI | None = None

MAX_WORKERS   = 8     # concurrent threads
MAX_RETRIES   = 5     # per request
BACKOFF_BASE  = 2.0   # seconds; doubles each retry
RETRY_STATUSES = {429, 500, 502, 503, 504}


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


def load_requests(path: Path) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def already_cached(custom_id: str) -> bool:
    """Return True if a successful response is already cached for custom_id."""
    cache_file = CACHE_DIR / f"{custom_id}.json"
    if not cache_file.exists():
        return False
    try:
        with open(cache_file) as f:
            data = json.load(f)
        # Accept if it looks like a successful choices response
        return bool(data.get("choices"))
    except Exception:
        return False


def save_raw(custom_id: str, response_data: dict) -> None:
    out = CACHE_DIR / f"{custom_id}.json"
    with open(out, "w") as f:
        json.dump(response_data, f)


def call_api(
    custom_id: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> dict:
    """Stream one chat completion, retrying transient errors, and return it as a non-streaming response dict."""
    from openai import APIStatusError, APIConnectionError

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            stream = _client.chat.completions.create(
                model=MODEL,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stream=True,
                **API_PARAMS,
            )
            # Collect both the answer (content) and the thinking trace (reasoning_content).
            content_parts   = []
            reasoning_parts = []
            last_chunk = None
            for chunk in stream:
                last_chunk = chunk
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta:
                    if delta.content:
                        content_parts.append(delta.content)
                    # reasoning_content is a provider extension, not a standard OpenAI field.
                    rc = getattr(delta, "reasoning_content", None)
                    if rc:
                        reasoning_parts.append(rc)
            full_content   = "".join(content_parts)
            full_reasoning = "".join(reasoning_parts)
            # Build a plain dict mirroring the non-streaming response shape
            response_dict = {
                "id":      last_chunk.id if last_chunk else None,
                "model":   last_chunk.model if last_chunk else MODEL,
                "object":  "chat.completion",
                "choices": [{
                    "index":         0,
                    "finish_reason": (
                        last_chunk.choices[0].finish_reason if last_chunk and last_chunk.choices else None
                    ),
                    "message": {
                        "role":             "assistant",
                        "content":          full_content,
                        "reasoning_content": full_reasoning or None,
                    },
                }],
                "usage": (
                    last_chunk.usage.model_dump() if last_chunk and last_chunk.usage else None
                ),
            }
            return response_dict

        except APIStatusError as exc:
            if exc.status_code in RETRY_STATUSES:
                wait = BACKOFF_BASE ** attempt
                logger.warning(
                    "[%s] HTTP %d on attempt %d/%d — retrying in %.1fs",
                    custom_id, exc.status_code, attempt, MAX_RETRIES, wait,
                )
                time.sleep(wait)
                continue
            raise RuntimeError(
                f"[{custom_id}] Non-retryable HTTP {exc.status_code}: {exc.message}"
            )

        except APIConnectionError as exc:
            wait = BACKOFF_BASE ** attempt
            logger.warning(
                "[%s] Connection error on attempt %d/%d (%s) — retrying in %.1fs",
                custom_id, attempt, MAX_RETRIES, exc, wait,
            )
            time.sleep(wait)

    raise RuntimeError(f"[{custom_id}] Exhausted {MAX_RETRIES} retries.")


def process_one(record: dict) -> tuple[str, bool, str | None]:
    """Call the API for one record unless cached; return (custom_id, success, error message or None)."""
    custom_id = record["custom_id"]
    if already_cached(custom_id):
        return custom_id, True, "skipped (cached)"

    body     = record["body"]
    messages = body["messages"]
    try:
        response = call_api(
            custom_id,
            messages,
            max_tokens  = body["max_tokens"],
            temperature = body["temperature"],
            top_p       = body["top_p"],
        )
        save_raw(custom_id, response)
        return custom_id, True, None
    except Exception as exc:
        logger.error("[%s] Failed: %s", custom_id, exc)
        return custom_id, False, str(exc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process at most N pending records (useful for smoke tests).",
    )
    args = parser.parse_args()

    logger.info(
        "Starting run_kimi_k2_fireworks.py | timestamp=%s | user=%s",
        datetime.now().isoformat(),
        os.getenv("USER", "unknown"),
    )

    # Load API key and initialize OpenAI client pointed at Fireworks
    load_dotenv(ENV_FILE)
    api_key = os.getenv("FIREWORKS_API_KEY")
    if not api_key:
        logger.error("FIREWORKS_API_KEY not set (checked %s)", ENV_FILE)
        sys.exit(1)
    logger.info("Loaded FIREWORKS_API_KEY from %s", ENV_FILE)

    global _client
    _client = OpenAI(
        api_key=api_key,
        base_url="https://api.fireworks.ai/inference/v1",
    )

    # Prepare cache dir
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Cache directory: %s", CACHE_DIR)

    # Load requests
    records = load_requests(INPUT_JSONL)
    logger.info("Loaded %d records from %s", len(records), INPUT_JSONL)

    # Filter to pending
    pending = [r for r in records if not already_cached(r["custom_id"])]
    cached_count = len(records) - len(pending)
    logger.info(
        "Already cached: %d | Pending: %d", cached_count, len(pending)
    )

    if not pending:
        logger.info("All requests already cached. Nothing to do.")
        return

    if args.limit:
        pending = pending[: args.limit]
        logger.info("--limit %d: running %d records", args.limit, len(pending))

    # Run concurrently
    success_count = 0
    fail_count    = 0
    start_time    = time.time()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {
            pool.submit(process_one, record): record["custom_id"]
            for record in pending
        }
        for i, future in enumerate(as_completed(futures), 1):
            custom_id, ok, msg = future.result()
            if ok:
                success_count += 1
                if msg != "skipped (cached)":
                    logger.info("[%d/%d] OK  %s", i, len(pending), custom_id)
            else:
                fail_count += 1
                logger.error("[%d/%d] ERR %s — %s", i, len(pending), custom_id, msg)

            # Progress every 50 completions
            if i % 50 == 0:
                elapsed = time.time() - start_time
                rate = i / elapsed if elapsed > 0 else 0
                remaining = (len(pending) - i) / rate if rate > 0 else float("inf")
                logger.info(
                    "Progress: %d/%d  |  %.1f req/s  |  ETA ~%.0fs",
                    i, len(pending), rate, remaining,
                )

    elapsed_total = time.time() - start_time
    logger.info(
        "Done. success=%d  failures=%d  elapsed=%.1fs",
        success_count, fail_count, elapsed_total,
    )
    if fail_count:
        logger.warning("%d requests failed — re-run to retry.", fail_count)
        sys.exit(1)


if __name__ == "__main__":
    main()
