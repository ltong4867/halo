"""Run as ``python -m civic.eval.generate`` from the repo root. Generates rewrites for one split of prompts.parquet
from an OpenAI-compatible server into generations.jsonl."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import re
from pathlib import Path

import httpx
import pandas as pd

logger = logging.getLogger(__name__)

MAX_TOKENS = 3072
REQUEST_TIMEOUT_S = 600.0
RETRIES = 3
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
KEY_VARIABLE = "OPENROUTER_API_KEY"
_RETRY_STATUS = {429, 500, 502, 503, 504}


def normalize_provider(name: object) -> str:
    """Lowercase alphanumerics of a provider name, so "google-vertex" equals "Google Vertex"."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


async def post_chat(
    client: httpx.AsyncClient, url: str, payload: dict, headers: dict | None = None, retries: int = RETRIES
) -> dict:
    """POST a chat-completions payload and return the JSON body, retrying transport errors and 429/5xx with
    jittered backoff. Raises ``RuntimeError`` once retries are exhausted."""
    last = "no attempt"
    for attempt in range(retries + 1):
        if attempt:
            await asyncio.sleep(random.uniform(0.5, 1.5) * 2**attempt)
        try:
            response = await client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            last = f"{type(exc).__name__}: {exc}"
            continue
        if response.status_code in _RETRY_STATUS:
            last = f"HTTP {response.status_code}"
            continue
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
        return response.json()
    raise RuntimeError(f"retries exhausted ({last})")


def read_done(path: Path, model: str) -> set[tuple[str, int]]:
    """Keys (prompt_id, sample) already written to ``path`` for ``model``."""
    if not path.exists():
        return set()
    done = set()
    with path.open() as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row["model"] == model:
                    done.add((row["prompt_id"], row.get("sample", 0)))
    return done


def build_request(args: argparse.Namespace, messages: list[dict]) -> tuple[str, dict, dict | None]:
    """URL, payload and headers of one chat request for the chosen backend."""
    payload = {
        "model": args.model,
        "messages": messages,
        "temperature": args.temperature,
        "max_tokens": MAX_TOKENS,
    }
    if args.backend == "vllm":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        return f"{args.base_url.rstrip('/')}/chat/completions", payload, None
    payload["reasoning"] = {"enabled": False}
    payload["provider"] = {"order": [args.provider], "allow_fallbacks": False, "require_parameters": True}
    return f"{OPENROUTER_BASE_URL}/chat/completions", payload, {"Authorization": f"Bearer {os.environ[KEY_VARIABLE]}"}


async def _request_completion(client, args, messages) -> tuple[str, str | None, str]:
    """Completion text, serving provider and finish reason. A reply with no choice, null content, a finish reason
    other than ``stop`` or (openrouter) a provider other than the pinned one is a failed call and is retried.
    Raises ``RuntimeError`` once retries are exhausted."""
    url, payload, headers = build_request(args, messages)
    failure = "no attempt"
    for _ in range(RETRIES + 1):
        body = await post_chat(client, url, payload, headers)
        provider = body.get("provider")
        if args.backend == "openrouter" and normalize_provider(provider) != normalize_provider(args.provider):
            failure = f"provider mismatch: pinned {args.provider!r}, served {provider!r}"
            continue
        choices = body.get("choices")
        if not choices:
            failure = "no choices in reply"
            continue
        content, finish = (choices[0].get("message") or {}).get("content"), choices[0].get("finish_reason")
        if content is None or finish != "stop":
            failure = f"unusable reply (content null: {content is None}, finish_reason {finish!r})"
            continue
        return content, provider, finish
    raise RuntimeError(failure)


async def _generate_one(client, args, row, sample, semaphore, out, lock) -> bool:
    async with semaphore:
        try:
            completion, provider, finish = await _request_completion(client, args, list(row.messages))
        except RuntimeError as exc:
            logger.warning("prompt %s sample %d failed: %s", row.prompt_id, sample, exc)
            return False
    record = {
        "prompt_id": row.prompt_id,
        "doc_id": row.doc_id,
        "target_lang": row.target_lang,
        "jurisdiction": row.jurisdiction,
        "model": args.model,
        "sample": sample,
        "provider": provider,
        "finish_reason": finish,
        "completion": completion,
    }
    async with lock:
        out.write(json.dumps(record, ensure_ascii=False) + "\n")
        out.flush()
    return True


def load_prompts(args: argparse.Namespace) -> pd.DataFrame:
    """Prompts of one split, with each doc's jurisdiction from the docs table."""
    prompts = pd.read_parquet(args.prompts)
    if not args.empty and "messages" not in prompts.columns:
        raise SystemExit("prompts.parquet has no messages column (system + user turns)")
    prompts = prompts[prompts["split"] == args.split]
    if args.langs:
        prompts = prompts[prompts["target_lang"].isin(args.langs.split(","))]
    docs = pd.read_parquet(args.docs, columns=["doc_id", "jurisdiction"])
    merged = prompts.merge(docs, on="doc_id", how="left", validate="many_to_one")
    if merged["jurisdiction"].isna().any():
        raise SystemExit("prompts reference doc_ids absent from the docs table")
    return merged.head(args.limit) if args.limit else merged


async def run(args: argparse.Namespace) -> None:
    prompts = load_prompts(args)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = "empty" if args.empty else args.model
    done = read_done(out_path, model)
    todo = [(row, s) for row in prompts.itertuples() for s in range(args.samples) if (row.prompt_id, s) not in done]
    logger.info("%d prompts x %d samples, %d done, %d to generate", len(prompts), args.samples, len(done), len(todo))
    if args.empty:
        with out_path.open("a") as out:
            for row, sample in todo:
                record = {
                    "prompt_id": row.prompt_id,
                    "doc_id": row.doc_id,
                    "target_lang": row.target_lang,
                    "jurisdiction": row.jurisdiction,
                    "model": "empty",
                    "sample": sample,
                    "provider": None,
                    "finish_reason": "empty",
                    "completion": "",
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
        return
    semaphore, lock = asyncio.Semaphore(args.concurrency), asyncio.Lock()
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_S) as client:
        with out_path.open("a") as out:
            results = await asyncio.gather(
                *(_generate_one(client, args, row, s, semaphore, out, lock) for row, s in todo)
            )
    failed = results.count(False)
    if failed:
        raise SystemExit(f"{failed} of {len(todo)} generations failed; rerun to resume")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True, help="prompts.parquet")
    parser.add_argument("--docs", required=True, help="civic_docs.parquet (supplies jurisdiction)")
    parser.add_argument("--split", required=True, choices=["train", "val", "test"])
    parser.add_argument("--langs", default="", help="comma-separated target languages; default all")
    parser.add_argument("--out", required=True, help="generations.jsonl (appended to; completed rows are skipped)")
    parser.add_argument("--backend", choices=["vllm", "openrouter"], default="vllm")
    parser.add_argument("--base-url", help="vllm backend: OpenAI-compatible base URL, e.g. http://host:8000/v1")
    parser.add_argument("--provider", help="openrouter backend: the one provider the request is pinned to")
    parser.add_argument("--model", help="served model name (base model or a LoRA adapter name)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--samples", type=int, default=1, help="completions per prompt; above 1 needs temperature > 0")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="first N prompts only; 0 for all")
    parser.add_argument("--empty", action="store_true", help="write empty completions (prior-knowledge floor)")
    args = parser.parse_args(argv)
    if not args.empty:
        if not args.model:
            parser.error("--model is required unless --empty")
        if args.backend == "vllm" and not args.base_url:
            parser.error("--base-url is required for the vllm backend")
        if args.backend == "openrouter" and not (args.provider and os.environ.get(KEY_VARIABLE)):
            parser.error(f"the openrouter backend needs --provider and {KEY_VARIABLE}")
    if args.samples > 1 and args.temperature <= 0:
        parser.error("--samples above 1 needs --temperature > 0")
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
