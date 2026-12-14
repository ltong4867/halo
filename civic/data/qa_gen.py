"""Teacher QA extraction: civic_docs.parquet -> qa.jsonl (train prompt) or qa_eval.jsonl (eval prompt).

Calls one pinned OpenRouter provider per request, filters pairs in code and appends one line per kept pair.
Closed-book filtering is a separate step (`python -m civic.reward.closed_book`).
"""

import argparse
import asyncio
import json
import logging
import os
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import pandas as pd

logger = logging.getLogger(__name__)

PROMPT_DIR = Path(__file__).parent / "qa_prompts"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
ANSWER_TYPES = ("date", "amount", "deadline", "condition", "contact", "other")
MAX_PAIRS_PER_DOC = 10
MIN_PAIRS_PER_DOC = 5
RETRIES = 6
RATE_LIMIT_BACKOFF_S = 10.0
MAX_BACKOFF_S = 120.0
REQUEST_TIMEOUT_S = 120.0
VARIANTS = {
    "train": ("train_extract.txt", ("train", "val", "test"), "qa.jsonl"),
    "eval": ("eval_extract.txt", ("val", "test"), "qa_eval.jsonl"),
}


class ProviderMismatchError(Exception):
    """The response names a provider other than the pinned one."""


@dataclass
class Config:
    teacher_model: str
    provider: str
    api_key: str
    system_prompt: str
    concurrency: int = 16
    retry_base_s: float = 2.0
    url: str = OPENROUTER_URL


@dataclass
class Stats:
    docs_in: int = 0
    docs_skipped_resume: int = 0
    docs_kept: int = 0
    docs_dropped: int = 0
    docs_failed: int = 0
    pairs_raw: int = 0
    pairs_evidence_fail: int = 0
    pairs_malformed: int = 0
    pairs_answer_fail: int = 0
    pairs_kept: int = 0
    cost: float = 0.0
    cost_seen: bool = False
    failures: list[str] = field(default_factory=list)


def normalize_ws(text: str) -> str:
    return " ".join(text.split())


def normalize_provider(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def answer_in_evidence(answer_type: str, answer: str, evidence: str) -> bool:
    """For date, amount and deadline the answer's digits must appear in the evidence's digits; contact needs the string.

    An answer with no digits falls back to the case-insensitive string. Other types are not checked.
    """
    if answer_type == "contact":
        return answer.casefold() in evidence.casefold()
    if answer_type in ("date", "amount", "deadline"):
        digits = re.sub(r"\D", "", answer)
        if digits:
            return digits in re.sub(r"\D", "", evidence)
        return answer.casefold() in evidence.casefold()
    return True


def filter_pairs(doc_id: str, text_en: str, raw_pairs: list, stats: Stats) -> list[dict]:
    """Keeps pairs whose evidence is a whitespace-normalized substring of the text; drops duplicates, caps at ten.

    Also drops typed answers absent from their evidence (`answer_in_evidence`). Returns [] when fewer than
    MIN_PAIRS_PER_DOC survive. Counts malformed items, evidence failures and answer failures in `stats`.
    """
    source = normalize_ws(text_en)
    kept: list[dict] = []
    seen_questions: set[str] = set()
    seen_facts: set[tuple[str, str]] = set()
    for item in raw_pairs:
        fields = [item.get(k) for k in ("question_en", "answer_en", "evidence")] if isinstance(item, dict) else []
        if not fields or not all(isinstance(v, str) and v.strip() for v in fields):
            stats.pairs_malformed += 1
            continue
        question, answer, evidence = (normalize_ws(v) for v in fields)
        stats.pairs_raw += 1
        if evidence not in source:
            stats.pairs_evidence_fail += 1
            continue
        answer_type = item.get("answer_type")
        if not answer_in_evidence(answer_type, answer, evidence):
            stats.pairs_answer_fail += 1
            continue
        fact = (answer.casefold(), evidence)
        if question.casefold() in seen_questions or fact in seen_facts:
            continue
        seen_questions.add(question.casefold())
        seen_facts.add(fact)
        kept.append(
            {
                "question_en": question,
                "answer_en": answer,
                "answer_type": answer_type if answer_type in ANSWER_TYPES else "other",
                "evidence": evidence,
            }
        )
    kept = kept[:MAX_PAIRS_PER_DOC]
    if len(kept) < MIN_PAIRS_PER_DOC:
        return []
    return [{"doc_id": doc_id, "qid": f"{doc_id[:10]}-{i}", **pair} for i, pair in enumerate(kept)]


def build_request(config: Config, title: str, text_en: str) -> dict:
    return {
        "model": config.teacher_model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": config.system_prompt},
            {"role": "user", "content": f"Title: {title}\n\nPage text:\n{text_en}"},
        ],
        # JSON mode is asked for, not required: OpenRouter's Anthropic endpoint lacks it, and requiring every
        # parameter there leaves no endpoint (404). The system prompt asks for JSON and filter_pairs checks it.
        "response_format": {"type": "json_object"},
        "provider": {"order": [config.provider], "allow_fallbacks": False},
    }


def check_provider(config: Config, body: dict) -> None:
    returned = body.get("provider")
    if not isinstance(returned, str) or normalize_provider(returned) != normalize_provider(config.provider):
        raise ProviderMismatchError(f"pinned {config.provider!r}, served by {returned!r}")


def parse_response(config: Config, body: dict) -> tuple[list, float | None]:
    """Returns (raw pairs, cost or None). Raises ProviderMismatchError or ValueError on a bad response."""
    check_provider(config, body)
    choice = body["choices"][0]
    content = choice["message"]["content"]
    if not isinstance(content, str):
        raise ValueError(f"no message content (finish_reason {choice.get('finish_reason')!r})")
    pairs = json.loads(content)["pairs"]
    if not isinstance(pairs, list):
        raise ValueError("'pairs' is not a list")
    cost = (body.get("usage") or {}).get("cost")
    return pairs, float(cost) if cost is not None else None


async def request_pairs(client: httpx.AsyncClient, config: Config, doc: dict) -> tuple[list, float | None]:
    """Calls the teacher with up to RETRIES jittered retries; raises the last error when all attempts fail."""
    return await post_with_retries(client, config, build_request(config, doc["title"], doc["text_en"]), doc["doc_id"])


async def post_with_retries(client: httpx.AsyncClient, config: Config, payload: dict, label: str):
    headers = {"Authorization": f"Bearer {config.api_key}"}
    last: Exception | None = None
    for attempt in range(RETRIES + 1):
        if attempt:
            rate_limited = isinstance(last, httpx.HTTPStatusError) and last.response.status_code == 429
            base = RATE_LIMIT_BACKOFF_S if rate_limited else config.retry_base_s
            await asyncio.sleep(min(base * 2 ** (attempt - 1), MAX_BACKOFF_S) * random.uniform(0.5, 1.5))
        try:
            response = await client.post(config.url, json=payload, headers=headers)
            response.raise_for_status()
            return parse_response(config, response.json())
        except (httpx.HTTPError, ProviderMismatchError, ValueError, KeyError, IndexError, TypeError) as err:
            last = err
            logger.warning("%s attempt %d failed: %s", label[:10], attempt + 1, type(err).__name__)
    raise last


async def preflight(client: httpx.AsyncClient, config: Config) -> None:
    """One cheap call that must be served by the pinned provider; raises otherwise, before any batch spend."""
    # No max_tokens: the teacher's mandatory reasoning would spend a small budget and leave no content.
    payload = build_request(config, "preflight", 'Reply with the JSON object {"pairs": []}.')
    await post_with_retries(client, config, payload, "preflight")


def read_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open() as handle:
        return {json.loads(line)["doc_id"] for line in handle if line.strip()}


async def generate(
    docs: pd.DataFrame, config: Config, out_path: Path, transport=None, run_preflight: bool = False
) -> Stats:
    """Extracts QA for every doc not already processed and appends kept pairs to `out_path`.

    Docs that end with too few pairs are recorded in `<out_path>.dropped` so a resume skips them too;
    docs whose calls all failed are in neither file and are retried on the next run.
    """
    stats = Stats(docs_in=len(docs))
    dropped_path = out_path.with_name(out_path.name + ".dropped")
    done = read_ids(out_path) | (set(dropped_path.read_text().split()) if dropped_path.exists() else set())
    todo = [row for row in docs.to_dict("records") if row["doc_id"] not in done]
    stats.docs_skipped_resume = len(docs) - len(todo)
    semaphore = asyncio.Semaphore(config.concurrency)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_S, transport=transport) as client:
        if run_preflight and todo:
            await preflight(client, config)
        with out_path.open("a") as out, dropped_path.open("a") as dropped:

            async def process(doc: dict) -> None:
                async with semaphore:
                    try:
                        raw, cost = await request_pairs(client, config, doc)
                    except Exception as err:  # noqa: BLE001 - one doc's failure must not stop the run
                        stats.docs_failed += 1
                        stats.failures.append(doc["doc_id"])
                        logger.error("skipping doc %s: %s", doc["doc_id"], err)
                        return
                if cost is not None:
                    stats.cost += cost
                    stats.cost_seen = True
                rows = filter_pairs(doc["doc_id"], doc["text_en"], raw, stats)
                if rows:
                    out.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
                    out.flush()
                    stats.docs_kept += 1
                    stats.pairs_kept += len(rows)
                else:
                    dropped.write(doc["doc_id"] + "\n")
                    dropped.flush()
                    stats.docs_dropped += 1
                finished = stats.docs_kept + stats.docs_dropped + stats.docs_failed
                if finished % 25 == 0:
                    logger.info("progress %d/%d docs, %d pairs", finished, len(todo), stats.pairs_kept)

            await asyncio.gather(*(process(doc) for doc in todo))
    return stats


def format_stats(stats: Stats) -> str:
    fail_rate = stats.pairs_evidence_fail / stats.pairs_raw if stats.pairs_raw else 0.0
    cost = f"{stats.cost:.4f}" if stats.cost_seen else "n/a"
    return (
        f"docs_in={stats.docs_in} resumed={stats.docs_skipped_resume} docs_kept={stats.docs_kept} "
        f"docs_dropped={stats.docs_dropped} docs_failed={stats.docs_failed} pairs_kept={stats.pairs_kept} "
        f"malformed={stats.pairs_malformed} answer_not_in_evidence={stats.pairs_answer_fail} "
        f"evidence_fail_rate={fail_rate:.3f} ({stats.pairs_evidence_fail}/{stats.pairs_raw}) cost_usd={cost}"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True, help="civic_docs.parquet")
    parser.add_argument("--out", type=Path, help="default: qa.jsonl or qa_eval.jsonl beside --docs")
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="train")
    parser.add_argument("--teacher-model", required=True, help="exact OpenRouter model id")
    parser.add_argument("--provider", required=True, help="the one OpenRouter provider to pin")
    parser.add_argument("--concurrency", type=int, default=16)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is not set")
    prompt_file, splits, default_out = VARIANTS[args.variant]
    docs = pd.read_parquet(args.docs)
    docs = docs[docs["split"].isin(splits)]
    config = Config(
        teacher_model=args.teacher_model,
        provider=args.provider,
        api_key=api_key,
        system_prompt=(PROMPT_DIR / prompt_file).read_text().strip(),
        concurrency=args.concurrency,
    )
    out_path = args.out or args.docs.with_name(default_out)
    try:
        stats = asyncio.run(generate(docs, config, out_path, run_preflight=True))
    except ProviderMismatchError as err:
        raise SystemExit(f"preflight failed, nothing was run: {err}") from err
    logger.info("done: %s", format_stats(stats))
    if stats.docs_failed:
        raise SystemExit(f"{stats.docs_failed} docs failed after retries; rerun to resume them")


if __name__ == "__main__":
    main()
