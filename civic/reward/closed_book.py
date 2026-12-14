"""The closed-book filter: drops every QA pair the reader answers correctly from an empty document, so a pair the
training reward keeps measures what the rewrite carries, not what the reader already knows.

    python -m civic.reward.closed_book --qa IN.jsonl --docs civic_docs.parquet --out OUT.jsonl \\
        --reader-model <id> --reader-provider <slug>
"""

import argparse
import asyncio
import json
import logging
from pathlib import Path

import pyarrow.parquet as pq

from civic.reward.grading import grade_answers
from civic.reward.openrouter import OpenRouterClient
from civic.reward.reader import Reader
from civic.reward.scorer import load_qa

logger = logging.getLogger(__name__)

# The fewest pairs a document keeps after filtering; a document left with fewer is dropped with all its pairs.
MIN_PAIRS_PER_DOC = 5


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--qa", type=Path, required=True, help="QA JSONL (doc_id, qid, question_en, answer_en, ...)")
    parser.add_argument("--docs", type=Path, required=True, help="civic_docs.parquet; every QA doc_id must be in it")
    parser.add_argument("--out", type=Path, required=True, help="Where the kept QA rows go, unchanged")
    parser.add_argument("--reader-model", required=True, help="Exact OpenRouter model id of the training reader")
    parser.add_argument("--reader-provider", required=True, help="OpenRouter provider slug every call is pinned to")
    parser.add_argument("--max-concurrency", type=int, default=32)
    return parser.parse_args(argv)


async def _answered_closed_book(reader: Reader, qa_path: Path) -> set[tuple[str, str]]:
    """``(doc_id, qid)`` of every pair the reader gets right from an empty document; a reader failure raises."""
    qa = load_qa(qa_path)
    graded = await asyncio.gather(
        *(grade_answers(reader, pairs, "", "mdy", empty_means_not_stated=True) for pairs in qa.values())
    )
    return {
        (doc_id, detail.qid)
        for doc_id, (details, _) in zip(qa, graded, strict=True)
        for detail in details
        if detail.correct
    }


async def _run(args: argparse.Namespace) -> None:
    rows = [json.loads(line) for line in args.qa.read_text(encoding="utf-8").splitlines() if line.strip()]
    known = set(pq.read_table(args.docs, columns=["doc_id"])["doc_id"].to_pylist())
    unknown = sorted({row["doc_id"] for row in rows} - known)
    if unknown:
        raise ValueError(f"{len(unknown)} QA doc_id(s) are not in {args.docs}, e.g. {unknown[:3]}")
    client = OpenRouterClient(args.reader_model, args.reader_provider, max_concurrency=args.max_concurrency)
    try:
        answered = await _answered_closed_book(Reader(client), args.qa)
    finally:
        await client.aclose()
    unanswered = [row for row in rows if (row["doc_id"], row["qid"]) not in answered]
    per_doc: dict[str, int] = dict.fromkeys((row["doc_id"] for row in rows), 0)
    for row in unanswered:
        per_doc[row["doc_id"]] += 1
    short = sum(1 for count in per_doc.values() if count < MIN_PAIRS_PER_DOC)
    kept = [row for row in unanswered if per_doc[row["doc_id"]] >= MIN_PAIRS_PER_DOC]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept), encoding="utf-8")
    logger.info(
        "closed-book floor %.3f: dropped %d of %d pairs; kept %d in %s; dropped %d of %d docs left under %d pairs",
        len(answered) / len(rows),
        len(answered),
        len(rows),
        len(kept),
        args.out,
        short,
        len(per_doc),
        MIN_PAIRS_PER_DOC,
    )


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    asyncio.run(_run(_parse_args(argv)))


if __name__ == "__main__":
    main()
