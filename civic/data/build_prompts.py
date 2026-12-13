"""prompts.parquet: one row per (doc, target language) holding the chat messages the policy is sampled on."""

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_PATH = Path(__file__).parent / "prompt.txt"
LANGUAGE_NAMES = {"es": "Spanish (usted register)", "zh": "Simplified Chinese", "hi": "Hindi"}


def build_user_message(target_lang: str, title: str, text_en: str) -> str:
    return (
        f"Target language: {LANGUAGE_NAMES[target_lang]}\n\n"
        f"Rewrite this page in plain language.\n\nTitle: {title}\n\nPage text:\n{text_en}"
    )


def build_prompts(docs: pd.DataFrame, langs: list[str], system_prompt: str) -> pd.DataFrame:
    """Returns one row per doc and language.

    `prompt` is the user text alone and `messages` the system plus user turns. Raises on an unknown language
    or a prompt_id collision.
    """
    unknown = [lang for lang in langs if lang not in LANGUAGE_NAMES]
    if unknown:
        raise ValueError(f"unsupported language {unknown}; supported: {sorted(LANGUAGE_NAMES)}")
    rows = []
    for doc in docs.to_dict("records"):
        for lang in langs:
            user = build_user_message(lang, doc["title"], doc["text_en"])
            rows.append(
                {
                    "prompt_id": f"{doc['doc_id'][:12]}-{lang}",
                    "doc_id": doc["doc_id"],
                    "target_lang": lang,
                    "split": doc["split"],
                    "prompt": user,
                    "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user}],
                }
            )
    prompts = pd.DataFrame(rows, columns=["prompt_id", "doc_id", "target_lang", "split", "prompt", "messages"])
    if prompts["prompt_id"].duplicated().any():
        raise ValueError("prompt_id collision: two doc_ids share a 12-character prefix")
    return prompts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True, help="civic_docs.parquet")
    parser.add_argument("--qa", type=Path, help="qa.jsonl; keep only docs that have QA pairs")
    parser.add_argument("--out", type=Path, help="default: prompts.parquet beside --docs")
    parser.add_argument("--langs", default="es,zh", help="comma-separated target languages")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    docs = pd.read_parquet(args.docs)
    if args.qa:
        with args.qa.open() as handle:
            with_qa = {json.loads(line)["doc_id"] for line in handle if line.strip()}
        docs = docs[docs["doc_id"].isin(with_qa)]
    prompts = build_prompts(docs, args.langs.split(","), SYSTEM_PROMPT_PATH.read_text().strip())
    out = args.out or args.docs.with_name("prompts.parquet")
    prompts.to_parquet(out, index=False)
    logger.info("wrote %d prompts from %d docs to %s", len(prompts), len(docs), out)


if __name__ == "__main__":
    main()
