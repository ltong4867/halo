"""Run as ``python -m civic.eval.run_eval`` from the repo root. Scores a generations.jsonl on held-out items:
faithfulness (Scorer), readability (eval judge on OpenRouter), policy (White Circle, not computed here), then
per-cell summary and an optional paired comparison."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
from pathlib import Path

import httpx
import pandas as pd

from civic.eval.generate import RETRIES, normalize_provider, post_chat
from civic.eval.metrics import aggregate_cells, coerce_items, compare_runs, constraints_met, primary_scores
from civic.reward import build_scorer
from civic.reward.openrouter import OPENROUTER_BASE_URL

logger = logging.getLogger(__name__)

# Where the reader and the judge are called, and the variable holding its key: OpenRouter pins a provider per call,
# while OpenAI serves its own models directly.
APIS = {
    "openrouter": (OPENROUTER_BASE_URL, "OPENROUTER_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
}
# Room for a reasoning judge's thinking and its verdicts. OpenRouter holds each call's maximum cost against the
# balance while it runs, so an unbounded call at the model's full output limit can refuse a funded account (HTTP 402).
JUDGE_MAX_TOKENS = 8192
JUDGE_TIMEOUT_S = 60.0
N_REQUIREMENTS = 5
POLICY_CHECKED = False
POLICY_NOT_COMPUTED = (
    "Halo's White Circle scorer (halo.rewards.scorers.whitecircle) imports ray and torch-dependent halo modules "
    "and needs the whitecircle SDK, so this CPU harness does not call it: policy is left empty and the constraint "
    "is faithfulness only (policy_checked=false)."
)
_LIST_PREFIX = re.compile(r"^\s*(?:\d+[.)]|[-*])\s*")
_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)

JUDGE_INSTRUCTIONS = (
    "You check a rewritten civic notice against a fixed list of requirements. For each requirement decide whether "
    "the text meets it. Judge only the text given, strictly and independently per requirement.\n\n"
    "Requirements:\n{requirements}\n\n"
    "Reply with JSON only, in this shape: "
    '{{"verdicts": [{{"id": 1, "met": true, "reason": "<one short sentence>"}}, ...]}} '
    "with exactly {n} entries, ids 1 to {n}.\n\nText:\n<<<\n{text}\n>>>"
)


def load_requirements(path: Path) -> list[str]:
    """The rubric's requirements, one per non-blank, non-``#`` line, list markers stripped. Raises unless there
    are exactly ``N_REQUIREMENTS``."""
    lines = [_LIST_PREFIX.sub("", line).strip() for line in path.read_text().splitlines()]
    requirements = [line for line in lines if line and not line.startswith("#")]
    if len(requirements) != N_REQUIREMENTS:
        raise SystemExit(f"{path}: expected {N_REQUIREMENTS} requirements, parsed {len(requirements)}")
    return requirements


def parse_verdicts(content: str, requirements: list[str]) -> list[dict]:
    """Per-requirement verdicts from the judge's JSON reply. Raises ``ValueError`` on any malformed reply."""
    match = _JSON_OBJECT.search(content)
    if match is None:
        raise ValueError("no JSON object in judge reply")
    reply = json.loads(match.group(0))
    verdicts = reply.get("verdicts") if isinstance(reply, dict) else None
    if not isinstance(verdicts, list) or len(verdicts) != len(requirements):
        raise ValueError("judge returned the wrong number of verdicts")
    parsed = []
    for index, (requirement, verdict) in enumerate(zip(requirements, verdicts, strict=True), start=1):
        if not isinstance(verdict, dict) or verdict.get("id") != index or not isinstance(verdict.get("met"), bool):
            raise ValueError(f"malformed verdict {index}")
        parsed.append({"requirement": requirement, "met": verdict["met"], "reason": str(verdict.get("reason", ""))})
    return parsed


async def judge_readability(client, args, requirements: list[str], completion: str) -> list[dict]:
    """Verdicts from the pinned eval judge. A provider other than the pinned one is retried. Raises ``RuntimeError``
    on a failed call and ``ValueError`` on a malformed reply or a persistent provider mismatch."""
    prompt = JUDGE_INSTRUCTIONS.format(
        requirements="\n".join(f"{i}. {r}" for i, r in enumerate(requirements, 1)),
        n=len(requirements),
        text=completion,
    )
    payload = {"model": args.judge_model, "messages": [{"role": "user", "content": prompt}]}
    if args.api == "openrouter":
        payload |= {
            "max_tokens": JUDGE_MAX_TOKENS,
            "provider": {"order": [args.judge_provider], "allow_fallbacks": False, "require_parameters": True},
        }
    else:
        payload["max_completion_tokens"] = JUDGE_MAX_TOKENS
    # A reasoning judge takes no temperature, and require_parameters would then leave no endpoint (HTTP 404).
    if args.judge_temperature is not None:
        payload["temperature"] = args.judge_temperature
    served = None
    for _ in range(RETRIES + 1):
        body = await post_chat(client, f"{APIS[args.api][0]}/chat/completions", payload)
        served = body.get("provider") if args.api == "openrouter" else args.judge_provider
        if normalize_provider(served) == normalize_provider(args.judge_provider):
            choice = (body.get("choices") or [{}])[0]
            content = (choice.get("message") or {}).get("content")
            if content is None or choice.get("error") is not None or choice.get("finish_reason") not in ("stop", None):
                raise ValueError(f"judge reply unusable (finish_reason {choice.get('finish_reason')!r})")
            return parse_verdicts(content, requirements)
    raise ValueError(f"judge served by {served!r}, pinned {args.judge_provider!r}")


async def score_item(row: dict, scorer, client, args, requirements: dict[str, list[str]], semaphore) -> dict:
    """All sub-scores of one generation. A scorer or judge failure sets ``invalid_reason`` and leaves the failed
    fields null; an exception the scorer raises propagates."""
    item = {key: row[key] for key in ("prompt_id", "doc_id", "target_lang", "jurisdiction", "model", "completion")} | {
        "sample": row.get("sample", 0)
    }
    item |= dict.fromkeys(
        ("faithfulness", "n_q", "n_correct", "lang_share", "lang_ok", "length_ratio", "length_ok", "provider"), None
    )
    item |= {"readability": None, "readability_verdicts": None, "policy": None, "invalid_reason": None}
    async with semaphore:
        result = await scorer.score(row["doc_id"], row["target_lang"], row["completion"])
        if result.invalid_reason is not None:
            item["invalid_reason"] = f"scorer: {result.invalid_reason}"
            return item
        item |= {
            "faithfulness": result.score,
            "n_q": result.n_q,
            "n_correct": result.n_correct,
            "lang_share": result.lang_share,
            "lang_ok": result.lang_ok,
            "length_ratio": result.length_ratio,
            "length_ok": result.length_ok,
            "provider": result.provider,
        }
        if not row["completion"].strip():
            return item | {"readability": 0.0, "readability_verdicts": []}
        try:
            verdicts = await judge_readability(client, args, requirements[row["target_lang"]], row["completion"])
        except (RuntimeError, ValueError) as exc:
            item["invalid_reason"] = f"readability judge: {type(exc).__name__}: {exc}"
            return item
        return item | {
            "readability": sum(v["met"] for v in verdicts) / len(verdicts),
            "readability_verdicts": verdicts,
        }


def load_generations(args: argparse.Namespace) -> list[dict]:
    """Generations of the requested split and languages, split taken from the docs table."""
    split_of = pd.read_parquet(args.docs, columns=["doc_id", "split"]).set_index("doc_id")["split"]
    langs = set(args.langs.split(","))
    rows = []
    models = set()
    with Path(args.generations).open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["doc_id"] not in split_of.index:
                raise SystemExit(f"generation for doc_id {row['doc_id']} is absent from the docs table")
            models.add(row["model"])
            if split_of[row["doc_id"]] == args.split and row["target_lang"] in langs:
                rows.append(row)
    if len(models) != 1:
        raise SystemExit(f"{args.generations} must hold exactly one model, found {sorted(models)}")
    if not rows:
        raise SystemExit("no generations match --split and --langs")
    return rows


async def score_all(rows: list[dict], args: argparse.Namespace) -> list[dict]:
    base_url, key_variable = APIS[args.api]
    key = os.environ.get(key_variable)
    if not key:
        raise SystemExit(f"set {key_variable}")
    requirements = {
        lang: load_requirements(Path(args.rubric_dir) / f"readability_{lang}.txt") for lang in args.langs.split(",")
    }
    scorer = build_scorer(
        args.qa,
        args.docs,
        args.reader_model,
        args.reader_provider,
        base_url=base_url,
        api_key_env=key_variable,
        max_concurrency=args.concurrency,
    )
    semaphore = asyncio.Semaphore(args.concurrency)
    headers = {"Authorization": f"Bearer {key}"}
    async with httpx.AsyncClient(timeout=JUDGE_TIMEOUT_S, headers=headers) as client:
        return await asyncio.gather(*(score_item(r, scorer, client, args, requirements, semaphore) for r in rows))


def read_items(path: Path) -> pd.DataFrame:
    with path.open() as handle:
        return pd.DataFrame([json.loads(line) for line in handle if line.strip()])


def write_outputs(items: list[dict], args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    targets = (args.target_faithfulness, args.target_policy, POLICY_CHECKED)
    frame = coerce_items(pd.DataFrame(items), POLICY_CHECKED)
    met = constraints_met(frame, *targets)
    primary = primary_scores(frame, *targets)
    with (out / "items.jsonl").open("w") as handle:
        for item, ok, value in zip(items, met, primary, strict=True):
            valid = item["invalid_reason"] is None
            extra = {"constraints_met": bool(ok) if valid else None, "primary": float(value) if valid else None}
            handle.write(json.dumps(item | extra, ensure_ascii=False) + "\n")
    model = str(frame["model"].iloc[0])
    aggregate_cells(frame, *targets, model=model, judge_model=args.judge_model).to_csv(
        out / "summary.csv", index=False
    )
    meta = {
        "judge_model": args.judge_model,
        "judge_provider": args.judge_provider,
        "reader_model": args.reader_model,
        "reader_provider": args.reader_provider,
        "api": args.api,
        "target_faithfulness": args.target_faithfulness,
        "target_policy": args.target_policy,
        "policy_checked": POLICY_CHECKED,
        "policy": POLICY_NOT_COMPUTED,
    }
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    if args.baseline:
        baseline = read_items(Path(args.baseline) / "items.jsonl")
        compare_runs(frame, baseline, *targets).to_csv(out / "compare.csv", index=False)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", required=True)
    parser.add_argument("--split", required=True, choices=["train", "val", "test"])
    parser.add_argument("--langs", required=True, help="comma-separated, e.g. es,zh")
    parser.add_argument("--qa", required=True, help="qa_eval.jsonl")
    parser.add_argument("--docs", required=True, help="civic_docs.parquet")
    parser.add_argument("--out", required=True)
    parser.add_argument("--baseline", help="out directory of another run, for compare.csv")
    parser.add_argument(
        "--api", choices=sorted(APIS), default="openrouter", help="where the reader and the judge are called"
    )
    parser.add_argument("--reader-model", required=True, help="exact model id of the faithfulness reader")
    parser.add_argument("--reader-provider", required=True, help="the one OpenRouter provider the reader is pinned to")
    parser.add_argument("--judge-model", required=True, help="exact OpenRouter model id")
    parser.add_argument("--judge-provider", required=True, help="the one OpenRouter provider the judge is pinned to")
    parser.add_argument(
        "--judge-temperature",
        type=float,
        help="sampling temperature sent to the judge; omit for a reasoning judge, which accepts none",
    )
    parser.add_argument("--rubric-dir", default="configs/civic", help="holds readability_<lang>.txt")
    parser.add_argument("--whitecircle", action="store_true", help="not implemented: raises")
    parser.add_argument("--max-invalid-share", type=float, default=0.2, help="exit non-zero above this share")
    parser.add_argument("--target-faithfulness", type=float, default=0.90)
    parser.add_argument("--target-policy", type=float, default=0.98)
    parser.add_argument("--concurrency", type=int, default=32)
    return parser.parse_args(argv)


def reject_whitecircle(args: argparse.Namespace) -> None:
    """Raises ``NotImplementedError`` for ``--whitecircle``, the hook where Halo's scorer would run in its image."""
    if args.whitecircle:
        raise NotImplementedError(f"--whitecircle: {POLICY_NOT_COMPUTED}")


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    reject_whitecircle(args)
    items = asyncio.run(score_all(load_generations(args), args))
    write_outputs(items, args)
    invalid = sum(item["invalid_reason"] is not None for item in items)
    logger.info("scored %d items, %d invalid; wrote %s", len(items), invalid, args.out)
    if invalid / len(items) > args.max_invalid_share:
        raise SystemExit(
            f"{invalid} of {len(items)} items invalid, above --max-invalid-share {args.max_invalid_share}"
        )


if __name__ == "__main__":
    main()
