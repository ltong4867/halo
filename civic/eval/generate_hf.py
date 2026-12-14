"""Run as ``python -m civic.eval.generate_hf`` from the repo root. Generates rewrites for one split of
prompts.parquet with a local Hugging Face transformers model (plus an optional PEFT LoRA adapter) into
generations.jsonl, matching ``civic.eval.generate``'s schema and resume semantics."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

from civic.eval.generate import MAX_TOKENS, load_prompts, read_done

logger = logging.getLogger(__name__)

DEFAULT_BASE_MODEL = "google/gemma-4-26B-A4B-it"
DEFAULT_CHAT_TEMPLATE = "jinja-templates/gemma4/gemma4-chat.jinja"
PROVIDER = "transformers"


def resolve_model_name(model_name: str | None, adapter: str | None) -> str:
    """The ``model`` field written to output rows: explicit name, else adapter's last path component, else ``base``."""
    if model_name:
        return model_name
    if adapter:
        name = Path(adapter.rstrip("/")).name
        if not name:
            raise ValueError(f"cannot derive --model-name from --adapter {adapter!r}")
        return name
    return "base"


def _configure_tokenizer(tokenizer: Any) -> Any:
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def load_model(base_model: str, adapter: str | None = None) -> tuple[Any, Any]:
    """Loads the base multimodal/causal model in bfloat16 on CUDA with an optional unmerged PEFT LoRA adapter, and
    returns ``(model, tokenizer)`` with left padding configured."""
    model = AutoModelForImageTextToText.from_pretrained(base_model, dtype=torch.bfloat16, device_map="cuda")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    tokenizer = _configure_tokenizer(AutoTokenizer.from_pretrained(base_model))
    return model, tokenizer


def _stop_token_ids(model: Any, tokenizer: Any) -> set[int]:
    ids: set[int] = set()
    gen_config = getattr(model, "generation_config", None)
    for value in (getattr(gen_config, "eos_token_id", None), getattr(tokenizer, "eos_token_id", None)):
        if isinstance(value, int):
            ids.add(value)
        elif value is not None:
            ids.update(int(token_id) for token_id in value)
    return ids


def _render_prompt(tokenizer: Any, messages: list[dict], chat_template: str | None) -> str:
    kwargs: dict[str, Any] = {
        "add_generation_prompt": True,
        "tokenize": False,
        "enable_thinking": False,
    }
    if chat_template is not None:
        kwargs["chat_template"] = chat_template
    return tokenizer.apply_chat_template([dict(m) for m in messages], **kwargs)


def _generate_batch(
    model: Any,
    tokenizer: Any,
    rendered_prompts: list[str],
    *,
    max_new_tokens: int,
    temperature: float,
    seed: int,
    stop_ids: set[int],
) -> list[tuple[str, str]]:
    """Generates one left-padded batch and returns ``(completion, finish_reason)`` per prompt."""
    encoded = tokenizer(rendered_prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    device = next(model.parameters()).device
    inputs = {key: tensor.to(device) for key, tensor in encoded.items()}
    input_len = inputs["input_ids"].shape[1]

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if temperature > 0.0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature
    else:
        gen_kwargs["do_sample"] = False

    torch.manual_seed(seed)
    with torch.inference_mode():
        outputs = model.generate(**inputs, **gen_kwargs)

    results: list[tuple[str, str]] = []
    for seq in outputs:
        new_ids = seq[input_len:].tolist()
        stop_pos = next((idx for idx, token_id in enumerate(new_ids) if token_id in stop_ids), None)
        if stop_pos is not None:
            finish_reason = "stop"
            decode_ids = new_ids[:stop_pos]
        elif len(new_ids) >= max_new_tokens:
            finish_reason = "length"
            decode_ids = new_ids
        else:
            finish_reason = "stop"
            decode_ids = new_ids
        completion = tokenizer.decode(decode_ids, skip_special_tokens=True).strip()
        results.append((completion, finish_reason))
    return results


def validate_args(args: argparse.Namespace) -> None:
    """Validates sampling, batch and token arguments; raises ``ValueError`` on invalid combinations."""
    if args.samples < 1:
        raise ValueError("--samples must be at least 1")
    if args.temperature < 0.0:
        raise ValueError("--temperature must be non-negative")
    if args.samples > 1 and args.temperature <= 0.0:
        raise ValueError("--samples above 1 needs --temperature > 0")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be at least 1")


def run(
    args: argparse.Namespace,
    *,
    model: Any = None,
    tokenizer: Any = None,
) -> None:
    """Generates completions for all undone ``(prompt_id, sample)`` pairs and appends them to ``args.out``.
    Accepts an injected ``model`` and ``tokenizer`` so tests can run on CPU without downloading weights."""
    validate_args(args)
    prompt_args = argparse.Namespace(
        prompts=args.prompts,
        docs=args.docs,
        split=args.split,
        langs=args.langs,
        limit=args.limit,
        empty=False,
    )
    prompts = load_prompts(prompt_args)
    model_name = resolve_model_name(args.model_name, args.adapter)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = read_done(out_path, model_name)

    chat_template = Path(args.chat_template).read_text(encoding="utf-8") if args.chat_template else None

    if model is None or tokenizer is None:
        if model is not None or tokenizer is not None:
            raise ValueError("pass both model and tokenizer, or neither")
        model, tokenizer = load_model(args.base_model, args.adapter)
    else:
        tokenizer = _configure_tokenizer(tokenizer)
        model.eval()

    rendered_by_row: list[tuple[Any, str, int]] = []
    for row in prompts.itertuples():
        text = _render_prompt(tokenizer, list(row.messages), chat_template)
        length = len(tokenizer.encode(text, add_special_tokens=False))
        rendered_by_row.append((row, text, length))

    all_items = [
        (row, sample, text, length) for row, text, length in rendered_by_row for sample in range(args.samples)
    ]
    all_items.sort(key=lambda item: item[3])

    todo_count = sum(1 for row, sample, _, _ in all_items if (row.prompt_id, sample) not in done)
    logger.info(
        "%d prompts x %d samples, %d done, %d to generate",
        len(prompts),
        args.samples,
        len(done),
        todo_count,
    )
    if todo_count == 0:
        return

    stop_ids = _stop_token_ids(model, tokenizer)
    length_hits = 0
    generated = 0
    batch_size = args.batch_size

    with out_path.open("a", encoding="utf-8") as out:
        for batch_index, start in enumerate(range(0, len(all_items), batch_size)):
            batch = [
                item for item in all_items[start : start + batch_size] if (item[0].prompt_id, item[1]) not in done
            ]
            if not batch:
                continue
            outputs = _generate_batch(
                model,
                tokenizer,
                [item[2] for item in batch],
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                seed=args.seed + batch_index,
                stop_ids=stop_ids,
            )
            lines: list[str] = []
            for (row, sample, _, _), (completion, finish_reason) in zip(batch, outputs, strict=True):
                if finish_reason == "length":
                    length_hits += 1
                generated += 1
                record = {
                    "prompt_id": row.prompt_id,
                    "doc_id": row.doc_id,
                    "target_lang": row.target_lang,
                    "jurisdiction": row.jurisdiction,
                    "model": model_name,
                    "sample": sample,
                    "provider": PROVIDER,
                    "finish_reason": finish_reason,
                    "completion": completion,
                }
                lines.append(json.dumps(record, ensure_ascii=False) + "\n")
            out.write("".join(lines))
            out.flush()

    if length_hits:
        logger.warning(
            "%d of %d generations hit --max-new-tokens=%d (finish_reason='length')",
            length_hits,
            generated,
            args.max_new_tokens,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True, help="prompts.parquet")
    parser.add_argument("--docs", required=True, help="civic_docs.parquet (supplies jurisdiction)")
    parser.add_argument("--split", required=True, choices=["train", "val", "test"])
    parser.add_argument("--langs", default="", help="comma-separated target languages; default all")
    parser.add_argument("--out", required=True, help="generations.jsonl (appended to; completed rows are skipped)")
    parser.add_argument("--limit", type=int, default=0, help="first N prompts only; 0 for all")
    parser.add_argument("--samples", type=int, default=1, help="completions per prompt; above 1 needs temperature > 0")
    parser.add_argument("--temperature", type=float, default=0.0, help="0.0 for greedy; >0 for sampling")
    parser.add_argument("--seed", type=int, default=0, help="base seed; each batch seeds with seed + batch_index")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="base Hugging Face model id or local path")
    parser.add_argument("--adapter", default=None, help="optional PEFT LoRA adapter dir or HF repo id")
    parser.add_argument(
        "--model-name",
        default=None,
        help="model field in output rows; default 'base' without --adapter, else adapter's last path component",
    )
    parser.add_argument(
        "--chat-template",
        default=DEFAULT_CHAT_TEMPLATE,
        help="Jinja chat template file passed to apply_chat_template",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_TOKENS)
    args = parser.parse_args(argv)
    try:
        validate_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    run(parse_args())


if __name__ == "__main__":
    main()
