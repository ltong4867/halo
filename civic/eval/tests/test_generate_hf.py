"""CPU-only offline tests for ``civic.eval.generate_hf`` using a tiny config-built Llama model."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from tokenizers import Tokenizer  # noqa: E402
from tokenizers.models import WordLevel  # noqa: E402
from tokenizers.pre_tokenizers import Whitespace  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast  # noqa: E402

from civic.eval.generate_hf import parse_args, resolve_model_name, run  # noqa: E402

EXPECTED_KEYS = {
    "prompt_id",
    "doc_id",
    "target_lang",
    "jurisdiction",
    "model",
    "sample",
    "provider",
    "finish_reason",
    "completion",
}
CHAT_TEMPLATE_PATH = Path(__file__).resolve().parents[3] / "jinja-templates/gemma4/gemma4-chat.jinja"


def _build_tiny_model_and_tokenizer(seed: int = 7) -> tuple[LlamaForCausalLM, PreTrainedTokenizerFast]:
    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
        "civic": 4,
        "notice": 5,
        "benefits": 6,
        "apply": 7,
        "today": 8,
        "office": 9,
        "form": 10,
        "deadline": 11,
    }
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    model = LlamaForCausalLM(config).eval()
    return model, tokenizer


def _write_eval_inputs(tmp_path: Path) -> tuple[Path, Path]:
    docs_path = tmp_path / "civic_docs.parquet"
    prompts_path = tmp_path / "prompts_eval.parquet"
    pd.DataFrame(
        [
            {"doc_id": "d1", "jurisdiction": "US"},
            {"doc_id": "d2", "jurisdiction": "UK"},
            {"doc_id": "d3", "jurisdiction": "CA"},
        ]
    ).to_parquet(docs_path, index=False)
    pd.DataFrame(
        [
            {
                "prompt_id": "p1",
                "doc_id": "d1",
                "split": "test",
                "target_lang": "es",
                "messages": [
                    {"role": "system", "content": "civic"},
                    {"role": "user", "content": "notice"},
                ],
            },
            {
                "prompt_id": "p2",
                "doc_id": "d2",
                "split": "test",
                "target_lang": "zh",
                "messages": [
                    {"role": "system", "content": "civic notice"},
                    {"role": "user", "content": "benefits apply today office form deadline"},
                ],
            },
            {
                "prompt_id": "p3",
                "doc_id": "d3",
                "split": "val",
                "target_lang": "es",
                "messages": [
                    {"role": "system", "content": "civic"},
                    {"role": "user", "content": "apply"},
                ],
            },
        ]
    ).to_parquet(prompts_path, index=False)
    return prompts_path, docs_path


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _base_argv(prompts_path: Path, docs_path: Path, out_path: Path, *extra: str) -> list[str]:
    return [
        "--prompts",
        str(prompts_path),
        "--docs",
        str(docs_path),
        "--split",
        "test",
        "--out",
        str(out_path),
        "--chat-template",
        str(CHAT_TEMPLATE_PATH),
        "--batch-size",
        "2",
        "--max-new-tokens",
        "6",
        *extra,
    ]


def test_output_schema_and_values(tmp_path: Path) -> None:
    prompts_path, docs_path = _write_eval_inputs(tmp_path)
    out_path = tmp_path / "gen.jsonl"
    model, tokenizer = _build_tiny_model_and_tokenizer()

    args = parse_args(_base_argv(prompts_path, docs_path, out_path, "--model-name", "tiny-arm"))
    run(args, model=model, tokenizer=tokenizer)

    rows = _read_jsonl(out_path)
    assert len(rows) == 2
    assert {row["prompt_id"] for row in rows} == {"p1", "p2"}
    for row in rows:
        assert set(row.keys()) == EXPECTED_KEYS
        assert row["model"] == "tiny-arm"
        assert row["sample"] == 0
        assert row["provider"] == "transformers"
        assert row["finish_reason"] in {"stop", "length"}
        assert isinstance(row["completion"], str)
    by_id = {row["prompt_id"]: row for row in rows}
    assert by_id["p1"]["jurisdiction"] == "US"
    assert by_id["p1"]["target_lang"] == "es"
    assert by_id["p2"]["jurisdiction"] == "UK"
    assert by_id["p2"]["target_lang"] == "zh"


def test_resume_skips_done_keys_for_same_model_only(tmp_path: Path) -> None:
    prompts_path, docs_path = _write_eval_inputs(tmp_path)
    out_path = tmp_path / "gen.jsonl"
    model, tokenizer = _build_tiny_model_and_tokenizer()

    preexisting = [
        {
            "prompt_id": "p1",
            "doc_id": "d1",
            "target_lang": "es",
            "jurisdiction": "US",
            "model": "base",
            "sample": 0,
            "provider": "transformers",
            "finish_reason": "stop",
            "completion": "kept-from-previous-run",
        },
        {
            "prompt_id": "p2",
            "doc_id": "d2",
            "target_lang": "zh",
            "jurisdiction": "UK",
            "model": "other-model",
            "sample": 0,
            "provider": "transformers",
            "finish_reason": "stop",
            "completion": "other-model-output",
        },
    ]
    out_path.write_text("".join(json.dumps(r) + "\n" for r in preexisting), encoding="utf-8")

    args = parse_args(_base_argv(prompts_path, docs_path, out_path))
    run(args, model=model, tokenizer=tokenizer)

    rows = _read_jsonl(out_path)
    base_rows = [row for row in rows if row["model"] == "base"]
    assert len(base_rows) == 2
    by_id = {row["prompt_id"]: row for row in base_rows}
    assert by_id["p1"]["completion"] == "kept-from-previous-run"
    assert by_id["p2"]["doc_id"] == "d2"
    assert len([row for row in rows if row["model"] == "other-model"]) == 1

    # Running a second time with everything done must append zero rows.
    run(args, model=model, tokenizer=tokenizer)
    assert len(_read_jsonl(out_path)) == 3


def test_same_seed_reproduces_sampled_completions(tmp_path: Path) -> None:
    prompts_path, docs_path = _write_eval_inputs(tmp_path)
    model, tokenizer = _build_tiny_model_and_tokenizer()

    out_a = tmp_path / "run_a.jsonl"
    out_b = tmp_path / "run_b.jsonl"
    out_c = tmp_path / "run_c.jsonl"

    common = ("--samples", "2", "--temperature", "1.0", "--batch-size", "2")
    run(
        parse_args(_base_argv(prompts_path, docs_path, out_a, *common, "--seed", "123")),
        model=model,
        tokenizer=tokenizer,
    )
    run(
        parse_args(_base_argv(prompts_path, docs_path, out_b, *common, "--seed", "123")),
        model=model,
        tokenizer=tokenizer,
    )
    run(
        parse_args(_base_argv(prompts_path, docs_path, out_c, *common, "--seed", "999")),
        model=model,
        tokenizer=tokenizer,
    )

    rows_a = _read_jsonl(out_a)
    rows_b = _read_jsonl(out_b)
    rows_c = _read_jsonl(out_c)
    assert len(rows_a) == 4
    assert {(r["prompt_id"], r["sample"]) for r in rows_a} == {(p, s) for p in ("p1", "p2") for s in (0, 1)}
    assert rows_a == rows_b
    assert [r["completion"] for r in rows_a] != [r["completion"] for r in rows_c]


def test_left_padding_matches_unbatched_greedy(tmp_path: Path) -> None:
    prompts_path, docs_path = _write_eval_inputs(tmp_path)
    model, tokenizer = _build_tiny_model_and_tokenizer()

    out_bs1 = tmp_path / "bs1.jsonl"
    out_bs2 = tmp_path / "bs2.jsonl"
    run(
        parse_args(_base_argv(prompts_path, docs_path, out_bs1, "--batch-size", "1", "--temperature", "0.0")),
        model=model,
        tokenizer=tokenizer,
    )
    run(
        parse_args(_base_argv(prompts_path, docs_path, out_bs2, "--batch-size", "2", "--temperature", "0.0")),
        model=model,
        tokenizer=tokenizer,
    )

    by_id_bs1 = {r["prompt_id"]: r["completion"] for r in _read_jsonl(out_bs1)}
    by_id_bs2 = {r["prompt_id"]: r["completion"] for r in _read_jsonl(out_bs2)}
    assert by_id_bs1 == by_id_bs2


def test_resume_after_first_batch_matches_uninterrupted_seed(tmp_path: Path) -> None:
    prompts_path, docs_path = _write_eval_inputs(tmp_path)
    model, tokenizer = _build_tiny_model_and_tokenizer()

    out_full = tmp_path / "full.jsonl"
    out_resumed = tmp_path / "resumed.jsonl"
    common = ("--samples", "2", "--temperature", "1.0", "--batch-size", "2", "--seed", "123")

    run(
        parse_args(_base_argv(prompts_path, docs_path, out_full, *common)),
        model=model,
        tokenizer=tokenizer,
    )
    full_lines = out_full.read_text(encoding="utf-8").splitlines(keepends=True)
    assert len(full_lines) == 4
    out_resumed.write_text("".join(full_lines[:2]), encoding="utf-8")

    run(
        parse_args(_base_argv(prompts_path, docs_path, out_resumed, *common)),
        model=model,
        tokenizer=tokenizer,
    )
    assert _read_jsonl(out_resumed) == _read_jsonl(out_full)


def test_multiple_samples_with_zero_temperature_raises(tmp_path: Path) -> None:
    prompts_path, docs_path = _write_eval_inputs(tmp_path)
    out_path = tmp_path / "gen.jsonl"
    with pytest.raises(SystemExit):
        parse_args(_base_argv(prompts_path, docs_path, out_path, "--samples", "2", "--temperature", "0.0"))

    args = parse_args(_base_argv(prompts_path, docs_path, out_path, "--samples", "2", "--temperature", "0.7"))
    args.temperature = 0.0
    model, tokenizer = _build_tiny_model_and_tokenizer()
    with pytest.raises(ValueError, match="temperature"):
        run(args, model=model, tokenizer=tokenizer)


def test_length_finish_reason_written_and_warned(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    prompts_path, docs_path = _write_eval_inputs(tmp_path)
    out_path = tmp_path / "gen.jsonl"
    model, tokenizer = _build_tiny_model_and_tokenizer()

    def _suppress_eos(_module, _inputs, logits):
        logits = logits.clone()
        logits[..., tokenizer.eos_token_id] = -1e9
        return logits

    hook = model.lm_head.register_forward_hook(_suppress_eos)
    try:
        args = parse_args(_base_argv(prompts_path, docs_path, out_path, "--max-new-tokens", "3"))
        with caplog.at_level(logging.WARNING, logger="civic.eval.generate_hf"):
            run(args, model=model, tokenizer=tokenizer)
    finally:
        hook.remove()

    rows = _read_jsonl(out_path)
    assert len(rows) == 2
    assert all(row["finish_reason"] == "length" for row in rows)
    assert any("finish_reason='length'" in rec.message and "2 of 2" in rec.message for rec in caplog.records)


def test_stop_finish_reason_on_eos(tmp_path: Path) -> None:
    prompts_path, docs_path = _write_eval_inputs(tmp_path)
    out_path = tmp_path / "gen.jsonl"
    model, tokenizer = _build_tiny_model_and_tokenizer()

    def _force_eos(_module, _inputs, logits):
        logits = logits.clone()
        logits[..., tokenizer.eos_token_id] = 1e9
        return logits

    hook = model.lm_head.register_forward_hook(_force_eos)
    try:
        args = parse_args(_base_argv(prompts_path, docs_path, out_path, "--max-new-tokens", "5"))
        run(args, model=model, tokenizer=tokenizer)
    finally:
        hook.remove()

    rows = _read_jsonl(out_path)
    assert len(rows) == 2
    assert all(row["finish_reason"] == "stop" for row in rows)
    assert all(row["completion"] == "" for row in rows)


def test_resolve_model_name_defaults() -> None:
    assert resolve_model_name(None, None) == "base"
    assert resolve_model_name(None, "org/civic-grpo-s0") == "civic-grpo-s0"
    assert resolve_model_name(None, "/workspace/outputs/arm/checkpoint-100/") == "checkpoint-100"
    assert resolve_model_name("custom", "org/civic-grpo-s0") == "custom"
