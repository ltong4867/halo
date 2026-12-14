"""The faithfulness scorer over a scripted OpenRouter: score arithmetic, the gates that score 0 without a call, the
provider pin, and the failures that leave a rewrite unscored (invalid) rather than scored 0."""

import asyncio
import json

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from civic.reward import closed_book
from civic.reward.grading import QAPair
from civic.reward.openrouter import OpenRouterClient, ScorerCallError
from civic.reward.reader import Reader
from civic.reward.scorer import Scorer, load_qa, load_source_chars
from civic.tests.fake_openrouter import FakeOpenRouter, chat_response

PAIRS = (
    QAPair("doc1", "q1", "When is the application deadline?", "January 15, 2026", "deadline"),
    QAPair("doc1", "q2", "How much is the fee?", "$1,200", "amount"),
    QAPair("doc1", "q3", "Who can apply?", "Howard County residents aged 65 or older", "condition"),
    QAPair("doc1", "q4", "What number should residents call?", "410-313-2350", "contact"),
)
SOURCE_CHARS = {"doc1": 400}
SPANISH_REWRITE = (
    "Usted puede pedir ayuda. Debe presentar la solicitud antes del 15 de enero de 2026. La tarifa es de 1.200 "
    "dólares. Pueden pedirla los residentes del condado de Howard que tienen 65 años o más."
)
CHINESE_REWRITE = "您必须在2026年1月15日之前提交申请。费用为1200美元。霍华德县六十五岁及以上的居民可以申请。"
ANSWERS = {
    PAIRS[0].question: "15 de enero de 2026",
    PAIRS[1].question: "1.300 dólares",
    PAIRS[2].question: "Residentes del condado de Howard de 65 años o más",
}


@pytest.fixture(autouse=True)
def openrouter_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-placeholder")


def build_scorer(fake: FakeOpenRouter, *, provider: str = "deepinfra", max_retries: int = 3) -> Scorer:
    client = OpenRouterClient(
        "qwen/qwen3-30b-a3b-instruct-2507",
        provider,
        max_retries=max_retries,
        backoff_seconds=0.0,
        rate_limit_backoff_seconds=0.0,
        transport=fake.transport(),
    )
    return Scorer({"doc1": PAIRS}, SOURCE_CHARS, Reader(client))


def score(scorer: Scorer, target_lang: str, completion: str, doc_id: str = "doc1"):
    async def run():
        try:
            return await scorer.score(doc_id, target_lang, completion)
        finally:
            await scorer.aclose()

    return asyncio.run(run())


def test_score_is_the_share_of_pairs_answered_correctly():
    fake = FakeOpenRouter(answers=ANSWERS, same={PAIRS[2].question: True})
    result = score(build_scorer(fake), "es", SPANISH_REWRITE)
    assert [(d.qid, d.correct, d.method) for d in result.details] == [
        ("q1", True, "date"),
        ("q2", False, "amount"),
        ("q3", True, "equivalence"),
        ("q4", False, "not_stated"),
    ]
    assert (result.n_q, result.n_correct, result.score) == (4, 2, 0.5)
    assert result.lang_ok and result.length_ok and result.invalid_reason is None
    assert result.provider == "DeepInfra"
    assert result.length_ratio == pytest.approx(len(SPANISH_REWRITE) / 400)
    # Only the undecided pair went to the equivalence check.
    assert len(fake.requests) == 2
    assert json.loads(fake.requests[1]["messages"][1]["content"]) == [
        {"id": 1, "question": PAIRS[2].question, "reference": PAIRS[2].answer, "candidate": ANSWERS[PAIRS[2].question]}
    ]


def test_a_failed_equivalence_check_counts_the_pair_wrong():
    fake = FakeOpenRouter(answers=ANSWERS, same={PAIRS[2].question: False})
    assert score(build_scorer(fake), "es", SPANISH_REWRITE).score == 0.25


def test_every_call_pins_one_provider_at_temperature_zero():
    fake = FakeOpenRouter(answers=ANSWERS, same={PAIRS[2].question: True})
    score(build_scorer(fake), "es", SPANISH_REWRITE)
    for body in fake.requests:
        assert body["provider"] == {"order": ["deepinfra"], "allow_fallbacks": False, "require_parameters": True}
        assert body["temperature"] == 0
        assert body["model"] == "qwen/qwen3-30b-a3b-instruct-2507"


def test_a_failed_language_gate_scores_zero_without_a_call():
    fake = FakeOpenRouter(answers=ANSWERS)
    result = score(build_scorer(fake), "zh", SPANISH_REWRITE)
    assert (result.score, result.lang_ok, result.invalid_reason) == (0.0, False, None)
    assert fake.requests == []


def test_a_rewrite_too_short_for_its_source_scores_zero_without_a_call():
    fake = FakeOpenRouter(answers=ANSWERS)
    result = score(build_scorer(fake), "es", "Usted debe pagar la tarifa de la oficina antes de la fecha.")
    assert (result.score, result.lang_ok, result.length_ok) == (0.0, True, False)
    assert fake.requests == []


def test_chinese_length_guard_uses_its_own_ratio():
    fake = FakeOpenRouter(answers={PAIRS[0].question: "2026年1月15日"}, same={PAIRS[2].question: True})
    result = score(build_scorer(fake), "zh", CHINESE_REWRITE)
    assert len(CHINESE_REWRITE) / 400 < 0.25 and result.length_ok and result.lang_ok
    assert result.details[0].correct and result.details[0].method == "date"


def test_a_reply_from_another_provider_is_retried():
    fake = FakeOpenRouter(answers=ANSWERS, same={PAIRS[2].question: True})
    fake.override = lambda attempt, body: chat_response("{}", "Together") if attempt == 0 else None
    result = score(build_scorer(fake), "es", SPANISH_REWRITE)
    assert result.score == 0.5 and len(fake.requests) == 3


def test_a_provider_mismatch_on_every_attempt_leaves_the_rewrite_unscored():
    fake = FakeOpenRouter(provider="Together", answers=ANSWERS)
    result = score(build_scorer(fake, max_retries=2), "es", SPANISH_REWRITE)
    assert result.score is None and result.n_correct == 0
    assert "Together" in result.invalid_reason and "3 attempts" in result.invalid_reason
    assert len(fake.requests) == 3


def test_retries_exhausted_on_server_errors_is_invalid_not_zero():
    fake = FakeOpenRouter(answers=ANSWERS)
    fake.override = lambda attempt, body: httpx.Response(503, text="overloaded")
    result = score(build_scorer(fake, max_retries=3), "es", SPANISH_REWRITE)
    assert result.score is None and result.invalid_reason is not None and "503" in result.invalid_reason
    assert len(fake.requests) == 4


def test_an_errored_choice_inside_a_200_is_invalid_not_zero():
    fake = FakeOpenRouter(answers=ANSWERS)
    errored = {"answers": [{"id": 1, "answer": "NOT STATED"}]}
    body = {
        "provider": "DeepInfra",
        "choices": [{"message": {"content": json.dumps(errored)}, "finish_reason": "error"}],
    }
    fake.override = lambda attempt, request: httpx.Response(200, json=body)
    result = score(build_scorer(fake, max_retries=1), "es", SPANISH_REWRITE)
    assert result.score is None and "'error'" in result.invalid_reason


def test_a_refused_request_is_not_retried():
    fake = FakeOpenRouter(answers=ANSWERS)
    fake.override = lambda attempt, body: httpx.Response(401, text="no auth")
    result = score(build_scorer(fake, max_retries=3), "es", SPANISH_REWRITE)
    assert result.score is None and "401" in result.invalid_reason
    assert len(fake.requests) == 1


def test_an_unparseable_reply_is_retried():
    fake = FakeOpenRouter(answers=ANSWERS, same={PAIRS[2].question: True})
    fake.override = lambda attempt, body: chat_response("I cannot answer.", "DeepInfra") if attempt == 0 else None
    assert score(build_scorer(fake), "es", SPANISH_REWRITE).score == 0.5


def test_a_reply_missing_a_question_is_retried():
    fake = FakeOpenRouter(answers=ANSWERS, same={PAIRS[2].question: True})
    partial = json.dumps({"answers": [{"id": 1, "answer": "x"}]})
    fake.override = lambda attempt, body: chat_response(partial, "DeepInfra") if attempt == 0 else None
    assert score(build_scorer(fake), "es", SPANISH_REWRITE).score == 0.5


def test_provider_names_compare_in_normalized_form():
    fake = FakeOpenRouter(provider="Google Vertex", answers=ANSWERS, same={PAIRS[2].question: True})
    assert score(build_scorer(fake, provider="google-vertex"), "es", SPANISH_REWRITE).score == 0.5


def test_an_unknown_document_is_a_data_error():
    with pytest.raises(ValueError, match="no QA pairs"):
        score(build_scorer(FakeOpenRouter()), "es", SPANISH_REWRITE, doc_id="missing")


def test_verify_returns_the_serving_provider_and_raises_on_another():
    assert asyncio.run(build_scorer(FakeOpenRouter()).verify()) == "DeepInfra"
    with pytest.raises(ScorerCallError, match="pinned"):
        asyncio.run(build_scorer(FakeOpenRouter(provider="Together"), max_retries=0).verify())


@pytest.mark.parametrize("model", ["qwen/qwen3-32b:free", "openai/gpt-latest", ""])
def test_inexact_model_ids_are_refused(model):
    with pytest.raises(ValueError, match="exact"):
        OpenRouterClient(model, "deepinfra")


def test_a_missing_key_is_refused_at_construction(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenRouterClient("qwen/qwen3-32b", "deepinfra")


def write_qa(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def qa_row(pair: QAPair) -> dict:
    return {
        "doc_id": pair.doc_id,
        "qid": pair.qid,
        "question_en": pair.question,
        "answer_en": pair.answer,
        "answer_type": pair.answer_type,
        "evidence": pair.answer,
    }


def test_qa_and_source_lengths_load_from_the_dataset_files(tmp_path):
    write_qa(tmp_path / "qa.jsonl", [qa_row(pair) for pair in PAIRS])
    pq.write_table(pa.table({"doc_id": ["doc1"], "text_en": ["x" * 400], "url": ["u"]}), tmp_path / "docs.parquet")
    assert load_qa(tmp_path / "qa.jsonl") == {"doc1": PAIRS}
    assert load_source_chars(tmp_path / "docs.parquet") == {"doc1": 400}
    write_qa(tmp_path / "bad.jsonl", [{**qa_row(PAIRS[0]), "answer_type": "number"}])
    with pytest.raises(ValueError, match="answer_type"):
        load_qa(tmp_path / "bad.jsonl")


def test_closed_book_drops_answered_pairs_and_then_docs_left_under_five(tmp_path, monkeypatch):
    # doc1 holds 6 pairs and loses 1 (kept: 5); doc2 holds 4 unanswerable pairs, under the minimum (dropped whole).
    extra = (
        QAPair("doc1", "q5", "Which office runs the program?", "Office on Aging and Independence", "other"),
        QAPair("doc1", "q6", "What document proves age?", "a birth certificate", "condition"),
    )
    doc2 = tuple(QAPair("doc2", f"r{i}", f"Question {i} about doc2?", f"answer {i}", "other") for i in range(1, 5))
    write_qa(tmp_path / "qa.jsonl", [qa_row(pair) for pair in (*PAIRS, *extra, *doc2)])
    pq.write_table(
        pa.table({"doc_id": ["doc1", "doc2"], "text_en": ["x" * 400, "y" * 400]}), tmp_path / "docs.parquet"
    )
    # The reader knows the deadline without the document; everything else it cannot answer.
    fake = FakeOpenRouter(answers={PAIRS[0].question: "January 15, 2026"})
    monkeypatch.setattr(
        closed_book,
        "OpenRouterClient",
        lambda model, provider, **kwargs: OpenRouterClient(model, provider, transport=fake.transport(), **kwargs),
    )
    closed_book.main(
        [
            *("--qa", str(tmp_path / "qa.jsonl"), "--docs", str(tmp_path / "docs.parquet")),
            *(
                "--out",
                str(tmp_path / "out.jsonl"),
                "--reader-model",
                "qwen/qwen3-32b",
                "--reader-provider",
                "deepinfra",
            ),
        ]
    )
    kept = [json.loads(line)["qid"] for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert kept == ["q2", "q3", "q4", "q5", "q6"]
    assert "<document>\n\n</document>" in fake.requests[0]["messages"][1]["content"]


def test_closed_book_reads_an_empty_answer_list_as_nothing_answered(tmp_path, monkeypatch):
    # The reader declines every question of an empty document with {"answers": []}; every pair survives.
    pairs = (*PAIRS, QAPair("doc1", "q5", "Which office runs the program?", "Office on Aging", "other"))
    write_qa(tmp_path / "qa.jsonl", [qa_row(pair) for pair in pairs])
    pq.write_table(pa.table({"doc_id": ["doc1"], "text_en": ["x" * 400]}), tmp_path / "docs.parquet")
    fake = FakeOpenRouter(override=lambda index, body: chat_response('{"answers": []}', "DeepInfra"))
    monkeypatch.setattr(
        closed_book,
        "OpenRouterClient",
        lambda model, provider, **kwargs: OpenRouterClient(
            model, provider, transport=fake.transport(), backoff_seconds=0.0, **kwargs
        ),
    )
    out = tmp_path / "out.jsonl"
    closed_book.main(
        ["--qa", str(tmp_path / "qa.jsonl"), "--docs", str(tmp_path / "docs.parquet"), "--out", str(out)]
        + ["--reader-model", "qwen/qwen3-32b", "--reader-provider", "deepinfra"]
    )
    assert [json.loads(line)["qid"] for line in out.read_text().splitlines()] == [pair.qid for pair in pairs]
    assert len(fake.requests) == 1


def test_scoring_still_rejects_an_empty_answer_list():
    fake = FakeOpenRouter(override=lambda index, body: chat_response('{"answers": []}', "DeepInfra"))
    result = score(build_scorer(fake, max_retries=1), "es", SPANISH_REWRITE)
    assert result.invalid_reason is not None and "holds ids []" in result.invalid_reason


def test_a_rate_limit_waits_on_the_longer_backoff(monkeypatch):
    replies = iter([httpx.Response(429, text="slow down"), chat_response('{"answers": []}', "DeepInfra")])
    fake = FakeOpenRouter(override=lambda index, body: next(replies))
    slept: list[float] = []

    async def record(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", record)
    client = OpenRouterClient(
        "qwen/qwen3-32b",
        "deepinfra",
        transport=fake.transport(),
        backoff_seconds=0.001,
        rate_limit_backoff_seconds=10.0,
    )
    reply = asyncio.run(client.chat([{"role": "user", "content": "hi"}], max_tokens=8, parse=str))
    assert reply.value == '{"answers": []}'
    assert len(slept) == 1 and 5.0 <= slept[0] <= 15.0


def test_a_direct_endpoint_takes_no_provider_pin_and_a_reply_without_one():
    fake = FakeOpenRouter(provider=None, answers=ANSWERS, same={PAIRS[2].question: True})
    client = OpenRouterClient(
        "gpt-4.1-mini-2025-04-14",
        "openai",
        base_url="https://api.openai.com/v1",
        api_key_env="OPENROUTER_API_KEY",
        backoff_seconds=0.0,
        transport=fake.transport(),
    )
    result = score(Scorer({"doc1": PAIRS}, SOURCE_CHARS, Reader(client)), "es", SPANISH_REWRITE)
    assert result.score == 0.5 and result.provider == "openai"
    for body in fake.requests:
        assert "provider" not in body and "max_tokens" not in body
        assert body["max_completion_tokens"] > 0 and body["temperature"] == 0
