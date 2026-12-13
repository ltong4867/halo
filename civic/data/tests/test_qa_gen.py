import asyncio
import json

import httpx
import pandas as pd
import pytest

from civic.data import build_prompts, qa_gen

PROVIDER = "DeepInfra"
DOC_TEXT = "Apply by January 15, 2026.\nThe fee is $1,200.\n" + " ".join(f"Fact {i} stands here." for i in range(12))


def make_pairs(n, evidence_for=lambda i: f"Fact {i} stands here."):
    return [
        {
            "question_en": f"What about fact {i}?",
            "answer_en": f"Fact {i}",
            "answer_type": "other",
            "evidence": evidence_for(i),
        }
        for i in range(n)
    ]


def ok_body(pairs, provider=PROVIDER, cost=0.01):
    return {
        "provider": provider,
        "choices": [{"message": {"content": json.dumps({"pairs": pairs})}}],
        "usage": {"cost": cost},
    }


def make_config(**kw):
    return qa_gen.Config(
        teacher_model="vendor/model-1",
        provider=PROVIDER,
        api_key="test-key",
        system_prompt="sys",
        retry_base_s=0,
        **kw,
    )


def make_docs(*ids):
    return pd.DataFrame([{"doc_id": d, "title": "T", "text_en": DOC_TEXT, "split": "train"} for d in ids])


def run(docs, config, out_path, handler):
    return asyncio.run(qa_gen.generate(docs, config, out_path, transport=httpx.MockTransport(handler)))


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_request_pins_provider_and_reads_key_from_config(tmp_path):
    seen = []

    def handler(request):
        seen.append((request.headers["authorization"], json.loads(request.content)))
        return httpx.Response(200, json=ok_body(make_pairs(8)))

    run(make_docs("a" * 40), make_config(), tmp_path / "qa.jsonl", handler)
    auth, body = seen[0]
    assert auth == "Bearer test-key"
    assert body["provider"] == {"order": [PROVIDER], "allow_fallbacks": False}
    assert body["temperature"] == 0
    assert body["model"] == "vendor/model-1"
    assert body["response_format"] == {"type": "json_object"}


def test_evidence_filter_normalizes_whitespace_and_counts_failures(tmp_path):
    pairs = make_pairs(8)
    pairs[0]["evidence"] = "Apply  by\nJanuary 15,   2026."  # whitespace only differs: kept
    pairs[1]["evidence"] = "Apply by January 16, 2026."  # not in the source: dropped
    pairs[2]["evidence"] = "apply by january 15, 2026."  # case differs: dropped
    stats = run(
        make_docs("a" * 40), make_config(), tmp_path / "qa.jsonl", lambda r: httpx.Response(200, json=ok_body(pairs))
    )
    kept = lines(tmp_path / "qa.jsonl")
    assert len(kept) == 6
    assert kept[0]["evidence"] == "Apply by January 15, 2026."
    assert all(row["evidence"] in " ".join(DOC_TEXT.split()) for row in kept)
    assert stats.pairs_raw == 8 and stats.pairs_evidence_fail == 2
    assert "evidence_fail_rate=0.250" in qa_gen.format_stats(stats)


def test_duplicates_dropped_and_cap_and_qid(tmp_path):
    pairs = make_pairs(12)
    pairs.append(dict(pairs[0], question_en="  WHAT about fact 0? "))  # same question after normalization
    pairs.append(dict(pairs[1], question_en="Another wording of fact 1?"))  # same answer and evidence
    doc_id = "0123456789abcdef" * 2
    run(make_docs(doc_id), make_config(), tmp_path / "qa.jsonl", lambda r: httpx.Response(200, json=ok_body(pairs)))
    kept = lines(tmp_path / "qa.jsonl")
    assert len(kept) == qa_gen.MAX_PAIRS_PER_DOC == 10
    assert [row["qid"] for row in kept] == [f"0123456789-{i}" for i in range(10)]
    assert len({row["question_en"].casefold() for row in kept}) == 10
    assert set(kept[0]) == {"doc_id", "qid", "question_en", "answer_en", "answer_type", "evidence"}


def test_doc_with_fewer_than_five_pairs_is_dropped_and_not_retried_on_resume(tmp_path):
    out = tmp_path / "qa.jsonl"
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json=ok_body(make_pairs(4)))

    stats = run(make_docs("a" * 40), make_config(), out, handler)
    assert out.read_text() == ""
    assert stats.docs_dropped == 1 and stats.docs_kept == 0
    stats = run(make_docs("a" * 40), make_config(), out, handler)
    assert len(calls) == 1 and stats.docs_skipped_resume == 1


def test_invalid_answer_type_becomes_other(tmp_path):
    pairs = make_pairs(6)
    pairs[0]["answer_type"] = "nonsense"
    pairs[1]["answer_type"] = "deadline"
    run(make_docs("a" * 40), make_config(), tmp_path / "qa.jsonl", lambda r: httpx.Response(200, json=ok_body(pairs)))
    kept = lines(tmp_path / "qa.jsonl")
    assert [kept[0]["answer_type"], kept[1]["answer_type"]] == ["other", "deadline"]


def test_provider_mismatch_retries_then_succeeds(tmp_path):
    bodies = iter([ok_body(make_pairs(8), provider="Other"), ok_body(make_pairs(8))])
    stats = run(
        make_docs("a" * 40), make_config(), tmp_path / "qa.jsonl", lambda r: httpx.Response(200, json=next(bodies))
    )
    assert stats.docs_kept == 1 and len(lines(tmp_path / "qa.jsonl")) == 8


def test_provider_mismatch_every_time_skips_doc_without_marking_it_done(tmp_path):
    out = tmp_path / "qa.jsonl"
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json=ok_body(make_pairs(8), provider="Other"))

    stats = run(make_docs("a" * 40, "b" * 40), make_config(), out, handler)
    assert len(calls) == 2 * (qa_gen.RETRIES + 1)
    assert stats.docs_failed == 2 and stats.docs_kept == 0
    assert out.read_text() == ""
    assert not out.with_name("qa.jsonl.dropped").read_text()


def test_server_errors_and_bad_json_are_retried_then_skipped(tmp_path):
    responses = iter(
        [
            httpx.Response(503),
            httpx.Response(200, json={"provider": PROVIDER, "choices": [{"message": {"content": "no"}}]}),
        ]
    )
    stats = run(
        make_docs("a" * 40),
        make_config(),
        tmp_path / "qa.jsonl",
        lambda r: next(responses, httpx.Response(200, json=ok_body(make_pairs(8)))),
    )
    assert stats.docs_kept == 1


def test_resume_skips_doc_ids_already_in_output(tmp_path):
    out = tmp_path / "qa.jsonl"
    out.write_text(json.dumps({"doc_id": "a" * 40, "qid": "aaaaaaaaaa-0"}) + "\n")
    asked = []

    def handler(request):
        asked.append(json.loads(request.content)["messages"][1]["content"])
        return httpx.Response(200, json=ok_body(make_pairs(8)))

    stats = run(make_docs("a" * 40, "b" * 40), make_config(), out, handler)
    assert len(asked) == 1 and stats.docs_skipped_resume == 1
    assert {row["doc_id"] for row in lines(out)} == {"a" * 40, "b" * 40}


def test_cost_is_summed_from_usage(tmp_path):
    stats = run(
        make_docs("a" * 40, "b" * 40),
        make_config(),
        tmp_path / "qa.jsonl",
        lambda r: httpx.Response(200, json=ok_body(make_pairs(8), cost=0.25)),
    )
    assert stats.cost == pytest.approx(0.5)
    assert "cost_usd=0.5000" in qa_gen.format_stats(stats)


def test_variants_use_different_prompts_and_splits():
    train_prompt = (qa_gen.PROMPT_DIR / qa_gen.VARIANTS["train"][0]).read_text()
    eval_prompt = (qa_gen.PROMPT_DIR / qa_gen.VARIANTS["eval"][0]).read_text()
    assert train_prompt != eval_prompt
    assert qa_gen.VARIANTS["eval"][1] == ("val", "test")
    assert "train" in qa_gen.VARIANTS["train"][1]
    assert qa_gen.VARIANTS["eval"][2] == "qa_eval.jsonl"


def test_prompt_ids_and_columns():
    docs = pd.DataFrame(
        [
            {"doc_id": "abcdef0123456789" * 2, "title": "Permit", "text_en": "Pay $5.", "split": "val"},
            {"doc_id": "1234567890abcdef" * 2, "title": "Tax", "text_en": "File by May 1.", "split": "train"},
        ]
    )
    out = build_prompts.build_prompts(docs, ["es", "zh"], "SYSTEM")
    assert list(out["prompt_id"]) == ["abcdef012345-es", "abcdef012345-zh", "1234567890ab-es", "1234567890ab-zh"]
    row = out.iloc[1]
    assert (row["doc_id"], row["target_lang"], row["split"]) == ("abcdef0123456789" * 2, "zh", "val")
    assert row["messages"][0] == {"role": "system", "content": "SYSTEM"}
    assert row["messages"][1]["role"] == "user"
    assert "Simplified Chinese" in row["messages"][1]["content"] and "Pay $5." in row["messages"][1]["content"]
    assert row["prompt"] == row["messages"][1]["content"]


def test_prompt_id_collision_and_unknown_language_raise():
    docs = pd.DataFrame(
        [{"doc_id": "a" * 12 + "1", "title": "t", "text_en": "x", "split": "train"}] * 1
        + [{"doc_id": "a" * 12 + "2", "title": "t", "text_en": "x", "split": "train"}]
    )
    with pytest.raises(ValueError, match="collision"):
        build_prompts.build_prompts(docs, ["es"], "S")
    with pytest.raises(ValueError, match="unsupported"):
        build_prompts.build_prompts(docs.iloc[:1], ["fr"], "S")


def test_provider_names_compare_normalized():
    assert qa_gen.normalize_provider("google-vertex") == qa_gen.normalize_provider("Google Vertex")
    config = make_config()
    qa_gen.check_provider(config, {"provider": "deep-infra"})
    with pytest.raises(qa_gen.ProviderMismatchError):
        qa_gen.check_provider(config, {"provider": "Together"})


def test_preflight_mismatch_aborts_before_any_doc_call(tmp_path):
    calls = []

    def handler(request):
        calls.append(json.loads(request.content)["messages"][1]["content"])
        return httpx.Response(200, json=ok_body([], provider="Other"))

    with pytest.raises(qa_gen.ProviderMismatchError):
        asyncio.run(
            qa_gen.generate(
                make_docs("a" * 40),
                make_config(),
                tmp_path / "qa.jsonl",
                httpx.MockTransport(handler),
                run_preflight=True,
            )
        )
    assert len(calls) == qa_gen.RETRIES + 1 and all("preflight" in c for c in calls)


def test_preflight_pass_then_batch_runs(tmp_path):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json=ok_body(make_pairs(8)))

    stats = asyncio.run(
        qa_gen.generate(
            make_docs("a" * 40), make_config(), tmp_path / "qa.jsonl", httpx.MockTransport(handler), run_preflight=True
        )
    )
    assert len(calls) == 2 and stats.docs_kept == 1


def test_typed_answers_must_appear_in_evidence_and_malformed_counted(tmp_path):
    pairs = make_pairs(12)
    pairs[0].update(answer_type="date", answer_en="January 16, 2026", evidence="Apply by January 15, 2026.")
    pairs[1].update(answer_type="amount", answer_en="$1,200", evidence="The fee is $1,200.")
    pairs[2].update(answer_type="contact", answer_en="555-0100", evidence="Fact 2 stands here.")
    pairs[3].update(answer_type="contact", answer_en="FACT 3", evidence="Fact 3 stands here.")
    pairs.append("junk")
    pairs.append({"question_en": "q", "answer_en": "", "evidence": "x"})
    stats = run(
        make_docs("a" * 40), make_config(), tmp_path / "qa.jsonl", lambda r: httpx.Response(200, json=ok_body(pairs))
    )
    kept = {row["answer_en"] for row in lines(tmp_path / "qa.jsonl")}
    assert "January 16, 2026" not in kept and "555-0100" not in kept
    assert "$1,200" in kept and "FACT 3" in kept
    assert stats.pairs_answer_fail == 2 and stats.pairs_malformed == 2
    assert "malformed=2 answer_not_in_evidence=2" in qa_gen.format_stats(stats)


def test_main_exits_nonzero_when_a_doc_failed(tmp_path, monkeypatch):
    docs_path = tmp_path / "civic_docs.parquet"
    make_docs("a" * 40).to_parquet(docs_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")

    async def fake_generate(docs, config, out_path, transport=None, run_preflight=False):
        assert run_preflight
        return qa_gen.Stats(docs_in=1, docs_failed=1)

    monkeypatch.setattr(qa_gen, "generate", fake_generate)
    with pytest.raises(SystemExit, match="1 docs failed"):
        qa_gen.main(["--docs", str(docs_path), "--teacher-model", "m", "--provider", PROVIDER])


def test_preflight_sets_no_token_cap_and_passes_reasoning_only_reply(tmp_path):
    def handler(request):
        body = json.loads(request.content)
        if "preflight" in body["messages"][1]["content"]:
            assert "max_tokens" not in body
            return httpx.Response(200, json=ok_body([]))
        return httpx.Response(200, json=ok_body(make_pairs(8)))

    stats = asyncio.run(
        qa_gen.generate(
            make_docs("a" * 40), make_config(), tmp_path / "qa.jsonl", httpx.MockTransport(handler), run_preflight=True
        )
    )
    assert stats.docs_kept == 1


def test_null_content_is_retried_then_counted_as_failed(tmp_path):
    calls = []

    def handler(request):
        calls.append(1)
        body = ok_body([])
        body["choices"][0]["message"]["content"] = None
        body["choices"][0]["finish_reason"] = "length"
        return httpx.Response(200, json=body)

    stats = run(make_docs("a" * 40), make_config(), tmp_path / "qa.jsonl", handler)
    assert len(calls) == qa_gen.RETRIES + 1
    assert stats.docs_failed == 1 and not (tmp_path / "qa.jsonl").read_text()
    with pytest.raises(ValueError, match="no message content"):
        qa_gen.parse_response(make_config(), {"provider": PROVIDER, "choices": [{"message": {"content": None}}]})


def test_one_lang_splits_give_each_doc_one_hashed_language():
    docs = pd.DataFrame(
        [
            {"doc_id": f"{i:02d}" + "x" * 38, "title": "T", "text_en": "t", "split": s}
            for i, s in enumerate(["train"] * 6 + ["test"] * 2)
        ]
    )
    out = build_prompts.build_prompts(docs, ["es", "zh"], "S", frozenset({"train"}))
    train = out[out["split"] == "train"]
    assert train["doc_id"].is_unique and len(train) == 6
    assert set(train["target_lang"]) == {"es", "zh"}
    assert all(
        lang == build_prompts.doc_language(d, ["es", "zh"])
        for d, lang in zip(train["doc_id"], train["target_lang"], strict=True)
    )
    alone = build_prompts.build_prompts(docs.iloc[:1], ["es", "zh"], "S", frozenset({"train"}))
    assert alone["target_lang"].tolist() == train["target_lang"].tolist()[:1]
    assert len(out[out["split"] == "test"]) == 4
