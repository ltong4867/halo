"""Checks of the evaluation harness: metrics (hand-computed), judge parsing, item scoring and generation retries."""

import argparse
import asyncio
import json
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import pytest

from civic.eval import generate, run_eval
from civic.eval.generate import normalize_provider
from civic.eval.metrics import aggregate_cells, compare_runs, constraints_met, paired_cluster_bootstrap, primary_scores
from civic.eval.run_eval import judge_readability, parse_verdicts, score_item

TARGET_F, TARGET_P = 0.90, 0.98


def item(prompt_id, lang, jurisdiction, faithfulness, readability, policy=1.0, invalid=None, doc_id=None):
    return {
        "prompt_id": prompt_id,
        "doc_id": doc_id or prompt_id,
        "target_lang": lang,
        "jurisdiction": jurisdiction,
        "faithfulness": faithfulness,
        "readability": readability,
        "policy": policy,
        "length_ratio": None,
        "lang_share": None,
        "invalid_reason": invalid,
    }


def frame(rows):
    return pd.DataFrame(rows)


def cell_items():
    return frame(
        [
            item("a", "es", "federal", 1.0, 0.8),
            item("b", "es", "federal", 0.8, 1.0),
            item("c", "es", "federal", 0.9, 0.6, policy=0.98),
            item("d", "es", "federal", None, None, policy=None, invalid="judge failed"),
            item("e", "zh", "maryland", 1.0, 0.4),
        ]
    )


def test_primary_scores_zero_unless_both_constraints_met():
    items = frame(
        [
            item("met", "es", "federal", 0.95, 0.8, policy=0.99),
            item("faith_low", "es", "federal", 0.89, 1.0, policy=1.0),
            item("policy_low", "es", "federal", 1.0, 1.0, policy=0.97),
            item("boundary", "es", "federal", 0.90, 0.6, policy=0.98),
        ]
    )
    assert primary_scores(items, TARGET_F, TARGET_P, True).tolist() == [0.8, 0.0, 0.0, 0.6]


def test_unchecked_policy_makes_the_constraint_faithfulness_only():
    items = frame(
        [item("a", "es", "federal", 0.95, 0.7, policy=None), item("b", "es", "federal", 0.5, 0.7, policy=None)]
    )
    assert constraints_met(items, TARGET_F, TARGET_P, False).tolist() == [True, False]
    low_policy = frame([item("a", "es", "federal", 0.95, 0.7, policy=0.1)])
    assert constraints_met(low_policy, TARGET_F, TARGET_P, False).tolist() == [True]
    assert constraints_met(low_policy, TARGET_F, TARGET_P, True).tolist() == [False]


def test_checked_policy_with_a_missing_score_is_an_error():
    items = frame(
        [item("a", "es", "federal", 0.95, 0.7, policy=1.0), item("b", "es", "federal", 0.95, 0.7, policy=None)]
    )
    with pytest.raises(ValueError, match="policy"):
        aggregate_cells(items, TARGET_F, TARGET_P, True)
    with pytest.raises(ValueError, match="policy"):
        compare_runs(items, items, TARGET_F, TARGET_P, True)


def test_summary_carries_run_columns_and_means():
    items = cell_items().assign(length_ratio=[0.5, 0.3, 0.4, None, 0.9], lang_share=[1.0, 0.8, 0.9, None, 0.7])
    summary = aggregate_cells(items, TARGET_F, TARGET_P, True, model="m", judge_model="j").set_index(
        ["target_lang", "jurisdiction"]
    )
    es = summary.loc[("es", "federal")]
    assert (es["model"], es["judge_model"], bool(es["policy_checked"])) == ("m", "j", True)
    assert es["length_ratio_mean"] == pytest.approx(0.4)
    assert es["lang_share_mean"] == pytest.approx(0.9)
    assert summary.loc[("all", "all")]["length_ratio_mean"] == pytest.approx(0.525)


def test_aggregate_cells_hand_computed():
    summary = aggregate_cells(cell_items(), TARGET_F, TARGET_P, True).set_index(["target_lang", "jurisdiction"])
    es = summary.loc[("es", "federal")]
    assert es["n"] == 3
    assert es["invalid"] == 1
    assert es["faithfulness_mean"] == pytest.approx(0.9)
    assert es["readability_mean"] == pytest.approx(0.8)
    assert es["policy_mean"] == pytest.approx((1.0 + 1.0 + 0.98) / 3)
    assert es["constraint_met_rate"] == pytest.approx(2 / 3)
    assert es["primary_metric"] == pytest.approx((0.8 + 0.0 + 0.6) / 3)
    zh = summary.loc[("zh", "maryland")]
    assert (zh["n"], zh["primary_metric"]) == (1, pytest.approx(0.4))
    overall = summary.loc[("all", "all")]
    assert overall["n"] == 4
    assert overall["invalid"] == 1
    assert overall["constraint_met_rate"] == pytest.approx(3 / 4)
    assert overall["primary_metric"] == pytest.approx((0.8 + 0.0 + 0.6 + 0.4) / 4)


def test_all_invalid_cell_reports_zero_n_and_nan_means():
    items = frame([item("x", "es", "federal", None, None, policy=None, invalid="down")])
    row = aggregate_cells(items, TARGET_F, TARGET_P, False).iloc[0]
    assert row["n"] == 0
    assert row["invalid"] == 1
    assert np.isnan(row["primary_metric"])


def singleton_clusters(diffs):
    return np.arange(len(diffs))


def test_bootstrap_ci_excludes_zero_for_consistent_gain():
    diffs = np.full(20, 1.0)
    assert paired_cluster_bootstrap(diffs, singleton_clusters(diffs)) == (1.0, 1.0, 1.0)
    diffs = np.array([0.5, 0.6, 0.4, 0.7, 0.5, 0.6, 0.5, 0.4, 0.6, 0.5])
    mean, low, _ = paired_cluster_bootstrap(diffs, singleton_clusters(diffs))
    assert mean == pytest.approx(0.53)
    assert low > 0


def test_bootstrap_ci_includes_zero_for_symmetric_noise():
    diffs = np.array([1.0, -1.0] * 10)
    mean, low, high = paired_cluster_bootstrap(diffs, singleton_clusters(diffs))
    assert mean == 0.0
    assert low < 0 < high


def test_bootstrap_interval_width_matches_theory():
    # Ten 0s and ten 1s as singleton clusters: standard error 0.112, so the 95% interval is about 0.5 +- 0.22.
    diffs = np.array([0.0] * 10 + [1.0] * 10)
    mean, low, high = paired_cluster_bootstrap(diffs, singleton_clusters(diffs))
    assert mean == 0.5
    assert 0.25 < low < 0.31
    assert 0.69 < high < 0.75


def test_cluster_bootstrap_is_wider_than_the_prompt_level_one_when_pairs_share_a_cluster():
    # Four pages whose two prompts are identical (two at 0, two at 1): all four drawn pages land on 0 with
    # probability 1/16, so the cluster interval spans [0, 1], while eight independent prompts do so with 1/256.
    diffs = np.array([0.0] * 4 + [1.0] * 4)
    pages = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    mean, low, high = paired_cluster_bootstrap(diffs, pages, n_resamples=4000)
    assert mean == 0.5
    assert (low, high) == (0.0, 1.0)
    _, prompt_low, prompt_high = paired_cluster_bootstrap(diffs, singleton_clusters(diffs), n_resamples=4000)
    assert 0.0 < prompt_low < prompt_high < 1.0


def test_cluster_bootstrap_point_estimate_is_the_plain_mean_for_unequal_clusters():
    diffs = np.array([0.1, 0.2, 0.3, 0.9])
    mean, low, high = paired_cluster_bootstrap(diffs, np.array(["a", "a", "a", "b"]))
    assert mean == pytest.approx(diffs.mean())
    assert low < mean < high


def test_cluster_bootstrap_weights_clusters_by_their_pair_count():
    # Pair-weighted gives roughly (0.06, 0.5); averaging cluster means unweighted would give (0.2, 0.8).
    diffs = np.array([0.0] * 20 + [1.0] * 5)
    clusters = np.array([f"big{i // 4}" for i in range(20)] + [f"s{i}" for i in range(5)])
    mean, low, high = paired_cluster_bootstrap(diffs, clusters)
    assert mean == pytest.approx(0.2)
    assert low < 0.15
    assert high < 0.6


def test_cluster_bootstrap_rejects_null_cluster_labels():
    with pytest.raises(ValueError, match="null"):
        paired_cluster_bootstrap(np.array([1.0, 2.0]), np.array(["a", None], dtype=object))


def test_bootstrap_is_seeded_and_empty_input_is_nan():
    diffs = np.array([0.3, -0.1, 0.5, 0.0, 0.2, 0.9, -0.4, 0.15])
    clusters = np.array([0, 0, 1, 1, 2, 3, 4, 4])
    assert paired_cluster_bootstrap(diffs, clusters, seed=1) == paired_cluster_bootstrap(diffs, clusters, seed=1)
    assert paired_cluster_bootstrap(diffs, clusters, seed=1) != paired_cluster_bootstrap(diffs, clusters, seed=2)
    assert all(np.isnan(paired_cluster_bootstrap(np.array([]), np.array([]))))


def test_cluster_bootstrap_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="cluster labels"):
        paired_cluster_bootstrap(np.array([1.0, 2.0]), np.array([0]))


def test_compare_runs_counts_distinct_pages_per_cell():
    candidate, baseline = [], []
    for i in range(6):
        for lang in ("es", "zh"):
            candidate.append(item(f"p{i}{lang}", lang, "federal", 1.0, 1.0, doc_id=f"d{i // 2}"))
            baseline.append(item(f"p{i}{lang}", lang, "federal", 1.0, 0.5, doc_id=f"d{i // 2}"))
    result = compare_runs(frame(candidate), frame(baseline), TARGET_F, TARGET_P, True).set_index(
        ["target_lang", "jurisdiction"]
    )
    assert result.loc[("es", "federal"), "n_paired"] == 6
    assert result.loc[("es", "federal"), "n_clusters"] == 3
    assert result.loc[("zh", "federal"), "n_clusters"] == 3
    assert (result.loc[("all", "all"), "n_paired"], result.loc[("all", "all"), "n_clusters"]) == (12, 3)
    assert list(result.columns).index("n_clusters") == list(result.columns).index("n_paired") + 1


def test_compare_runs_pairs_by_prompt_and_applies_constraints():
    candidate, baseline = [], []
    for i in range(10):
        candidate.append(item(f"p{i}", "es", "federal", 1.0, 1.0))
        baseline.append(item(f"p{i}", "es", "federal", 1.0, 0.4))
    # Invalid in the baseline only: leaves the pairing, though the candidate scored it.
    candidate.append(item("p10", "es", "federal", 1.0, 1.0))
    baseline.append(item("p10", "es", "federal", None, None, policy=None, invalid="down"))
    # Gain and loss alternate by 0.2 around equal means.
    for i in range(10):
        gain = 0.2 if i % 2 == 0 else -0.2
        candidate.append(item(f"q{i}", "zh", "maryland", 1.0, 0.6 + gain))
        baseline.append(item(f"q{i}", "zh", "maryland", 1.0, 0.6))
    result = compare_runs(frame(candidate[::-1]), frame(baseline), TARGET_F, TARGET_P, True).set_index(
        ["target_lang", "jurisdiction"]
    )
    es = result.loc[("es", "federal")]
    assert es["n_paired"] == 10
    assert es["n_clusters"] == 10
    assert (es["difference"], es["ci_low"], es["ci_high"]) == (pytest.approx(0.6),) * 3
    zh = result.loc[("zh", "maryland")]
    assert zh["difference"] == pytest.approx(0.0)
    assert zh["ci_low"] < 0 < zh["ci_high"]
    overall = result.loc[("all", "all")]
    assert overall["n_paired"] == 20
    assert overall["difference"] == pytest.approx(0.3)
    assert overall["ci_low"] > 0


def test_compare_runs_scores_a_constraint_failure_as_zero():
    candidate = frame([item("p", "es", "federal", 0.95, 0.8)])
    baseline = frame([item("p", "es", "federal", 0.50, 1.0)])
    row = compare_runs(candidate, baseline, TARGET_F, TARGET_P, True).iloc[-1]
    assert row["baseline_primary"] == 0.0
    assert row["difference"] == pytest.approx(0.8)


REQUIREMENTS = ["r1", "r2", "r3", "r4", "r5"]


def verdict_json(mets, wrap="{body}"):
    body = json.dumps({"verdicts": [{"id": i, "met": m, "reason": "x"} for i, m in enumerate(mets, 1)]})
    return wrap.format(body=body)


def test_parse_verdicts_reads_fenced_json_and_keeps_requirements():
    parsed = parse_verdicts(verdict_json([True, True, False, True, False], "```json\n{body}\n```"), REQUIREMENTS)
    assert [v["met"] for v in parsed] == [True, True, False, True, False]
    assert [v["requirement"] for v in parsed] == REQUIREMENTS


@pytest.mark.parametrize(
    "content",
    [
        "no json here",
        verdict_json([True] * 4),
        verdict_json([True] * 6),
        json.dumps(["not", "an", "object"]),
        json.dumps({"verdicts": ["yes"] * 5}),
        json.dumps({"verdicts": [{"id": i, "met": "yes"} for i in range(1, 6)]}),
        json.dumps({"verdicts": [{"id": i + 1, "met": True} for i in range(1, 6)]}),
    ],
)
def test_parse_verdicts_rejects_malformed_replies(content):
    with pytest.raises(ValueError):
        parse_verdicts(content, REQUIREMENTS)


def test_provider_normalization_ignores_case_and_punctuation():
    assert normalize_provider("google-vertex") == normalize_provider("Google Vertex")
    assert normalize_provider("Together") != normalize_provider("Fireworks")


class FakeResponse:
    status_code = 200

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


class FakeClient:
    """Transport double: replies from a queue, the last one repeating."""

    def __init__(self, *bodies):
        self.bodies = list(bodies)
        self.calls = 0

    async def post(self, url, json=None, headers=None):
        body = self.bodies[min(self.calls, len(self.bodies) - 1)]
        self.calls += 1
        return FakeResponse(body)


def reply(content, provider="Fireworks", finish="stop"):
    return {"provider": provider, "choices": [{"message": {"content": content}, "finish_reason": finish}]}


class FakeScorer:
    def __init__(self, invalid_reason=None, error=None):
        self.invalid_reason, self.error = invalid_reason, error

    async def score(self, doc_id, target_lang, completion):
        if self.error:
            raise self.error
        return SimpleNamespace(
            score=0.8, n_q=5, n_correct=4, lang_share=0.97, lang_ok=True, length_ratio=0.4, length_ok=True,
            details=[], provider="p", invalid_reason=self.invalid_reason,
        )  # fmt: skip


JUDGE_ARGS = SimpleNamespace(
    judge_model="judge/model", judge_provider="Fireworks", judge_temperature=None, api="openrouter"
)
ROW = {
    "prompt_id": "p", "doc_id": "d", "target_lang": "es", "jurisdiction": "federal", "model": "m", "completion": "texto",
}  # fmt: skip


def score(scorer, client, row=ROW):
    return asyncio.run(score_item(row, scorer, client, JUDGE_ARGS, {"es": REQUIREMENTS}, asyncio.Semaphore(1)))


def test_score_item_valid_combines_scorer_and_judge():
    client = FakeClient(reply(verdict_json([True, True, True, False, False])))
    item = score(FakeScorer(), client)
    assert item["invalid_reason"] is None
    assert item["faithfulness"] == 0.8
    assert item["readability"] == pytest.approx(0.6)
    assert len(item["readability_verdicts"]) == 5
    assert item["length_ratio"] == 0.4


def test_score_item_scorer_invalid_skips_the_judge():
    client = FakeClient(reply(verdict_json([True] * 5)))
    item = score(FakeScorer(invalid_reason="timeout"), client)
    assert item["invalid_reason"] == "scorer: timeout"
    assert item["faithfulness"] is None
    assert client.calls == 0


def test_score_item_lets_a_scorer_exception_propagate():
    with pytest.raises(KeyError):
        score(FakeScorer(error=KeyError("unknown doc")), FakeClient())


def test_score_item_judge_provider_mismatch_retries_then_invalidates():
    client = FakeClient(reply(verdict_json([True] * 5), provider="Other"))
    item = score(FakeScorer(), client)
    assert client.calls == generate.RETRIES + 1
    assert item["invalid_reason"].startswith("readability judge")
    assert item["readability"] is None
    assert item["faithfulness"] == 0.8


def test_score_item_judge_provider_mismatch_recovers_on_retry():
    client = FakeClient(
        reply(verdict_json([True] * 5), provider="Other"), reply(verdict_json([True] * 5), "fire-works")
    )
    item = score(FakeScorer(), client)
    assert client.calls == 2
    assert item["readability"] == 1.0


@pytest.mark.parametrize(
    "bad",
    [
        reply("not json"),
        reply(None),
        {"provider": "Fireworks", "choices": []},
        reply(json.dumps({"verdicts": ["x"] * 5})),
    ],
)
def test_score_item_malformed_judge_reply_is_invalid_not_an_exception(bad):
    item = score(FakeScorer(), FakeClient(bad))
    assert item["invalid_reason"].startswith("readability judge")


def test_score_item_blank_completion_scores_zero_without_the_judge():
    client = FakeClient()
    item = score(FakeScorer(), client, ROW | {"completion": "  "})
    assert item["readability"] == 0.0
    assert client.calls == 0


def gen_args(**overrides):
    base = {"backend": "openrouter", "provider": "google-vertex", "model": "m", "temperature": 0.0}
    return argparse.Namespace(**(base | overrides))


def request(client, args):
    return asyncio.run(generate._request_completion(client, args, [{"role": "user", "content": "x"}]))


def test_generation_retries_unusable_replies_then_succeeds(monkeypatch):
    monkeypatch.setenv(generate.KEY_VARIABLE, "unused")
    client = FakeClient(
        reply(None, "Google Vertex"),
        reply("cut", "Google Vertex", finish="length"),
        {"provider": "Google Vertex", "choices": []},
        reply("done", "Google Vertex"),
    )
    assert request(client, gen_args()) == ("done", "Google Vertex", "stop")
    assert client.calls == 4


@pytest.mark.parametrize(
    "bad", [reply(None, "Google Vertex"), reply("cut", "Google Vertex", "length"), reply("x", "Other")]
)
def test_generation_fails_after_retries(monkeypatch, bad):
    monkeypatch.setenv(generate.KEY_VARIABLE, "unused")
    client = FakeClient(bad)
    with pytest.raises(RuntimeError):
        request(client, gen_args())
    assert client.calls == generate.RETRIES + 1


def test_vllm_request_turns_thinking_off_and_openrouter_pins_the_provider(monkeypatch):
    monkeypatch.setenv(generate.KEY_VARIABLE, "unused")
    _, payload, _ = generate.build_request(gen_args(backend="vllm", base_url="http://h/v1"), [])
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    _, payload, _ = generate.build_request(gen_args(), [])
    assert payload["provider"] == {"order": ["google-vertex"], "allow_fallbacks": False, "require_parameters": True}
    assert payload["reasoning"] == {"enabled": False}


def test_resume_keys_on_model(tmp_path):
    path = tmp_path / "g.jsonl"
    rows = [{"prompt_id": "p", "sample": 0, "model": "a"}, {"prompt_id": "q", "sample": 1, "model": "b"}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert generate.read_done(path, "a") == {("p", 0)}
    assert generate.read_done(path, "c") == set()


def test_loader_refuses_a_generations_file_with_two_models(tmp_path):
    pd.DataFrame({"doc_id": ["d"], "split": ["test"]}).to_parquet(tmp_path / "docs.parquet")
    rows = [dict(ROW, model="a"), dict(ROW, model="b")]
    (tmp_path / "g.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    args = argparse.Namespace(
        docs=tmp_path / "docs.parquet", generations=tmp_path / "g.jsonl", split="test", langs="es"
    )
    with pytest.raises(SystemExit, match="exactly one model"):
        run_eval.load_generations(args)
    (tmp_path / "g.jsonl").write_text(json.dumps(rows[0]) + "\n")
    assert len(run_eval.load_generations(args)) == 1


@pytest.mark.parametrize("temperature", [None, 0.0])
def test_judge_sends_a_temperature_only_when_given(temperature):
    sent = []

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        content = json.dumps({"verdicts": [{"id": 1, "met": True, "reason": "ok"}]})
        return httpx.Response(
            200, json={"provider": "OpenAI", "choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
        )

    args = argparse.Namespace(
        judge_model="openai/gpt-5.6-luna", judge_provider="openai", judge_temperature=temperature, api="openrouter"
    )

    async def judge():
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            return await judge_readability(client, args, ["Short sentences."], "Texto.")

    verdicts = asyncio.run(judge())
    assert [v["met"] for v in verdicts] == [True]
    assert ("temperature" in sent[0]) is (temperature is not None)
    assert sent[0]["max_tokens"] == run_eval.JUDGE_MAX_TOKENS
    assert sent[0]["provider"] == {"order": ["openai"], "allow_fallbacks": False, "require_parameters": True}


def test_judge_on_openai_calls_it_directly_without_a_provider_pin():
    sent = []

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append((str(request.url), json.loads(request.content)))
        content = json.dumps({"verdicts": [{"id": 1, "met": False, "reason": "long"}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

    args = argparse.Namespace(
        judge_model="gpt-5.6-luna", judge_provider="openai", judge_temperature=None, api="openai"
    )

    async def judge():
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            return await judge_readability(client, args, ["Short sentences."], "Texto.")

    assert [v["met"] for v in asyncio.run(judge())] == [False]
    url, body = sent[0]
    assert url == "https://api.openai.com/v1/chat/completions"
    assert "provider" not in body and "max_tokens" not in body
    assert body["max_completion_tokens"] == run_eval.JUDGE_MAX_TOKENS
