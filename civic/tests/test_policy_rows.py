import json

import pandas as pd
import pytest

from civic.reward import policy_rows


def test_round_trip_keeps_ids_and_skips_empty_candidates(tmp_path):
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    pd.DataFrame([{"prompt_id": "p1", "messages": msgs}]).to_parquet(tmp_path / "prompts.parquet")
    gens = [{"prompt_id": "p1", "sample": s, "completion": c} for s, c in enumerate(["uno", "", "tres"])]
    (tmp_path / "gen.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gens))
    assert policy_rows.write_rows([tmp_path / "gen.jsonl"], tmp_path / "prompts.parquet", tmp_path / "rows.jsonl") == 2
    rows = [json.loads(x) for x in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert [r["sample"] for r in rows] == [0, 2] and rows[1]["completions"] == [
        [{"role": "assistant", "content": "tres"}]
    ]
    assert rows[0]["prompt"] == msgs
    scored = [{**rows[1], "rewards": [0.857]}]  # the scorer dropped sample 0
    (tmp_path / "scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in scored))
    assert policy_rows.read_scored(tmp_path / "scored.jsonl", tmp_path / "policy.jsonl") == 1
    assert pd.read_json(tmp_path / "policy.jsonl", lines=True).to_dict("records") == [
        {"prompt_id": "p1", "sample": 2, "policy": 0.857}
    ]


def test_a_row_with_several_rewards_raises(tmp_path):
    (tmp_path / "scored.jsonl").write_text(json.dumps({"prompt_id": "p", "sample": 0, "rewards": [1.0, 0.0]}) + "\n")
    with pytest.raises(ValueError, match="expected one reward"):
        policy_rows.read_scored(tmp_path / "scored.jsonl", tmp_path / "out.jsonl")
