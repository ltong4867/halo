"""Checks of the finalize step: the policy merge, unscored items, the comparison blocks and the CLI's name checks."""

import json

import pandas as pd
import pytest

from civic.eval.finalize import POLICY_UNSCORED, main, merge_policy
from civic.eval.metrics import constraints_met

TARGET_F, TARGET_P = 0.90, 0.98
# Rows read: prompt id, language, jurisdiction, faithfulness, readability.
BASE_ROWS = [
    ("p1", "es", "US", 0.95, 0.8),
    ("p2", "es", "US", 0.95, 0.9),
    ("p3", "zh", "UK", 0.50, 0.7),
    ("p4", "zh", "UK", 0.95, 0.6),
]
BASE_POLICY = {"p1": 1.0, "p2": 0.5, "p3": 1.0, "p4": 1.0}
FT_ROWS = [
    ("p1", "es", "US", 0.95, 0.9),
    ("p2", "es", "US", 0.95, 0.9),
    ("p3", "zh", "UK", 0.95, 0.5),
    ("p4", "zh", "UK", 0.91, 0.9),
]
FT_POLICY = {"p1": 1.0, "p2": 1.0, "p3": 0.99, "p4": 0.97}


def build_items(rows):
    return [
        {
            "prompt_id": prompt_id,
            "doc_id": f"doc_{prompt_id}",
            "sample": 0,
            "target_lang": lang,
            "jurisdiction": jurisdiction,
            "faithfulness": faithfulness,
            "readability": readability,
            "length_ratio": 1.0,
            "lang_share": 1.0,
            "policy": None,
            "invalid_reason": None,
        }
        for prompt_id, lang, jurisdiction, faithfulness, readability in rows
    ]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def write_run(tmp_path, name, items, policy_by_prompt, judge_model=None):
    run_dir = tmp_path / name
    write_jsonl(run_dir / "items.jsonl", items)
    if judge_model:
        (run_dir / "run_meta.json").write_text(json.dumps({"judge_model": judge_model}))
    policy = [{"prompt_id": p, "sample": 0, "policy": v} for p, v in policy_by_prompt.items()]
    return run_dir, write_jsonl(tmp_path / f"policy_{name}.jsonl", policy)


def run_main(tmp_path, runs, extra=()):
    argv = ["--out", str(tmp_path / "out")]
    for name, (run_dir, policy_path) in runs.items():
        argv += ["--run", f"{name}={run_dir}", "--policy", f"{name}={policy_path}"]
    main([*argv, *extra])
    return tmp_path / "out"


def two_sample_items():
    rows = build_items([("p1", "es", "US", 0.95, 0.8)] * 2)
    rows[1]["sample"] = 1
    return pd.DataFrame(rows)


def test_merge_attaches_policy_to_the_matching_sample(tmp_path):
    items = two_sample_items()
    ordered = pd.DataFrame({"prompt_id": ["p1", "p1"], "sample": [0, 1], "policy": [1.0, 0.5]})
    swapped = pd.DataFrame({"prompt_id": ["p1", "p1"], "sample": [1, 0], "policy": [1.0, 0.5]})
    met = [
        constraints_met(merge_policy(items, policy, "r").sort_values("sample"), TARGET_F, TARGET_P, True).tolist()
        for policy in (ordered, swapped)
    ]
    assert met == [[True, False], [False, True]]


def test_valid_item_without_policy_is_invalid_and_leaves_the_summary(tmp_path):
    items = build_items(BASE_ROWS)
    run = write_run(tmp_path, "base", items, {p: v for p, v in BASE_POLICY.items() if p != "p4"})
    out = run_main(tmp_path, {"base": run})
    merged = pd.read_json(out / "items_base.jsonl", lines=True).set_index("prompt_id")
    assert merged.loc["p4", "invalid_reason"] == POLICY_UNSCORED
    assert merged["invalid_reason"].drop("p4").isna().all()
    overall = pd.read_csv(out / "summary.csv").query("target_lang == 'all'").iloc[0]
    assert (overall["n"], overall["invalid"]) == (3, 0)
    assert json.loads((out / "finalize_meta.json").read_text())["counts"]["base"] == {
        "items": 4,
        "valid": 3,
        "policy_unscored": 1,
        "excluded_prompts": 1,
    }


def test_policy_row_without_item_raises(tmp_path):
    run = write_run(tmp_path, "base", build_items(BASE_ROWS), {**BASE_POLICY, "ghost": 1.0})
    with pytest.raises(ValueError, match=r"run base: 1 policy rows match no item.*ghost"):
        run_main(tmp_path, {"base": run})


def test_duplicate_policy_row_raises(tmp_path):
    run_dir, policy_path = write_run(tmp_path, "base", build_items(BASE_ROWS), BASE_POLICY)
    policy_path.write_text(
        policy_path.read_text() + json.dumps({"prompt_id": "p1", "sample": 0, "policy": 1.0}) + "\n"
    )
    with pytest.raises(ValueError, match="run base: policy .* repeats"):
        run_main(tmp_path, {"base": (run_dir, policy_path)})


def test_compare_blocks_and_hand_computed_difference(tmp_path):
    other_rows = [(p, lang, j, f, 0.1 if p == "p1" else r) for p, lang, j, f, r in BASE_ROWS]
    runs = {
        "base": write_run(tmp_path, "base", build_items(BASE_ROWS), BASE_POLICY, judge_model="judge-x"),
        "ft": write_run(tmp_path, "ft", build_items(FT_ROWS), FT_POLICY),
        "other": write_run(tmp_path, "other", build_items(other_rows), BASE_POLICY),
    }
    out = run_main(tmp_path, runs, ["--pair", "other:ft"])
    compare = pd.read_csv(out / "compare.csv")
    assert compare.groupby(["candidate", "baseline"], sort=False).size().to_dict() == {
        ("ft", "base"): 3,
        ("other", "base"): 3,
        ("other", "ft"): 3,
    }
    assert list(compare.columns[:2]) == ["candidate", "baseline"]
    overall = compare[(compare["target_lang"] == "all") & (compare["jurisdiction"] == "all")].set_index(
        ["candidate", "baseline"]
    )
    # base primary: 0.8, 0 (policy), 0 (faithfulness), 0.6; ft: 0.9, 0.9, 0.5, 0 (policy 0.97).
    assert overall.loc[("ft", "base"), "baseline_primary"] == pytest.approx(0.35)
    assert overall.loc[("ft", "base"), "candidate_primary"] == pytest.approx(0.575)
    assert overall.loc[("ft", "base"), "difference"] == pytest.approx(0.575 - 0.35)
    assert overall.loc[("other", "ft"), "difference"] == pytest.approx(0.175 - 0.575)
    zh = compare[(compare["candidate"] == "ft") & (compare["target_lang"] == "zh")].iloc[0]
    assert zh["difference"] == pytest.approx(0.25 - 0.3)
    summary = pd.read_csv(out / "summary.csv", keep_default_na=False)
    assert set(summary["model"]) == {"base", "ft", "other"}
    assert summary.groupby("model")["judge_model"].first().to_dict() == {"base": "judge-x", "ft": "", "other": ""}


def test_mismatched_run_and_policy_names_raise(tmp_path):
    run_dir, policy_path = write_run(tmp_path, "base", build_items(BASE_ROWS), BASE_POLICY)
    with pytest.raises(ValueError, match="differ from --policy names"):
        main(["--out", str(tmp_path / "out"), "--run", f"base={run_dir}", "--policy", f"ft={policy_path}"])


def test_baseline_must_be_a_run(tmp_path):
    run = write_run(tmp_path, "ft", build_items(FT_ROWS), FT_POLICY)
    with pytest.raises(ValueError, match="--baseline 'base' is not one of the runs"):
        run_main(tmp_path, {"ft": run})


def test_item_files_carry_constraints_recomputed_with_policy(tmp_path):
    rows = build_items([("p1", "es", "US", 1.0, 0.8), ("p2", "es", "US", 1.0, 0.7), ("p3", "es", "US", 1.0, 0.6)])
    run = write_run(tmp_path, "base", rows, {"p1": 0.5, "p2": 1.0})
    out = run_main(tmp_path, {"base": run})
    written = pd.read_json(out / "items_base.jsonl", lines=True, dtype=False).set_index("prompt_id")
    assert not written.loc["p1", "constraints_met"]
    assert written.loc["p1", "primary"] == 0
    assert written.loc["p2", "constraints_met"]
    assert written.loc["p2", "primary"] == pytest.approx(0.7)
    assert written.loc["p3", "invalid_reason"] == POLICY_UNSCORED
    assert pd.isna(written.loc["p3", "constraints_met"]) and pd.isna(written.loc["p3", "primary"])


@pytest.mark.parametrize("bad", ["err", True, float("inf")])
def test_malformed_policy_value_raises(tmp_path, bad):
    run = write_run(tmp_path, "base", build_items(BASE_ROWS), {**BASE_POLICY, "p2": bad})
    with pytest.raises(ValueError, match=r"run base: 1 policy values are not finite numbers.*p2"):
        run_main(tmp_path, {"base": run})


def test_integer_policy_scores_are_accepted(tmp_path):
    run = write_run(tmp_path, "base", build_items(BASE_ROWS), {"p1": 1, "p2": 0, "p3": 1, "p4": 1})
    out = run_main(tmp_path, {"base": run})
    items = pd.read_json(out / "items_base.jsonl", lines=True).set_index("prompt_id")
    assert items.loc["p2", "policy"] == 0
    assert items["invalid_reason"].isna().all()


def test_common_prompt_set_restricts_every_run(tmp_path):
    invalid_b = build_items(FT_ROWS)
    invalid_b[2]["invalid_reason"] = "judge failed"
    invalid_b[2]["faithfulness"] = None
    runs = {
        "a": write_run(tmp_path, "a", build_items(BASE_ROWS), BASE_POLICY),
        "b": write_run(tmp_path, "b", invalid_b, FT_POLICY),
        "c": write_run(tmp_path, "c", build_items(FT_ROWS), FT_POLICY),
    }
    out = run_main(tmp_path, runs, ["--baseline", "a"])
    summary = pd.read_csv(out / "summary.csv", keep_default_na=False)
    overall = summary[summary["target_lang"] == "all"].set_index("model")
    assert overall["n"].to_dict() == {"a": 3, "b": 3, "c": 3}
    compare = pd.read_csv(out / "compare.csv")
    assert compare[(compare["target_lang"] == "all")]["n_paired"].tolist() == [3, 3]
    assert compare[(compare["target_lang"] == "all")]["n_clusters"].tolist() == [3, 3]
    items_b = pd.read_json(out / "items_b.jsonl", lines=True).set_index("prompt_id")
    assert "p3" in items_b.index
    assert items_b["in_common_set"].to_dict() == {"p1": True, "p2": True, "p3": False, "p4": True}
    items_a = pd.read_json(out / "items_a.jsonl", lines=True).set_index("prompt_id")
    assert items_a["in_common_set"].to_dict() == {"p1": True, "p2": True, "p3": False, "p4": True}
    meta = json.loads((out / "finalize_meta.json").read_text())
    assert meta["common_prompts"] == 3
    assert {name: meta["counts"][name]["excluded_prompts"] for name in "abc"} == {"a": 1, "b": 1, "c": 1}


def test_empty_common_prompt_set_raises(tmp_path):
    other = [("q1", "es", "US", 0.95, 0.8)]
    runs = {
        "base": write_run(tmp_path, "base", build_items(BASE_ROWS), BASE_POLICY),
        "ft": write_run(tmp_path, "ft", build_items(other), {"q1": 1.0}),
    }
    with pytest.raises(ValueError, match="no prompt has a valid item in every run"):
        run_main(tmp_path, runs)


def test_items_without_doc_id_raise(tmp_path):
    items = [{key: value for key, value in row.items() if key != "doc_id"} for row in build_items(BASE_ROWS)]
    run = write_run(tmp_path, "base", items, BASE_POLICY)
    with pytest.raises(ValueError, match=r"run base: items .* lacks columns \['doc_id'\]"):
        run_main(tmp_path, {"base": run})
