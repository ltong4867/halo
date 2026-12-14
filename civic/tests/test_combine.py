"""Checks of the reward combination: ptn standardizes each term within its own group, the lagrangian arm is ptn of
the target-clipped scores at unit multipliers and ignores differences above a target, calibration maximizes the gated
objective of the greedy pick, and main writes the datasets and report."""

import json

import numpy as np
import pandas as pd
import pytest

from civic.reward.combine import (
    MULTIPLIER_GRID,
    calibrate_multipliers,
    combined_rewards,
    greedy_selection,
    group_arrays,
    load_groups,
    main,
)

TERMS = ["readability", "faithfulness", "policy"]


def sample_std(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1))


def test_one_term_gives_its_group_standardized_scores():
    s = np.array([0.1, 0.4, 0.9, 0.5])
    expected = (s - s.mean()) / sample_std(s)
    np.testing.assert_allclose(combined_rewards({"readability": s}, "ptn", {}, {}), expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize("term", ["readability", "faithfulness"])
def test_ptn_ignores_a_positive_affine_transform_of_one_term(term):
    group = {"readability": np.array([0.9, 0.5, 0.2]), "faithfulness": np.array([0.5, 0.6, 0.55])}
    moved = {**group, term: 10.0 * group[term] + 3.0}
    np.testing.assert_allclose(
        combined_rewards(moved, "ptn", {}, {}), combined_rewards(group, "ptn", {}, {}), atol=1e-12
    )


def test_fixed_follows_the_scale_of_a_term():
    group = {"readability": np.array([0.9, 0.5, 0.2]), "faithfulness": np.array([0.5, 0.6, 0.55])}
    moved = {**group, "faithfulness": 10.0 * group["faithfulness"]}
    assert np.argmax(combined_rewards(group, "fixed", {}, {})) == 0
    assert np.argmax(combined_rewards(moved, "fixed", {}, {})) == 1


def test_each_group_is_scaled_by_its_own_spread():
    wide = {"readability": np.full(3, 0.5), "faithfulness": np.array([0.0, 0.5, 1.0])}
    narrow = {"readability": np.full(3, 0.5), "faithfulness": np.array([0.90, 0.91, 0.95])}
    divisors = []
    for group in (wide, narrow):
        contribution = combined_rewards(group, "ptn", {}, {})
        assert sample_std(contribution) == pytest.approx(1.0, abs=1e-12)
        assert contribution.mean() == pytest.approx(0.0, abs=1e-12)
        centred = group["faithfulness"] - group["faithfulness"].mean()
        divisors.append(centred[-1] / contribution[-1])
    assert divisors == pytest.approx([0.5, sample_std(narrow["faithfulness"])], abs=1e-12)
    assert divisors[0] / divisors[1] > 10


@pytest.mark.parametrize("flat", [np.full(3, 0.7), np.array([0.7, 0.7 + 1e-12, 0.7])])
def test_a_term_flat_within_its_group_contributes_nothing(flat):
    readability = np.array([0.2, 0.8, 0.5])
    group = {"readability": readability, "faithfulness": flat, "policy": np.ones(3)}
    expected = (readability - readability.mean()) / sample_std(readability)
    assert np.array_equal(combined_rewards(group, "ptn", {}, {}), expected)
    multipliers = {"faithfulness": 3.0, "policy": 0.2}
    targets = {"faithfulness": 0.9, "policy": 0.98}
    assert np.array_equal(combined_rewards(group, "lagrangian", multipliers, targets), expected)


def test_lagrangian_at_unit_multipliers_is_ptn_of_the_clipped_scores():
    rng = np.random.default_rng(0)
    targets = {"faithfulness": 0.6, "policy": 0.7}
    for _ in range(20):
        group = {t: rng.uniform(size=4) for t in TERMS}
        clipped = {t: np.minimum(s, targets[t]) if t in targets else s for t, s in group.items()}
        ptn = combined_rewards(clipped, "ptn", {}, {})
        unit = {"faithfulness": 1.0, "policy": 1.0}
        assert np.array_equal(combined_rewards(group, "lagrangian", unit, targets), ptn)
        assert np.array_equal(combined_rewards(group, "lagrangian", {}, targets), ptn)
        if all(np.ptp(clipped[t]) > 0 for t in targets):
            heavier = combined_rewards(group, "lagrangian", {"faithfulness": 2.0, "policy": 1.0}, targets)
            assert not np.allclose(heavier, ptn)


def test_lagrangian_ignores_differences_above_a_target():
    # Faithfulness 0.95 vs 1.0 against a 0.9 target: ptn rewards the gap, the hinge leaves only readability.
    group = {"readability": np.array([0.8, 0.6, 0.4]), "faithfulness": np.array([0.95, 1.0, 0.92])}
    targets = {"faithfulness": 0.9}
    readability = group["readability"]
    expected = (readability - readability.mean()) / sample_std(readability)
    assert np.array_equal(combined_rewards(group, "lagrangian", {"faithfulness": 5.0}, targets), expected)
    assert not np.allclose(combined_rewards(group, "ptn", {}, {}), expected)


def test_calibration_raises_faithfulness_until_the_greedy_pick_is_faithful():
    # In both groups candidate 0 is readable but below the target and candidate 1 is faithful: ptn picks 0. With
    # faithfulness clipped at 0.8, the weight that flips both groups to 1 lies between 1.5838 and 1.9932 (about 1.78).
    groups = [
        {"readability": np.array([0.9, 0.6, 0.2]), "faithfulness": np.array([0.7, 0.9, 0.4])},
        {"readability": np.array([0.9, 0.5, 0.3]), "faithfulness": np.array([0.6, 0.95, 0.3])},
    ]
    targets = {"faithfulness": 0.8}
    assert greedy_selection(groups, "ptn", {}, "readability", targets)["gated_objective"] == 0.0
    multipliers = calibrate_multipliers(groups, "readability", targets)
    assert multipliers == {"faithfulness": 1.9932}
    chosen = greedy_selection(groups, "lagrangian", multipliers, "readability", targets)
    assert chosen["gated_objective"] == pytest.approx((0.6 + 0.5) / 2, abs=1e-12)
    assert chosen["constraints_met_share"] == 1.0
    assert chosen["means"] == pytest.approx({"readability": 0.55, "faithfulness": 0.925}, abs=1e-12)


def test_calibration_keeps_unit_multipliers_when_no_weight_does_better():
    # Every term prefers candidate 0, so every grid point ties on the metric and the tie-break keeps 1.0.
    groups = [
        {"readability": np.array([0.9, 0.5, 0.3]), "faithfulness": np.array([0.95, 0.6, 0.5]), "policy": np.ones(3)},
        {"readability": np.array([0.4, 0.8]), "faithfulness": np.array([0.7, 0.9]), "policy": np.array([0.6, 0.9])},
    ]
    targets = {"faithfulness": 0.8, "policy": 0.5}
    assert 1.0 in MULTIPLIER_GRID
    assert calibrate_multipliers(groups, "readability", targets) == {"faithfulness": 1.0, "policy": 1.0}


def frame_of(rows: list[tuple[str, int, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["prompt_id", "sample", *TERMS])


def test_single_candidate_groups_are_left_out():
    groups = group_arrays(
        frame_of([("a", 0, 0.9, 0.1, 1.0), ("b", 1, 0.2, 0.9, 1.0), ("b", 0, 0.5, 0.5, 1.0)]), TERMS, "val"
    )
    assert len(groups) == 1
    np.testing.assert_array_equal(groups[0]["readability"], [0.5, 0.2])
    with pytest.raises(ValueError, match="val has no prompt with at least 2 valid candidates"):
        group_arrays(frame_of([("a", 0, 0.9, 0.1, 1.0), ("b", 0, 0.2, 0.9, 1.0)]), TERMS, "val")
    with pytest.raises(ValueError, match="at least 2 candidates"):
        calibrate_multipliers([{t: np.array([0.5]) for t in TERMS}], "readability", {"faithfulness": 0.8})


def write_jsonl(path, rows) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def item(prompt_id, sample, readability, faithfulness, invalid_reason=None) -> dict:
    return {
        "prompt_id": prompt_id,
        "sample": sample,
        "completion": f"{prompt_id}-s{sample}",
        "invalid_reason": invalid_reason,
        "readability": readability,
        "faithfulness": faithfulness,
    }


def test_main_writes_one_row_per_rankable_prompt_and_the_report(tmp_path):
    train = [
        item("p1", 2, 0.3, 0.8),
        item("p1", 0, 0.9, 0.7),
        item("p1", 3, 0.5, 0.5, invalid_reason="empty"),
        item("p1", 1, 0.6, 0.9),
        item("p2", 0, 0.4, 0.6),
        item("p2", 1, 0.7, 0.95),
        item("p2", 2, 0.8, None),
        item("p3", 0, 0.5, 0.5),
        item("p3", 1, 0.6, 0.6),
    ]
    val = [
        item("p4", 0, 0.9, 0.7),
        item("p4", 1, 0.6, 0.9),
        item("p4", 2, 0.2, 0.4),
        item("p5", 0, 0.9, 0.6),
        item("p5", 1, 0.5, 0.95),
        item("p5", 2, 0.5, 0.95, invalid_reason="wrong language"),
    ]
    policy = [{"prompt_id": r["prompt_id"], "sample": r["sample"], "policy": 0.9} for r in train + val]
    policy = [p for p in policy if (p["prompt_id"], p["sample"]) != ("p3", 1)]
    write_jsonl(tmp_path / "train.jsonl", train)
    write_jsonl(tmp_path / "val.jsonl", val)
    write_jsonl(tmp_path / "policy.jsonl", policy)
    messages = {p: [{"role": "user", "content": f"prompt {p}"}] for p in ("p1", "p2", "p3", "p4", "p5")}
    pd.DataFrame({"prompt_id": list(messages), "messages": list(messages.values())}).to_parquet(
        tmp_path / "prompts.parquet"
    )
    out = tmp_path / "out"
    main(
        [
            *("--train-items", str(tmp_path / "train.jsonl")),
            *("--val-items", str(tmp_path / "val.jsonl")),
            *("--policy", str(tmp_path / "policy.jsonl")),
            *("--prompts", str(tmp_path / "prompts.parquet")),
            *("--constraint", "faithfulness=0.8", "--constraint", "policy=0.5"),
            *("--out-dir", str(out)),
        ]
    )

    expected_completions = {"p1": ["p1-s0", "p1-s1", "p1-s2"], "p2": ["p2-s0", "p2-s1"]}
    for arm in ("fixed", "ptn", "lagrangian"):
        rows = [json.loads(x) for x in (out / f"offline_grpo_{arm}.jsonl").read_text().splitlines()]
        assert [r["prompt_id"] for r in rows] == ["p1", "p2"]
        for row in rows:
            contents = [c[0]["content"] for c in row["completions"]]
            assert contents == expected_completions[row["prompt_id"]]
            assert len(row["rewards"]) == len(row["completions"])
            assert row["prompt"] == messages[row["prompt_id"]]
        if arm == "fixed":
            assert rows[0]["rewards"] == pytest.approx([0.9 + 0.7 + 0.9, 0.6 + 0.9 + 0.9, 0.3 + 0.8 + 0.9])
            assert rows[1]["rewards"] == pytest.approx([0.4 + 0.6 + 0.9, 0.7 + 0.95 + 0.9])

    report = json.loads((out / "calibration.json").read_text())
    assert set(report) == {
        "terms",
        "targets",
        "multipliers",
        "candidates",
        "groups",
        "dropped",
        "zero_variance_share",
        "val_selection_base_mean",
        "val_selection",
        "train_argmax_differs_from_fixed",
        "rows",
    }
    assert report["dropped"] == {"train": 3, "val": 1}
    assert report["groups"] == {"train": 2, "val": 2}
    assert report["candidates"] == {"train": 5, "val": 5}
    assert report["rows"] == {"fixed": 2, "ptn": 2, "lagrangian": 2}
    assert report["zero_variance_share"] == {"readability": 0.0, "faithfulness": 0.0, "policy": 1.0}
    assert set(report["multipliers"]) == {"faithfulness", "policy"}
    assert set(report["val_selection"]) == {"fixed", "ptn", "lagrangian"}
    # p1: fixed picks s0 and ptn s1; with faithfulness clipped at 0.8, the lagrangian picks s0 below a weight of
    # 1/sqrt(3) and s1 above it. p2: every arm picks s1.
    lagrangian_differs = 0.0 if report["multipliers"]["faithfulness"] < 3**-0.5 else 0.5
    assert report["train_argmax_differs_from_fixed"] == {"ptn": 0.5, "lagrangian": lagrangian_differs}
    base = report["val_selection_base_mean"]
    assert base["gated_objective"] == pytest.approx((0.6 + 0.5) / 5)
    assert base["constraints_met_share"] == pytest.approx(2 / 5)
    assert base["means"]["readability"] == pytest.approx((0.9 + 0.6 + 0.2 + 0.9 + 0.5) / 5)
    assert report["val_selection"]["lagrangian"]["gated_objective"] == pytest.approx((0.6 + 0.5) / 2)


@pytest.mark.parametrize("source", ["items", "policy"])
def test_a_candidate_scored_twice_raises(tmp_path, source):
    items = [item("p1", 0, 0.9, 0.7), item("p1", 1, 0.6, 0.9)]
    policy = [{"prompt_id": "p1", "sample": s, "policy": 0.9} for s in (0, 1)]
    if source == "items":
        items.append(item("p1", 1, 0.5, 0.8))
    else:
        policy.append({"prompt_id": "p1", "sample": 0, "policy": 0.1})
    write_jsonl(tmp_path / "items.jsonl", items)
    write_jsonl(tmp_path / "policy.jsonl", policy)
    with pytest.raises(ValueError, match="repeats"):
        load_groups([tmp_path / "items.jsonl"], tmp_path / "policy.jsonl", TERMS)
