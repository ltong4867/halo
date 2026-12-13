"""Checks of the reward combination: per-term normalization leaves a single term's GRPO advantages unchanged,
fixed weights let a high-spread term dominate while ptn does not, and calibration finds the smallest weight."""

import numpy as np

from civic.reward.combine import (
    MULTIPLIER_GRID,
    calibrate_multipliers,
    combined_rewards,
    greedy_means,
    pooled_within_group_std,
)


def z_norm(rewards: np.ndarray) -> np.ndarray:
    return (rewards - rewards.mean()) / (rewards.std() + 1e-6)


def test_one_term_gives_the_standard_grpo_advantages():
    rng = np.random.default_rng(0)
    groups = [{"readability": rng.uniform(size=8)} for _ in range(20)]
    scales = {"readability": pooled_within_group_std([g["readability"] for g in groups])}
    for g in groups:
        raw = z_norm(combined_rewards(g, "fixed", scales, {}))
        normalized = z_norm(combined_rewards(g, "ptn", scales, {}))
        np.testing.assert_allclose(normalized, raw, atol=1e-5)


def test_ptn_stops_a_wide_term_from_outvoting_a_narrow_one():
    group = {"readability": np.array([0.0, 1.0]), "faithfulness": np.array([0.95, 0.90])}
    scales = {"readability": 1.0, "faithfulness": 0.05}
    assert np.argmax(combined_rewards(group, "fixed", scales, {})) == 1
    np.testing.assert_allclose(combined_rewards(group, "ptn", scales, {}), [0.0, 0.0], atol=1e-9)


def test_calibration_takes_the_smallest_weight_that_meets_the_target():
    groups = [{"readability": np.array([1.0, 0.0]), "faithfulness": np.array([0.5, 1.0])} for _ in range(10)]
    scales = {"readability": 1.0, "faithfulness": 1.0}
    multipliers, feasible = calibrate_multipliers(groups, scales, {"faithfulness": 0.9})
    assert feasible
    assert greedy_means(groups, "lagrangian", scales, multipliers)["faithfulness"] == 1.0
    smaller = [v for v in MULTIPLIER_GRID if v < multipliers["faithfulness"]]
    assert all(greedy_means(groups, "lagrangian", scales, {"faithfulness": v})["faithfulness"] < 0.9 for v in smaller)


def test_an_unreachable_target_is_reported():
    groups = [{"readability": np.array([1.0, 0.0]), "faithfulness": np.array([0.5, 0.6])} for _ in range(4)]
    _, feasible = calibrate_multipliers(groups, {"readability": 1.0, "faithfulness": 1.0}, {"faithfulness": 0.9})
    assert not feasible
