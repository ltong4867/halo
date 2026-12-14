"""Turns scored candidates into offline-GRPO datasets, one per way of combining the reward terms.

``fixed`` sums the raw term scores. ``ptn`` standardizes each term within its prompt's group (sample std) before
summing, so every term ranks the group on an equal footing. ``lagrangian`` clips each constraint term at its target
(a hinge: no credit above the target) before ``ptn`` and weights it by a multiplier chosen on val to maximize the gated
objective of each group's highest-reward candidate.
"""

import argparse
import itertools
import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ARMS = ("fixed", "ptn", "lagrangian")
MULTIPLIER_GRID = tuple(float(x) for x in np.round(np.geomspace(0.2, 5.0, 15), 4))
MIN_CANDIDATES = 2
ZERO_SPREAD = 1e-9
TIE_DECIMALS = 12


def _spread(scores: np.ndarray) -> float:
    return float(scores.std(ddof=1))


def term_advantages(scores: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Each term centred on the group mean and divided by its sample std within the group; a term whose std is at
    most ``ZERO_SPREAD`` is all zeros. Raises ValueError for a group of fewer than ``MIN_CANDIDATES``."""
    size = len(next(iter(scores.values())))
    if size < MIN_CANDIDATES:
        raise ValueError(f"a group needs at least {MIN_CANDIDATES} candidates to rank them, got {size}")
    advantages = {}
    for term, s in scores.items():
        spread = _spread(s)
        advantages[term] = (s - s.mean()) / spread if spread > ZERO_SPREAD else np.zeros_like(s)
    return advantages


def weighted_sum(advantages: dict[str, np.ndarray], multipliers: dict[str, float]) -> np.ndarray:
    """Sum of the terms' advantages, each weighted by its multiplier (1.0 when absent)."""
    return sum(multipliers.get(t, 1.0) * a for t, a in advantages.items())


def hinged(scores: dict[str, np.ndarray], targets: dict[str, float]) -> dict[str, np.ndarray]:
    """``scores`` with each constraint term clipped from above at its target."""
    return {t: np.minimum(s, targets[t]) if t in targets else s for t, s in scores.items()}


def combined_rewards(
    scores: dict[str, np.ndarray], arm: str, multipliers: dict[str, float], targets: dict[str, float]
) -> np.ndarray:
    """One group's reward per candidate under ``arm``; only ``lagrangian`` reads ``multipliers`` and ``targets``."""
    if arm == "fixed":
        return sum(scores.values())
    if arm == "ptn":
        return weighted_sum(term_advantages(scores), {})
    if arm == "lagrangian":
        return weighted_sum(term_advantages(hinged(scores, targets)), multipliers)
    raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")


def constraints_met(scores: dict[str, np.ndarray], targets: dict[str, float]) -> np.ndarray:
    """Per candidate: every constraint term at or above its target."""
    met = np.ones(len(next(iter(scores.values()))), dtype=bool)
    for term, target in targets.items():
        met &= scores[term] >= target
    return met


def selection_stats(chosen: dict[str, np.ndarray], objective: str, targets: dict[str, float]) -> dict:
    """Over the chosen candidates: mean gated objective (the objective where every target is met, else 0), the
    share meeting every target, and each term's mean."""
    met = constraints_met(chosen, targets)
    return {
        "gated_objective": float(np.where(met, chosen[objective], 0.0).mean()),
        "constraints_met_share": float(met.mean()),
        "means": {t: float(s.mean()) for t, s in chosen.items()},
    }


def _picked(groups: list[dict[str, np.ndarray]], picks: list[int]) -> dict[str, np.ndarray]:
    return {t: np.array([g[t][i] for g, i in zip(groups, picks, strict=True)]) for t in groups[0]}


def greedy_selection(groups, arm: str, multipliers, objective: str, targets: dict[str, float]) -> dict:
    """``selection_stats`` of each group's highest-reward candidate under ``arm`` (first on ties)."""
    picks = [int(np.argmax(combined_rewards(g, arm, multipliers, targets))) for g in groups]
    return selection_stats(_picked(groups, picks), objective, targets)


def argmax_differs_share(groups, arm: str, multipliers, targets: dict[str, float]) -> float:
    """Share of groups whose highest-reward candidate under ``arm`` differs from the one under ``fixed``."""
    return float(
        np.mean(
            [
                np.argmax(combined_rewards(g, arm, multipliers, targets))
                != np.argmax(combined_rewards(g, "fixed", multipliers, targets))
                for g in groups
            ]
        )
    )


def calibrate_multipliers(groups, objective: str, targets: dict[str, float]) -> dict[str, float]:
    """The constraint multipliers on the full ``MULTIPLIER_GRID`` product that maximize the gated objective of the
    lagrangian greedy pick over ``groups``. Ties (to ``TIE_DECIMALS``) go to the smallest sum of |log multiplier|,
    then to the lexicographically smallest multipliers."""
    advantages = [term_advantages(hinged(g, targets)) for g in groups]

    def rank(values: tuple[float, ...]) -> tuple:
        multipliers = dict(zip(targets, values, strict=True))
        picks = [int(np.argmax(weighted_sum(a, multipliers))) for a in advantages]
        metric = selection_stats(_picked(groups, picks), objective, targets)["gated_objective"]
        penalty = sum(abs(math.log(v)) for v in values)
        return -round(metric, TIE_DECIMALS), round(penalty, TIE_DECIMALS), values

    best = min(itertools.product(MULTIPLIER_GRID, repeat=len(targets)), key=rank)
    return dict(zip(targets, best, strict=True))


def zero_variance_share(groups: list[dict[str, np.ndarray]]) -> dict[str, float]:
    """Per term, the share of groups whose sample std is at most ``ZERO_SPREAD`` (the term adds nothing to ptn)."""
    return {t: float(np.mean([_spread(g[t]) <= ZERO_SPREAD for g in groups])) for t in groups[0]}


def _reject_duplicates(frame: pd.DataFrame, source: str) -> None:
    repeated = frame.duplicated(["prompt_id", "sample"], keep=False)
    if repeated.any():
        first = frame.loc[repeated, ["prompt_id", "sample"]].iloc[0].tolist()
        raise ValueError(
            f"{source} repeats (prompt_id, sample) {first} and {int(repeated.sum()) - 1} more rows; "
            "a candidate must be scored once, so merge or drop the duplicate runs first"
        )


def load_groups(items_paths: list[Path], policy_path: Path | None, terms: list[str]) -> tuple[pd.DataFrame, int]:
    """One row per (prompt_id, sample) with every term valid, and the number of candidates dropped as invalid
    (an ``invalid_reason``, or a null or missing term score); invalid candidates are dropped, not zeroed. Raises
    ValueError when the items or the policy rows repeat a (prompt_id, sample)."""
    items = pd.concat([pd.read_json(p, lines=True) for p in items_paths], ignore_index=True)
    items = items.drop(columns=["policy"], errors="ignore")
    _reject_duplicates(items, "items")
    if policy_path is not None:
        policy = pd.read_json(policy_path, lines=True)[["prompt_id", "sample", "policy"]]
        _reject_duplicates(policy, str(policy_path))
        items = items.merge(policy, on=["prompt_id", "sample"], how="left")
    invalid = items["invalid_reason"].notna() | items[terms].isna().any(axis=1)
    return items[~invalid], int(invalid.sum())


def group_arrays(frame: pd.DataFrame, terms: list[str], split: str) -> list[dict[str, np.ndarray]]:
    """Each term's scores per prompt (by prompt_id, candidates by sample), for prompts with at least
    ``MIN_CANDIDATES`` candidates. Raises ValueError when ``split`` has no such prompt."""
    groups = [
        {t: g.sort_values("sample")[t].to_numpy(dtype=float) for t in terms}
        for _, g in frame.groupby("prompt_id", sort=True)
        if len(g) >= MIN_CANDIDATES
    ]
    if not groups:
        raise ValueError(
            f"{split} has no prompt with at least {MIN_CANDIDATES} valid candidates, so no group can be ranked; "
            "check its invalid_reason and term scores"
        )
    return groups


def write_offline_grpo(
    frame: pd.DataFrame, prompts: pd.DataFrame, terms, arm, multipliers, targets: dict[str, float], path: Path
) -> int:
    """Rows of prompt, completions and rewards (ordered by sample), one per prompt with at least
    ``MIN_CANDIDATES`` valid candidates; returns the row count."""
    messages = prompts.set_index("prompt_id")["messages"]
    rows = 0
    with path.open("w") as out:
        for prompt_id, g in frame.groupby("prompt_id", sort=True):
            if len(g) < MIN_CANDIDATES:
                continue
            g = g.sort_values("sample")
            rewards = combined_rewards({t: g[t].to_numpy(dtype=float) for t in terms}, arm, multipliers, targets)
            row = {
                "prompt_id": prompt_id,
                "prompt": [dict(m) for m in messages[prompt_id]],
                "completions": [[{"role": "assistant", "content": c}] for c in g["completion"]],
                "rewards": [round(float(r), 6) for r in rewards],
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows += 1
    return rows


def parse_target(text: str) -> tuple[str, float]:
    name, _, value = text.partition("=")
    if not value:
        raise argparse.ArgumentTypeError(f"expected TERM=TARGET, got {text!r}")
    return name, float(value)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-items", type=Path, nargs="+", required=True, help="run_eval items.jsonl of train")
    parser.add_argument("--val-items", type=Path, nargs="+", required=True, help="run_eval items.jsonl of val")
    parser.add_argument("--policy", type=Path, help="JSONL of prompt_id, sample, policy; omit to drop the term")
    parser.add_argument("--prompts", type=Path, required=True, help="prompts.parquet (messages per prompt_id)")
    parser.add_argument("--objective", default="readability")
    parser.add_argument("--constraint", type=parse_target, action="append", required=True, help="TERM=TARGET")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    targets = dict(args.constraint)
    terms = [args.objective, *targets]
    train, train_dropped = load_groups(args.train_items, args.policy, terms)
    val, val_dropped = load_groups(args.val_items, args.policy, terms)
    train_groups, val_groups = group_arrays(train, terms, "train"), group_arrays(val, terms, "val")
    multipliers = calibrate_multipliers(val_groups, args.objective, targets)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompts = pd.read_parquet(args.prompts)
    all_val = {t: np.concatenate([g[t] for g in val_groups]) for t in terms}
    report = {
        "terms": terms,
        "targets": targets,
        "multipliers": multipliers,
        "candidates": {
            "train": sum(len(g[args.objective]) for g in train_groups),
            "val": len(all_val[args.objective]),
        },
        "groups": {"train": len(train_groups), "val": len(val_groups)},
        "dropped": {"train": train_dropped, "val": val_dropped},
        "zero_variance_share": zero_variance_share(train_groups),
        "val_selection_base_mean": selection_stats(all_val, args.objective, targets),
        "val_selection": {
            arm: greedy_selection(val_groups, arm, multipliers, args.objective, targets) for arm in ARMS
        },
        "train_argmax_differs_from_fixed": {
            arm: argmax_differs_share(train_groups, arm, multipliers, targets) for arm in ARMS[1:]
        },
        "rows": {},
    }
    for arm in ARMS:
        path = args.out_dir / f"offline_grpo_{arm}.jsonl"
        report["rows"][arm] = write_offline_grpo(train, prompts, terms, arm, multipliers, targets, path)
    (args.out_dir / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    logger.info(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
