"""Turns scored candidates into offline-GRPO datasets, one per way of combining the reward terms.

``fixed`` sums the raw term scores. ``ptn`` centres each term on its group mean and divides it by the term's
pooled within-group std before summing, so no term outweighs another by its spread alone. ``lagrangian`` is
``ptn`` with each constraint term multiplied by a weight calibrated on val: the smallest weight on a log grid
whose advantage-greedy choice (each group's highest-reward candidate) meets the term's target.
"""

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ARMS = ("fixed", "ptn", "lagrangian")
MULTIPLIER_GRID = tuple(float(x) for x in np.round(np.geomspace(0.2, 5.0, 15), 4))
CALIBRATION_PASSES = 3


def pooled_within_group_std(groups: list[np.ndarray]) -> float:
    """sqrt of the summed squared deviations from each group's mean over the summed (n - 1); 1.0 when it is 0."""
    sq = sum(float(((g - g.mean()) ** 2).sum()) for g in groups if len(g) > 1)
    dof = sum(len(g) - 1 for g in groups if len(g) > 1)
    std = math.sqrt(sq / dof) if dof else 0.0
    return std if std > 0 else 1.0


def combined_rewards(
    scores: dict[str, np.ndarray], arm: str, scales: dict[str, float], multipliers: dict[str, float]
) -> np.ndarray:
    """One group's reward per candidate under ``arm``; ``multipliers`` weight the terms (1.0 when absent)."""
    if arm == "fixed":
        return sum(scores.values())
    if arm not in ("ptn", "lagrangian"):
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    weights = multipliers if arm == "lagrangian" else {}
    return sum(weights.get(t, 1.0) * (s - s.mean()) / scales[t] for t, s in scores.items())


def greedy_means(groups: list[dict[str, np.ndarray]], arm, scales, multipliers) -> dict[str, float]:
    """Mean of every term over each group's highest-reward candidate (first on ties)."""
    picks = [int(np.argmax(combined_rewards(g, arm, scales, multipliers))) for g in groups]
    return {t: float(np.mean([g[t][i] for g, i in zip(groups, picks, strict=True)])) for t in groups[0]}


def calibrate_multipliers(groups, scales, targets: dict[str, float]) -> tuple[dict[str, float], bool]:
    """Coordinate passes over the constraint terms: each takes the smallest grid weight meeting its target with
    the others held, or the largest grid weight when none does. Returns the weights and whether all targets hold."""
    multipliers = dict.fromkeys(targets, 1.0)
    for _ in range(CALIBRATION_PASSES):
        for term, target in targets.items():
            for value in MULTIPLIER_GRID:
                multipliers[term] = value
                if greedy_means(groups, "lagrangian", scales, multipliers)[term] >= target:
                    break
    achieved = greedy_means(groups, "lagrangian", scales, multipliers)
    return multipliers, all(achieved[t] >= target for t, target in targets.items())


def load_groups(items_paths: list[Path], policy_path: Path | None, terms: list[str]) -> pd.DataFrame:
    """One row per (prompt_id, sample) with every term valid; invalid candidates are dropped, not zeroed."""
    items = pd.concat([pd.read_json(p, lines=True) for p in items_paths], ignore_index=True)
    items = items[items["invalid_reason"].isna()].drop(columns=["policy"], errors="ignore")
    if policy_path is not None:
        policy = pd.read_json(policy_path, lines=True)[["prompt_id", "sample", "policy"]]
        items = items.merge(policy, on=["prompt_id", "sample"], how="inner")
    items = items.dropna(subset=terms)
    return items.drop_duplicates(["prompt_id", "sample"])


def group_arrays(frame: pd.DataFrame, terms: list[str]) -> list[dict[str, np.ndarray]]:
    return [{t: g[t].to_numpy(dtype=float) for t in terms} for _, g in frame.groupby("prompt_id", sort=True)]


def write_offline_grpo(frame: pd.DataFrame, prompts: pd.DataFrame, terms, arm, scales, multipliers, path: Path):
    """Rows of prompt, completions and rewards, one per prompt with at least two valid candidates."""
    messages = prompts.set_index("prompt_id")["messages"]
    rows = 0
    with path.open("w") as out:
        for prompt_id, g in frame.groupby("prompt_id", sort=True):
            if len(g) < 2:
                continue
            g = g.sort_values("sample")
            rewards = combined_rewards({t: g[t].to_numpy(dtype=float) for t in terms}, arm, scales, multipliers)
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
    train = load_groups(args.train_items, args.policy, terms)
    val = load_groups(args.val_items, args.policy, terms)
    train_groups, val_groups = group_arrays(train, terms), group_arrays(val, terms)
    scales = {t: pooled_within_group_std([g[t] for g in train_groups]) for t in terms}
    multipliers, feasible = calibrate_multipliers(val_groups, scales, targets)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompts = pd.read_parquet(args.prompts)
    report = {
        "terms": terms,
        "targets": targets,
        "pooled_std": scales,
        "multipliers": multipliers,
        "targets_met_on_val": feasible,
        "val_mean_all_candidates": {t: float(val[t].mean()) for t in terms},
        "val_greedy_means": {arm: greedy_means(val_groups, arm, scales, multipliers) for arm in ARMS},
        "candidates": {"train": len(train), "val": len(val)},
        "rows": {},
    }
    for arm in ARMS:
        path = args.out_dir / f"offline_grpo_{arm}.jsonl"
        report["rows"][arm] = write_offline_grpo(train, prompts, terms, arm, scales, multipliers, path)
    (args.out_dir / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    logger.info(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
