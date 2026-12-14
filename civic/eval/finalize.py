"""Joins each run's White Circle policy scores onto its items and writes the final summary and comparison tables."""

from __future__ import annotations

import argparse
import json
import logging
import math
import numbers
from pathlib import Path

import numpy as np
import pandas as pd

from civic.eval.metrics import (
    COMPARE_COLUMNS,
    SUMMARY_COLUMNS,
    aggregate_cells,
    coerce_items,
    compare_runs,
    constraints_met,
    primary_scores,
    valid_items,
)

logger = logging.getLogger(__name__)

POLICY_UNSCORED = "policy unscored"
POLICY_CHECKED = True
KEYS = ["prompt_id", "sample"]
_FIRST_DUPLICATES = 3


def parse_named(specs: list[str], flag: str) -> dict[str, Path]:
    """``NAME=PATH`` specs as a dict. Raises ``ValueError`` on a malformed or repeated name."""
    named: dict[str, Path] = {}
    for spec in specs:
        name, separator, path = spec.partition("=")
        if not separator or not name or not path:
            raise ValueError(f"{flag} {spec!r}: expected NAME=PATH")
        if name in named:
            raise ValueError(f"{flag} names {name!r} twice")
        named[name] = Path(path)
    return named


def parse_pairs(specs: list[str], runs: set[str]) -> list[tuple[str, str]]:
    """``CANDIDATE:BASELINE`` specs as tuples. Raises ``ValueError`` unless both are distinct run names."""
    pairs = []
    for spec in specs:
        candidate, separator, baseline = spec.partition(":")
        if not separator or candidate not in runs or baseline not in runs or candidate == baseline:
            raise ValueError(f"--pair {spec!r}: expected CANDIDATE:BASELINE, two different names from {sorted(runs)}")
        pairs.append((candidate, baseline))
    return pairs


def read_jsonl(path: Path, run: str, what: str, required: list[str]) -> pd.DataFrame:
    """Rows of a JSONL file. Raises ``ValueError`` naming the run if the file is missing, malformed, empty, lacks a
    required column or repeats a (prompt_id, sample)."""
    if not path.is_file():
        raise ValueError(f"run {run}: {what} file {path} does not exist")
    rows = []
    with path.open() as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"run {run}: {what} {path}:{number} is not JSON ({error})") from error
            if not isinstance(row, dict):
                raise ValueError(f"run {run}: {what} {path}:{number} is not a JSON object")
            rows.append(row)
    if not rows:
        raise ValueError(f"run {run}: {what} file {path} holds no rows")
    frame = pd.DataFrame(rows)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"run {run}: {what} {path} lacks columns {missing}")
    repeated = frame[frame.duplicated(KEYS, keep=False)]
    if not repeated.empty:
        first = repeated[KEYS].drop_duplicates().head(_FIRST_DUPLICATES).to_dict("records")
        raise ValueError(f"run {run}: {what} {path} repeats (prompt_id, sample), e.g. {first}")
    return frame


def _is_finite_number(value: object) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_)) and math.isfinite(value)


def merge_policy(items: pd.DataFrame, policy: pd.DataFrame, run: str) -> pd.DataFrame:
    """Left-merge of ``policy`` onto ``items`` on (prompt_id, sample). A valid item with no policy score becomes
    invalid with ``POLICY_UNSCORED``. Raises ``ValueError`` if a policy row matches no item or holds a value that is
    neither null nor a finite number."""
    malformed = policy[policy["policy"].notna() & ~policy["policy"].map(_is_finite_number)]
    if not malformed.empty:
        first = malformed[[*KEYS, "policy"]].head(_FIRST_DUPLICATES).to_dict("records")
        raise ValueError(f"run {run}: {len(malformed)} policy values are not finite numbers, e.g. {first}")
    known = pd.MultiIndex.from_frame(items[KEYS])
    stray = policy[~pd.MultiIndex.from_frame(policy[KEYS]).isin(known)]
    if not stray.empty:
        first = stray[KEYS].head(_FIRST_DUPLICATES).to_dict("records")
        raise ValueError(f"run {run}: {len(stray)} policy rows match no item, e.g. {first}")
    merged = items.drop(columns="policy", errors="ignore").merge(policy[[*KEYS, "policy"]], on=KEYS, how="left")
    unscored = merged["invalid_reason"].isna() & merged["policy"].isna()
    merged["invalid_reason"] = merged["invalid_reason"].astype(object).where(~unscored, POLICY_UNSCORED)
    return merged


def add_constraint_columns(merged: pd.DataFrame, tf: float, tp: float) -> pd.DataFrame:
    """Copy with per-item ``constraints_met`` and ``primary`` recomputed under the policy constraint, null for invalid
    items as ``run_eval`` writes them."""
    scored = coerce_items(merged, POLICY_CHECKED)
    valid = scored["invalid_reason"].isna()
    met = constraints_met(scored, tf, tp, POLICY_CHECKED).astype(object).where(valid, None)
    primary = primary_scores(scored, tf, tp, POLICY_CHECKED).astype(object).where(valid, None)
    return merged.assign(constraints_met=met, primary=primary)


def common_prompt_ids(runs: dict[str, pd.DataFrame]) -> set[str]:
    """Prompt ids for which every run holds at least one valid item. Raises ``ValueError`` if there are none."""
    per_run = [set(valid_items(merged)["prompt_id"]) for merged in runs.values()]
    common = set.intersection(*per_run)
    if not common:
        raise ValueError(f"no prompt has a valid item in every run {sorted(runs)}")
    return common


def read_judge_model(run_dir: Path) -> str:
    """The judge model recorded by ``run_eval`` in ``run_meta.json``, or an empty string when there is none."""
    path = run_dir / "run_meta.json"
    return json.loads(path.read_text()).get("judge_model", "") if path.is_file() else ""


def build_compare_table(
    runs: dict[str, pd.DataFrame], comparisons: list[tuple[str, str]], tf: float, tp: float
) -> pd.DataFrame:
    """``compare_runs`` for each (candidate, baseline), with those two names prepended as columns."""
    columns = ["candidate", "baseline", *COMPARE_COLUMNS]
    tables = [
        compare_runs(runs[candidate], runs[baseline], tf, tp, POLICY_CHECKED).assign(
            candidate=candidate, baseline=baseline
        )
        for candidate, baseline in comparisons
    ]
    return pd.concat(tables, ignore_index=True)[columns] if tables else pd.DataFrame(columns=columns)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="NAME=DIR, DIR holds items.jsonl")
    parser.add_argument("--policy", action="append", required=True, help="NAME=PATH of {prompt_id, sample, policy}")
    parser.add_argument("--baseline", default="base", help="run name every other run is compared with")
    parser.add_argument("--pair", action="append", default=[], help="CANDIDATE:BASELINE, an extra comparison")
    parser.add_argument("--out", required=True)
    parser.add_argument("--target-faithfulness", type=float, default=0.90)
    parser.add_argument("--target-policy", type=float, default=0.98)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    run_dirs = parse_named(args.run, "--run")
    policy_paths = parse_named(args.policy, "--policy")
    if run_dirs.keys() != policy_paths.keys():
        raise ValueError(f"--run names {sorted(run_dirs)} differ from --policy names {sorted(policy_paths)}")
    if args.baseline not in run_dirs:
        raise ValueError(f"--baseline {args.baseline!r} is not one of the runs {sorted(run_dirs)}")
    comparisons = [(name, args.baseline) for name in run_dirs if name != args.baseline]
    comparisons += parse_pairs(args.pair, set(run_dirs))
    tf, tp = args.target_faithfulness, args.target_policy

    runs, counts = {}, {}
    for name, run_dir in run_dirs.items():
        items = read_jsonl(run_dir / "items.jsonl", name, "items", [*KEYS, "doc_id", "invalid_reason"])
        policy = read_jsonl(policy_paths[name], name, "policy", [*KEYS, "policy"])
        runs[name] = merge_policy(items, policy, name)
        counts[name] = {
            "items": len(runs[name]),
            "valid": len(valid_items(runs[name])),
            "policy_unscored": int((runs[name]["invalid_reason"] == POLICY_UNSCORED).sum()),
        }
    common = common_prompt_ids(runs)
    restricted = {}
    for name, merged in runs.items():
        in_common = merged["prompt_id"].isin(common)
        counts[name]["excluded_prompts"] = int(merged.loc[~in_common, "prompt_id"].nunique())
        runs[name] = merged.assign(in_common_set=in_common)
        restricted[name] = merged[in_common]
    summaries = [
        aggregate_cells(restricted[name], tf, tp, POLICY_CHECKED, model=name, judge_model=read_judge_model(run_dir))
        for name, run_dir in run_dirs.items()
    ]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, merged in runs.items():
        add_constraint_columns(merged, tf, tp).to_json(
            out / f"items_{name}.jsonl", orient="records", lines=True, force_ascii=False
        )
    pd.concat(summaries, ignore_index=True)[SUMMARY_COLUMNS].to_csv(out / "summary.csv", index=False)
    build_compare_table(restricted, comparisons, tf, tp).to_csv(out / "compare.csv", index=False)
    meta = {
        "target_faithfulness": tf,
        "target_policy": tp,
        "runs": list(run_dirs),
        "baseline": args.baseline,
        "pairs": [list(pair) for pair in comparisons],
        "inputs": {name: {"run": str(run_dirs[name]), "policy": str(policy_paths[name])} for name in run_dirs},
        "common_prompts": len(common),
        "counts": counts,
    }
    (out / "finalize_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    for name, count in counts.items():
        logger.info(
            "%s: %d items, %d valid, %d policy unscored, %d prompts outside the common set of %d",
            name,
            count["items"],
            count["valid"],
            count["policy_unscored"],
            count["excluded_prompts"],
            len(common),
        )
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
