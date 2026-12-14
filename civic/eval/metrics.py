"""Pure aggregation for the held-out evaluation: per-cell means, the primary metric and the paired cluster bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd

ALL = "all"
CELL_KEYS = ["target_lang", "jurisdiction"]
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
CONFIDENCE = 0.95
# Resamples drawn per block, so the index matrix stays small for large cluster counts.
_BOOTSTRAP_BLOCK = 500

SCORE_COLUMNS = ["faithfulness", "readability", "policy", "length_ratio", "lang_share"]
SUMMARY_COLUMNS = [
    "model",
    "judge_model",
    *CELL_KEYS,
    "n",
    "faithfulness_mean",
    "readability_mean",
    "policy_mean",
    "length_ratio_mean",
    "lang_share_mean",
    "policy_checked",
    "constraint_met_rate",
    "primary_metric",
    "invalid",
]
COMPARE_COLUMNS = [
    *CELL_KEYS,
    "policy_checked",
    "n_paired",
    "n_clusters",
    "baseline_primary",
    "candidate_primary",
    "difference",
    "ci_low",
    "ci_high",
]


def coerce_items(items: pd.DataFrame, policy_checked: bool) -> pd.DataFrame:
    """Copy with the score columns numeric, so an all-null column compares as NaN rather than raising. Raises
    ``ValueError`` if ``policy_checked`` and a valid item has no policy score."""
    items = items.copy()
    for column in SCORE_COLUMNS:
        items[column] = pd.to_numeric(items[column], errors="coerce")
    if policy_checked and valid_items(items)["policy"].isna().any():
        raise ValueError("policy_checked is true but a valid item has no policy score")
    return items


def valid_items(items: pd.DataFrame) -> pd.DataFrame:
    """Items whose scoring succeeded (``invalid_reason`` is null)."""
    return items[items["invalid_reason"].isna()]


def constraints_met(
    items: pd.DataFrame, target_faithfulness: float, target_policy: float, policy_checked: bool
) -> pd.Series:
    """Per item: faithfulness >= target, and with ``policy_checked`` also policy >= target. Without it the
    constraint is faithfulness only. A null faithfulness fails."""
    met = items["faithfulness"] >= target_faithfulness
    return met & (items["policy"] >= target_policy) if policy_checked else met


def primary_scores(
    items: pd.DataFrame, target_faithfulness: float, target_policy: float, policy_checked: bool
) -> pd.Series:
    """Per item: readability where the constraints are met, else 0."""
    met = constraints_met(items, target_faithfulness, target_policy, policy_checked)
    return items["readability"].where(met, 0.0)


def _cell_row(cell, lang, jurisdiction, tf, tp, policy_checked, model, judge_model) -> dict:
    valid = valid_items(cell)
    return {
        "model": model,
        "judge_model": judge_model,
        "target_lang": lang,
        "jurisdiction": jurisdiction,
        "n": len(valid),
        "faithfulness_mean": valid["faithfulness"].mean(),
        "readability_mean": valid["readability"].mean(),
        "policy_mean": valid["policy"].mean(),
        "length_ratio_mean": valid["length_ratio"].mean(),
        "lang_share_mean": valid["lang_share"].mean(),
        "policy_checked": policy_checked,
        "constraint_met_rate": constraints_met(valid, tf, tp, policy_checked).mean(),
        "primary_metric": primary_scores(valid, tf, tp, policy_checked).mean(),
        "invalid": len(cell) - len(valid),
    }


def aggregate_cells(
    items: pd.DataFrame,
    target_faithfulness: float,
    target_policy: float,
    policy_checked: bool,
    model: str = "",
    judge_model: str = "",
) -> pd.DataFrame:
    """One row per (target_lang, jurisdiction) plus an ``all`` row. Means run over valid items only; ``invalid``
    counts the rest."""
    items = coerce_items(items, policy_checked)
    args = (target_faithfulness, target_policy, policy_checked, model, judge_model)
    rows = [_cell_row(cell, lang, jurisdiction, *args) for (lang, jurisdiction), cell in items.groupby(CELL_KEYS)]
    rows.append(_cell_row(items, ALL, ALL, *args))
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def paired_cluster_bootstrap(
    differences: np.ndarray,
    clusters: np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """Mean of the per-pair differences and its percentile cluster-bootstrap interval (``CONFIDENCE``). Each
    resample draws as many clusters as there are distinct ones, with replacement, takes every pair of each drawn
    cluster and averages over all pairs taken, so the point estimate is the plain mean. Returns NaNs for no pairs.
    Raises ``ValueError`` if the two arrays differ in length or a cluster label is null."""
    differences = np.asarray(differences, dtype=float)
    clusters = np.asarray(clusters)
    if differences.shape != clusters.shape:
        raise ValueError(f"{differences.size} differences but {clusters.size} cluster labels")
    if differences.size == 0:
        return float("nan"), float("nan"), float("nan")
    if pd.isna(clusters).any():
        raise ValueError("cluster labels must not be null")
    codes, uniques = pd.factorize(clusters)
    n_clusters = len(uniques)
    sums = np.bincount(codes, weights=differences, minlength=n_clusters)
    sizes = np.bincount(codes, minlength=n_clusters)
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    for start in range(0, n_resamples, _BOOTSTRAP_BLOCK):
        stop = min(start + _BOOTSTRAP_BLOCK, n_resamples)
        picks = rng.integers(0, n_clusters, size=(stop - start, n_clusters))
        means[start:stop] = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    tail = (1.0 - CONFIDENCE) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return float(differences.mean()), float(low), float(high)


def _per_prompt_primary(items: pd.DataFrame, tf: float, tp: float, policy_checked: bool) -> pd.DataFrame:
    """Primary metric per prompt (mean over its samples), with the prompt's cell and page (``doc_id``), valid items
    only."""
    valid = valid_items(coerce_items(items, policy_checked))
    frame = valid[["prompt_id", "doc_id", *CELL_KEYS]].assign(primary=primary_scores(valid, tf, tp, policy_checked))
    return frame.groupby("prompt_id", as_index=False).agg(
        {"primary": "mean", **dict.fromkeys(["doc_id", *CELL_KEYS], "first")}
    )


def compare_runs(
    candidate: pd.DataFrame,
    baseline: pd.DataFrame,
    target_faithfulness: float,
    target_policy: float,
    policy_checked: bool,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Paired-by-prompt difference of the primary metric (candidate minus baseline) per cell and overall, with its
    bootstrap interval resampling ``doc_id`` clusters. A prompt invalid in either run leaves the pairing."""
    cand = _per_prompt_primary(candidate, target_faithfulness, target_policy, policy_checked)
    base = _per_prompt_primary(baseline, target_faithfulness, target_policy, policy_checked)
    paired = cand.merge(base[["prompt_id", "primary"]], on="prompt_id", suffixes=("_candidate", "_baseline"))
    rows = []
    cells = [((lang, jurisdiction), group) for (lang, jurisdiction), group in paired.groupby(CELL_KEYS, sort=True)]
    cells.append(((ALL, ALL), paired))
    for (lang, jurisdiction), group in cells:
        diffs = (group["primary_candidate"] - group["primary_baseline"]).to_numpy()
        difference, low, high = paired_cluster_bootstrap(diffs, group["doc_id"].to_numpy(), n_resamples, seed)
        rows.append(
            {
                "target_lang": lang,
                "jurisdiction": jurisdiction,
                "policy_checked": policy_checked,
                "n_paired": len(group),
                "n_clusters": group["doc_id"].nunique(),
                "baseline_primary": group["primary_baseline"].mean(),
                "candidate_primary": group["primary_candidate"].mean(),
                "difference": difference,
                "ci_low": low,
                "ci_high": high,
            }
        )
    return pd.DataFrame(rows, columns=COMPARE_COLUMNS)
