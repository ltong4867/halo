"""Containment audit: a held-out page whose word 5-grams sit largely inside an earlier split's page (or the reverse) is
a near copy that whole-document Jaccard can miss. Writes the report and drops such test pages from the prompts."""

import argparse
import json
import logging
import re
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

SHINGLE_WORDS = 5
EARLIER_SPLITS = {"val": ("train",), "test": ("train", "val")}


def shingles(text: str) -> frozenset[str]:
    words = re.findall(r"\w+", text.lower())
    return frozenset(" ".join(words[i : i + SHINGLE_WORDS]) for i in range(max(1, len(words) - SHINGLE_WORDS + 1)))


def containment(a: frozenset[str], b: frozenset[str]) -> float:
    """The larger of the two directed containments: the share of the smaller set found in the other."""
    return len(a & b) / max(1, min(len(a), len(b)))


def audit(docs: pd.DataFrame) -> pd.DataFrame:
    """One row per val or test doc: its highest containment against an earlier split's doc, and that doc."""
    sets = {row.doc_id: shingles(row.text_en) for row in docs.itertuples()}
    rows = []
    for doc in docs[docs["split"].isin(EARLIER_SPLITS)].itertuples():
        others = docs.loc[docs["split"].isin(EARLIER_SPLITS[doc.split]), "doc_id"]
        best = max(((containment(sets[doc.doc_id], sets[o]), o) for o in others), default=(0.0, None))
        rows.append({"doc_id": doc.doc_id, "split": doc.split, "max_containment": best[0], "closest_doc_id": best[1]})
    return pd.DataFrame(rows, columns=["doc_id", "split", "max_containment", "closest_doc_id"])


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True, help="civic_docs.parquet")
    parser.add_argument("--prompts", type=Path, required=True, help="prompts parquet to filter")
    parser.add_argument("--out-prompts", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--test-threshold", type=float, default=0.5, help="drop test docs at or above this")
    args = parser.parse_args(argv)
    report = audit(pd.read_parquet(args.docs))
    dropped = set(
        report.loc[(report["split"] == "test") & (report["max_containment"] >= args.test_threshold), "doc_id"]
    )
    prompts = pd.read_parquet(args.prompts)
    prompts[~((prompts["split"] == "test") & prompts["doc_id"].isin(dropped))].to_parquet(
        args.out_prompts, index=False
    )
    summary = {
        "test_threshold": args.test_threshold,
        "dropped_test_doc_ids": sorted(dropped),
        "max_by_split": report.groupby("split")["max_containment"].max().round(4).to_dict(),
        "rows": report.round({"max_containment": 4}).to_dict("records"),
    }
    args.report.write_text(json.dumps(summary, indent=1) + "\n")
    logger.info("dropped %d test docs at containment >= %s", len(dropped), args.test_threshold)


if __name__ == "__main__":
    main()
