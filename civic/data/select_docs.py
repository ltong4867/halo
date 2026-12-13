"""Selects the documents the run uses: every val and test document, and at most a fixed number of train documents per
jurisdiction, so federal pages do not dominate training. The choice is stable: documents are taken in doc_id order,
and doc_id is a SHA-1 of the URL."""

import argparse
import logging

import pandas as pd

logger = logging.getLogger(__name__)


def select_documents(docs: pd.DataFrame, train_per_jurisdiction: int) -> pd.DataFrame:
    """Every non-train row, plus the first ``train_per_jurisdiction`` train rows of each jurisdiction by doc_id."""
    train = docs[docs["split"] == "train"].sort_values("doc_id")
    capped = train.groupby("jurisdiction", sort=True).head(train_per_jurisdiction)
    kept = pd.concat([capped, docs[docs["split"] != "train"]])
    return kept.sort_values(["split", "jurisdiction", "doc_id"]).reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", required=True, help="civic_docs.parquet from split.py")
    parser.add_argument("--out", required=True, help="the selected civic_docs.parquet")
    parser.add_argument("--train-per-jurisdiction", type=int, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.train_per_jurisdiction < 1:
        raise SystemExit("--train-per-jurisdiction must be at least 1")
    kept = select_documents(pd.read_parquet(args.docs), args.train_per_jurisdiction)
    kept.to_parquet(args.out, index=False)
    logger.info("kept %d documents:\n%s", len(kept), kept.groupby(["jurisdiction", "split"]).size().unstack())


if __name__ == "__main__":
    main()
