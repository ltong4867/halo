"""Selects the documents the run uses: at most a fixed number of train documents per jurisdiction, so federal pages
do not dominate training, and at most a fixed number of val and test documents per host, so one site's templated
pages do not dominate evaluation. The choice is stable: documents are taken in doc_id order, and doc_id is a SHA-1 of
the URL."""

import argparse
import logging

import pandas as pd

logger = logging.getLogger(__name__)


def select_documents(docs: pd.DataFrame, train_per_jurisdiction: int, eval_per_host: dict[str, int]) -> pd.DataFrame:
    """The first ``train_per_jurisdiction`` train rows of each jurisdiction and the first ``eval_per_host[split]``
    rows of each host in val and test, all by doc_id."""
    ordered = docs.assign(host=docs["url"].str.extract(r"^https?://([^/]+)", expand=False)).sort_values("doc_id")
    train = ordered[ordered["split"] == "train"].groupby("jurisdiction", sort=True).head(train_per_jurisdiction)
    held_out = [ordered[ordered["split"] == split].groupby("host").head(cap) for split, cap in eval_per_host.items()]
    kept = pd.concat([train, *held_out]).drop(columns="host")
    return kept.sort_values(["split", "jurisdiction", "doc_id"]).reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", required=True, help="civic_docs.parquet from split.py")
    parser.add_argument("--out", required=True, help="the selected civic_docs.parquet")
    parser.add_argument("--train-per-jurisdiction", type=int, required=True)
    parser.add_argument("--val-per-host", type=int, required=True)
    parser.add_argument("--test-per-host", type=int, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if min(args.train_per_jurisdiction, args.val_per_host, args.test_per_host) < 1:
        raise SystemExit("every cap must be at least 1")
    caps = {"val": args.val_per_host, "test": args.test_per_host}
    kept = select_documents(pd.read_parquet(args.docs), args.train_per_jurisdiction, caps)
    kept.to_parquet(args.out, index=False)
    logger.info("kept %d documents:\n%s", len(kept), kept.groupby(["jurisdiction", "split"]).size().unstack())


if __name__ == "__main__":
    main()
