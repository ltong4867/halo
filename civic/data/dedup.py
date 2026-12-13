"""Collapse near-duplicate pages: 5-word shingles, exact Jaccard >= 0.8, longest page kept.

MinHash LSH only proposes candidate pairs; its threshold sits well below 0.8 so pairs just above
0.8 are not lost to banding, and every candidate is confirmed by exact Jaccard.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
from datasketch import MinHash, MinHashLSH

SHINGLE_WORDS = 5
JACCARD_THRESHOLD = 0.8
LSH_THRESHOLD = 0.5
NUM_PERM = 128


def shingles(text):
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i : i + SHINGLE_WORDS]) for i in range(max(1, len(words) - SHINGLE_WORDS + 1))}


def minhash(shingle_set):
    mh = MinHash(num_perm=NUM_PERM, seed=1)
    for s in shingle_set:
        mh.update(s.encode())
    return mh


def cluster_ids(texts):
    """Union-find over LSH candidates confirmed by exact Jaccard; returns a root index per text."""
    sets = [shingles(t) for t in texts]
    lsh = MinHashLSH(threshold=LSH_THRESHOLD, num_perm=NUM_PERM)
    parent = list(range(len(texts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, s in enumerate(sets):
        mh = minhash(s)
        for j in lsh.query(mh):
            if len(sets[i] & sets[j]) / len(sets[i] | sets[j]) >= JACCARD_THRESHOLD:
                parent[find(i)] = find(j)
        lsh.insert(i, mh)
    return [find(i) for i in range(len(texts))]


def deduplicate(df):
    """Return df without near-duplicates; each cluster keeps its longest page (ties: smallest doc_id).

    Adds ``cluster_first_meta_date``: the earliest meta-sourced published_date in the page's cluster,
    NaT when any member lacks one, so a later copy of older content never qualifies for test.
    """
    df = df.reset_index(drop=True)
    df["cluster_id"] = cluster_ids(df["text_en"].tolist())
    meta_date = pd.to_datetime(df["published_date"], errors="coerce").where(df["published_date_source"] == "meta")
    missing = meta_date.isna().groupby(df["cluster_id"]).transform("any")
    df["cluster_first_meta_date"] = meta_date.groupby(df["cluster_id"]).transform("min").mask(missing)
    ranked = df.sort_values(["cluster_id", "n_tokens", "doc_id"], ascending=[True, False, True])
    kept = ranked.drop_duplicates("cluster_id", keep="first")
    return kept.sort_values("doc_id").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="src", nargs="+", required=True, help="raw parquet files; doc_id repeats are merged")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", help="JSON file receiving before/after counts")
    args = ap.parse_args()
    df = pd.concat([pd.read_parquet(p) for p in args.src]).drop_duplicates("doc_id")
    kept = deduplicate(df)
    kept.to_parquet(args.out, index=False)
    stats = {
        "before": len(df),
        "after": len(kept),
        "removed": len(df) - len(kept),
        "removed_by_jurisdiction": (df.jurisdiction.value_counts() - kept.jurisdiction.value_counts())
        .fillna(0)
        .astype(int)
        .to_dict(),
    }
    if args.stats:
        Path(args.stats).write_text(json.dumps(stats, indent=2))
    sys.stdout.write(json.dumps(stats) + "\n")


if __name__ == "__main__":
    main()
