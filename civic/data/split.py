"""Assign train/val/test and write civic_docs.parquet plus scrape_report.md.

test = pages whose meta date falls after Gemma 4's training-data cutoff (read from the model card),
no later than the fetch, with no older copy in their near-duplicate cluster; val = the remaining
pages whose doc_id hashes into one of VAL_BUCKETS buckets, so a page's split never depends on others.
"""

import argparse
import calendar
import datetime as dt
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import requests

MODEL_CARD_URL = "https://ai.google.dev/gemma/docs/core/model_card_4"
VAL_BUCKETS = 10
TEST_DATE_SOURCE = "meta"
CUTOFF_SENTENCE_RE = re.compile(r"[^.]*cutoff date of ([A-Z][a-z]+) (\d{4})[^.]*\.")
SCHEMA = [
    "doc_id",
    "url",
    "title",
    "agency",
    "jurisdiction",
    "published_date",
    "published_date_source",
    "fetched_at",
    "text_en",
    "n_tokens",
    "split",
]


def read_cutoff():
    """Return (cutoff date = last day of the stated month, exact sentence, final URL) from the model card."""
    resp = requests.get(
        MODEL_CARD_URL, timeout=30, headers={"User-Agent": "civic-plain-research (Halo Competition dataset)"}
    )
    resp.raise_for_status()
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", re.sub(r"<(script|style).*?</\1>", "", resp.text, flags=re.S)))
    m = CUTOFF_SENTENCE_RE.search(text)
    if not m:
        raise RuntimeError("model card states no training-data cutoff; pass --cutoff YYYY-MM-DD with a labeled source")
    month = list(calendar.month_name).index(m.group(1))
    year = int(m.group(2))
    sentence = m.group(0).split("&para;")[-1].strip()
    return dt.date(year, month, calendar.monthrange(year, month)[1]), sentence, resp.url


def is_val_bucket(doc_id):
    return int(hashlib.sha1(doc_id.encode()).hexdigest(), 16) % VAL_BUCKETS == 0


def assign_splits(df, cutoff):
    """Label each page train, val or test; needs the ``cluster_first_meta_date`` column dedup writes."""
    published = pd.to_datetime(df["published_date"], errors="coerce")
    fetched_day = pd.to_datetime(df["fetched_at"], utc=True).dt.tz_convert(None).dt.normalize()
    first_in_cluster = pd.to_datetime(df["cluster_first_meta_date"], errors="coerce")
    boundary = pd.Timestamp(cutoff)
    is_test = (
        (df["published_date_source"] == TEST_DATE_SOURCE)
        & (published > boundary)
        & (published <= fetched_day)
        & (first_in_cluster > boundary)
    )
    df = df.copy()
    df["split"] = "train"
    df.loc[~is_test & df["doc_id"].map(is_val_bucket), "split"] = "val"
    df.loc[is_test, "split"] = "test"
    return df


def merge_stats(runs):
    merged = {"tokenizer": runs[0].get("tokenizer"), "pages_fetched": 0, "rejections": {}, "blocked_hosts": {}}
    for run in runs:
        merged["pages_fetched"] += run.get("pages_fetched", 0)
        merged["blocked_hosts"].update(run.get("blocked_hosts", {}))
        for reason, n in run.get("rejections", {}).items():
            merged["rejections"][reason] = merged["rejections"].get(reason, 0) + n
    return merged


def build_report(df, cutoff, sentence, url, final_url, scrape_stats, dedup_stats):
    counts = pd.crosstab(df["jurisdiction"], df["split"]).reindex(columns=["train", "val", "test"], fill_value=0)
    counts["total"] = counts.sum(axis=1)
    sources = pd.crosstab(df["published_date_source"], df["split"]).reindex(
        columns=["train", "val", "test"], fill_value=0
    )
    lines = [
        "# Civic corpus scrape report",
        "",
        f"Generated {dt.datetime.now(dt.UTC).isoformat(timespec='seconds')}.",
        "",
        "## Gemma 4 training-data cutoff",
        f"- Source URL: {url} (served from {final_url})",
        f'- Exact sentence: "{sentence}"',
        f"- Test boundary: a meta published_date strictly after {cutoff.isoformat()} (end of the stated month), "
        "no later than the fetch, and no older copy in the page's near-duplicate cluster.",
        "",
        "## Documents per jurisdiction x split",
        "```",
        counts.to_string(),
        "```",
        "",
        "## published_date_source x split",
        "Only `meta` dates decide test. `visible` is a byline heuristic and `sitemap_lastmod` a modification date.",
        "```",
        sources.to_string(),
        "```",
        "",
        f"Tokenizer: {scrape_stats.get('tokenizer')}",
        f"Pages fetched and processed: {scrape_stats.get('pages_fetched')}; kept before dedup: {dedup_stats.get('before')}; "
        f"after dedup: {dedup_stats.get('after')} (removed {dedup_stats.get('removed')}).",
        "",
        "## Rejected-page reasons (all hosts)",
    ]
    lines += [f"- {k}: {v}" for k, v in sorted(scrape_stats.get("rejections", {}).items(), key=lambda kv: -kv[1])]
    lines += ["", "## Hosts that blocked or refused"]
    blocked = scrape_stats.get("blocked_hosts", {})
    lines += [f"- {h}: {why}" for h, why in blocked.items()] or ["- none"]
    lines += [
        "",
        "## Kept pages per agency",
        "```",
        df.groupby(["jurisdiction", "agency"]).size().to_string(),
        "```",
        "",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="src", required=True, help="deduplicated parquet")
    ap.add_argument("--out", required=True, help="civic_docs.parquet")
    ap.add_argument("--report", required=True)
    ap.add_argument("--scrape-stats", nargs="+", required=True, help="one JSON per scrape run; counters are summed")
    ap.add_argument("--dedup-stats", required=True)
    ap.add_argument("--cutoff", help="override YYYY-MM-DD when the model card gives none")
    args = ap.parse_args()

    if args.cutoff:
        cutoff, sentence, final_url = dt.date.fromisoformat(args.cutoff), "override via --cutoff", MODEL_CARD_URL
    else:
        cutoff, sentence, final_url = read_cutoff()
    df = assign_splits(pd.read_parquet(args.src), cutoff)
    out = df[SCHEMA].sort_values("doc_id")
    out.to_parquet(args.out, index=False)
    report = build_report(
        out,
        cutoff,
        sentence,
        MODEL_CARD_URL,
        final_url,
        merge_stats([json.loads(Path(p).read_text()) for p in args.scrape_stats]),
        json.loads(Path(args.dedup_stats).read_text()),
    )
    Path(args.report).write_text(report)


if __name__ == "__main__":
    main()
