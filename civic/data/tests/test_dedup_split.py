"""Checks of near-duplicate recall, cluster-aware test dates and split rules that do not depend on other pages."""

import random

import pandas as pd

from civic.data.dedup import cluster_ids, deduplicate, shingles
from civic.data.split import assign_splits

CUTOFF = pd.Timestamp("2025-01-31").date()


def near_copy(rng, n_words=400, n_edits=10):
    words = [f"w{rng.randrange(10**9)}" for _ in range(n_words)]
    copy = list(words)
    for i in rng.sample(range(n_words), n_edits):
        copy[i] = f"x{rng.randrange(10**9)}"
    return " ".join(words), " ".join(copy)


def jaccard(a, b):
    sa, sb = shingles(a), shingles(b)
    return len(sa & sb) / len(sa | sb)


def test_every_pair_just_above_the_threshold_is_merged():
    rng = random.Random(0)
    candidates = (near_copy(rng, n_edits=9) for _ in range(400))
    pairs = [pair for pair in candidates if 0.8 <= jaccard(*pair) < 0.85][:40]
    assert len(pairs) == 40
    roots = cluster_ids([t for pair in pairs for t in pair])
    assert all(roots[2 * i] == roots[2 * i + 1] for i in range(len(pairs)))
    assert len(set(roots)) == len(pairs)


def page(doc_id, text, published, source, fetched="2026-12-13T20:00:00+00:00", n_tokens=500):
    return {
        "doc_id": doc_id,
        "jurisdiction": "federal",
        "text_en": text,
        "n_tokens": n_tokens,
        "published_date": published,
        "published_date_source": source,
        "fetched_at": fetched,
    }


def test_a_later_copy_of_older_content_never_enters_test():
    original, copy = near_copy(random.Random(1))
    frame = pd.DataFrame(
        [page("old", original, "2024-05-01", "meta"), page("new", copy, "2025-06-01", "meta", n_tokens=900)]
    )
    kept = deduplicate(frame)
    assert kept["doc_id"].tolist() == ["new"]
    assert assign_splits(kept, CUTOFF)["split"].tolist() != ["test"]


def test_test_needs_a_meta_date_after_the_cutoff_and_not_after_the_fetch():
    rows = [
        page("meta_ok", "a", "2025-06-01", "meta"),
        page("visible", "b", "2025-06-01", "visible"),
        page("future", "c", "2026-12-31", "meta"),
        page("before", "d", "2025-01-15", "meta"),
    ]
    frame = pd.DataFrame(rows)
    frame["cluster_first_meta_date"] = pd.to_datetime(frame["published_date"]).where(
        frame["published_date_source"] == "meta"
    )
    splits = assign_splits(frame, CUTOFF).set_index("doc_id")["split"]
    assert splits["meta_ok"] == "test"
    assert {splits["visible"], splits["future"], splits["before"]} <= {"train", "val"}


def test_a_page_keeps_its_split_when_other_pages_are_removed():
    rows = [page(f"{i:040x}", "t", None, "none") for i in range(300)]
    frame = pd.DataFrame(rows)
    frame["cluster_first_meta_date"] = pd.NaT
    full = assign_splits(frame, CUTOFF).set_index("doc_id")["split"]
    assert 0 < (full == "val").sum() < 300
    subset = assign_splits(frame.iloc[::3], CUTOFF).set_index("doc_id")["split"]
    assert subset.equals(full.loc[subset.index])
