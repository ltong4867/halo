"""Checks of the document selection: the per-jurisdiction train cap, the per-host val and test caps, and a stable
choice."""

import pandas as pd

from civic.data.select_docs import select_documents


def row(doc_id, jurisdiction, split, host="a.gov"):
    return {"doc_id": doc_id, "jurisdiction": jurisdiction, "split": split, "url": f"https://{host}/{doc_id}"}


def docs_frame() -> pd.DataFrame:
    rows = [row(f"f{i:02d}", "federal", "train") for i in range(5)]
    rows += [row(f"h{i:02d}", "howard_county", "train") for i in range(2)]
    rows += [row("v01", "federal", "val")]
    rows += [row(f"t{i:02d}", "federal", "test", host="a.gov") for i in range(4)]
    rows += [row(f"u{i:02d}", "maryland", "test", host="b.gov") for i in range(2)]
    return pd.DataFrame(rows).sample(frac=1, random_state=7)


def test_train_is_capped_per_jurisdiction_and_held_out_splits_per_host():
    kept = select_documents(docs_frame(), train_per_jurisdiction=3, eval_per_host={"val": 5, "test": 3})
    train = kept[kept["split"] == "train"]
    assert sorted(train[train["jurisdiction"] == "federal"]["doc_id"]) == ["f00", "f01", "f02"]
    assert sorted(train[train["jurisdiction"] == "howard_county"]["doc_id"]) == ["h00", "h01"]
    assert sorted(kept[kept["split"] == "test"]["doc_id"]) == ["t00", "t01", "t02", "u00", "u01"]
    assert kept[kept["split"] == "val"]["doc_id"].tolist() == ["v01"]


def test_the_choice_does_not_depend_on_row_order():
    frame = docs_frame()
    caps = {"val": 1, "test": 2}
    first = select_documents(frame, 2, caps)["doc_id"].tolist()
    second = select_documents(frame.sample(frac=1, random_state=3), 2, caps)["doc_id"].tolist()
    assert first == second
