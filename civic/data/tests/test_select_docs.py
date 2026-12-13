"""Checks of the document selection: the per-jurisdiction train cap, untouched val and test, and a stable choice."""

import pandas as pd

from civic.data.select_docs import select_documents


def docs_frame() -> pd.DataFrame:
    rows = [{"doc_id": f"f{i:02d}", "jurisdiction": "federal", "split": "train"} for i in range(5)]
    rows += [{"doc_id": f"h{i:02d}", "jurisdiction": "howard_county", "split": "train"} for i in range(2)]
    rows += [{"doc_id": "v01", "jurisdiction": "federal", "split": "val"}]
    rows += [{"doc_id": f"t{i:02d}", "jurisdiction": "federal", "split": "test"} for i in range(4)]
    return pd.DataFrame(rows).sample(frac=1, random_state=7)


def test_train_is_capped_per_jurisdiction_and_val_test_are_kept_whole():
    kept = select_documents(docs_frame(), train_per_jurisdiction=3)
    train = kept[kept["split"] == "train"]
    assert sorted(train[train["jurisdiction"] == "federal"]["doc_id"]) == ["f00", "f01", "f02"]
    assert sorted(train[train["jurisdiction"] == "howard_county"]["doc_id"]) == ["h00", "h01"]
    assert sorted(kept[kept["split"] == "test"]["doc_id"]) == ["t00", "t01", "t02", "t03"]
    assert kept[kept["split"] == "val"]["doc_id"].tolist() == ["v01"]


def test_the_choice_does_not_depend_on_row_order():
    frame = docs_frame()
    first = select_documents(frame, 2)["doc_id"].tolist()
    second = select_documents(frame.sample(frac=1, random_state=3), 2)["doc_id"].tolist()
    assert first == second
