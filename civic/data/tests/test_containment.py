import pandas as pd

from civic.data import containment

BASE = " ".join(f"word{i}" for i in range(400))


def test_a_page_held_inside_a_longer_training_page_is_caught():
    docs = pd.DataFrame(
        [
            {"doc_id": "t", "split": "test", "text_en": BASE},
            {"doc_id": "a", "split": "train", "text_en": BASE + " " + " ".join(f"appendix{i}" for i in range(120))},
            {"doc_id": "v", "split": "val", "text_en": " ".join(f"other{i}" for i in range(300))},
        ]
    )
    report = containment.audit(docs).set_index("doc_id")
    assert report.loc["t", "max_containment"] == 1.0 and report.loc["t", "closest_doc_id"] == "a"
    assert report.loc["v", "max_containment"] == 0.0


def test_main_drops_only_test_prompts_over_the_threshold(tmp_path):
    docs = pd.DataFrame(
        [
            {"doc_id": "t", "split": "test", "text_en": BASE},
            {"doc_id": "u", "split": "test", "text_en": " ".join(f"fresh{i}" for i in range(300))},
            {"doc_id": "a", "split": "train", "text_en": BASE + " tail words here"},
        ]
    )
    docs.to_parquet(tmp_path / "docs.parquet")
    prompts = pd.DataFrame(
        [{"prompt_id": f"{d}-es", "doc_id": d, "split": s} for d, s in [("t", "test"), ("u", "test"), ("a", "train")]]
    )
    prompts.to_parquet(tmp_path / "prompts.parquet")
    containment.main(
        ["--docs", str(tmp_path / "docs.parquet"), "--prompts", str(tmp_path / "prompts.parquet"),
         "--out-prompts", str(tmp_path / "kept.parquet"), "--report", str(tmp_path / "report.json")]
    )  # fmt: skip
    assert sorted(pd.read_parquet(tmp_path / "kept.parquet")["doc_id"]) == ["a", "u"]
