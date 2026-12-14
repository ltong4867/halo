"""Unit tests for civic.publish.publish_hf (CPU, no network)."""

from __future__ import annotations

from pathlib import Path
from typing import get_args
from unittest.mock import MagicMock, patch

import pytest

from civic.publish import publish_hf
from civic.publish.publish_hf import CardKind, Kind, build_card, main, parse_fills, publish, validate_folder

MODEL_FILLS = {
    "arm": "grpo-base",
    "dataset_repo": "owner/civic-data",
    "results_table": "| lang | score |\n|---|---|\n| es | 0.92 |",
    "code_url": "https://github.com/owner/halo",
}
DATASET_FILLS = {"code_url": "https://github.com/owner/halo"}


def _first_body_line(card: str) -> str:
    parts = card.split("---", 2)
    assert len(parts) == 3, "card must begin with YAML front matter delimited by ---"
    for line in parts[2].splitlines():
        if line.strip():
            return line.strip()
    raise AssertionError("card body is empty")


def test_card_templates_keys_match_card_kind_literal():
    assert set(publish_hf.CARD_TEMPLATES) == set(get_args(CardKind))
    assert set(publish_hf.CARD_TEMPLATES) | {"space"} == set(get_args(Kind))


def test_unfilled_placeholders_raise_with_all_missing_keys(tmp_path: Path):
    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")
    with patch.object(publish_hf, "HfApi") as mock_api_cls, pytest.raises(ValueError) as exc_info:
        publish(kind="model", repo_id="owner/model", folder=tmp_path, fills={"arm": "grpo-base"})
    message = str(exc_info.value)
    for key in ("code_url", "dataset_repo", "results_table"):
        assert key in message
    assert "arm" not in message
    mock_api_cls.assert_not_called()


@pytest.mark.parametrize("filename", [".env", ".env.local", "secret.key", "cert.pem", "id_rsa", "id_rsa.pub"])
def test_folder_with_forbidden_file_is_refused(tmp_path: Path, filename: str):
    (tmp_path / "adapter_config.json").write_text("{}")
    nested = tmp_path / "sub"
    nested.mkdir()
    (nested / filename).write_text("secret")
    with patch.object(publish_hf, "HfApi") as mock_api_cls, pytest.raises(ValueError, match="forbidden file"):
        publish(kind="model", repo_id="owner/model", folder=tmp_path, fills=MODEL_FILLS)
    mock_api_cls.assert_not_called()


def test_folder_with_oversized_file_is_refused(tmp_path: Path):
    assert publish_hf.MAX_FILE_BYTES == 20 * 10**9
    (tmp_path / "weights.bin").write_bytes(b"0123456789")
    with pytest.raises(ValueError, match="exceeding limit"):
        validate_folder(tmp_path, max_file_bytes=5)


def test_dry_run_calls_no_hf_api_and_prints_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    (tmp_path / "adapter_config.json").write_text("{}")
    argv = ["--kind=model", "--repo-id=owner/civic-lora", f"--folder={tmp_path}", "--dry-run"]
    argv.extend(f"--fill={k}={v}" for k, v in MODEL_FILLS.items())
    with patch.object(publish_hf, "HfApi") as mock_api_cls:
        main(argv)
    mock_api_cls.assert_not_called()
    out = capsys.readouterr().out
    for expected in (
        "owner/civic-lora",
        "Visibility: private",
        "adapter_config.json",
        "README.md",
        "Halo Competition",
    ):
        assert expected in out
    assert not (tmp_path / "README.md").exists()


@pytest.mark.parametrize(("public", "expected_private"), [(False, True), (True, False)])
def test_model_upload_visibility_and_readme_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    public: bool,
    expected_private: bool,
):
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token")
    (tmp_path / "adapter_config.json").write_text("{}")
    mock_api = MagicMock()
    with patch.object(publish_hf, "HfApi", return_value=mock_api) as mock_api_cls:
        card = publish(kind="model", repo_id="owner/civic-lora", folder=tmp_path, fills=MODEL_FILLS, public=public)
    mock_api_cls.assert_called_once_with(token="hf_test_secret_token")
    mock_api.create_repo.assert_called_once_with(
        repo_id="owner/civic-lora", repo_type="model", private=expected_private, exist_ok=True
    )
    mock_api.update_repo_settings.assert_called_once_with(
        repo_id="owner/civic-lora", repo_type="model", private=expected_private
    )
    mock_api.upload_folder.assert_called_once_with(
        repo_id="owner/civic-lora", repo_type="model", folder_path=str(tmp_path), ignore_patterns=["README.md"]
    )
    mock_api.upload_file.assert_called_once_with(
        path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md", repo_id="owner/civic-lora", repo_type="model"
    )
    assert not (tmp_path / "README.md").exists()


def test_missing_hf_token_raises_without_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    (tmp_path / "civic_docs.parquet").write_bytes(b"data")
    with patch.object(publish_hf, "HfApi") as mock_api_cls, pytest.raises(RuntimeError, match="HF_TOKEN"):
        publish(kind="dataset", repo_id="owner/civic-data", folder=tmp_path, fills=DATASET_FILLS)
    mock_api_cls.assert_not_called()


@pytest.mark.parametrize(("kind", "fills"), [("model", MODEL_FILLS), ("dataset", DATASET_FILLS)])
def test_cards_first_body_line_mentions_halo_competition_and_no_judge_address(kind: Kind, fills: dict[str, str]):
    card = build_card(kind, fills)
    assert "Halo Competition" in _first_body_line(card)
    lowered = card.lower()
    for banned in ("dear reviewer", "dear judge", "dear grader", "note to reviewer", "note to judge", "graders"):
        assert banned not in lowered


def test_card_constants_contain_required_metadata():
    assert "license: gemma" in publish_hf.MODEL_CARD
    assert "base_model: google/gemma-4-26B-A4B-it" in publish_hf.MODEL_CARD
    assert "library_name: peft" in publish_hf.MODEL_CARD
    assert "license: other" in publish_hf.DATASET_CARD
    assert "anthropic/claude-sonnet-5.5" in publish_hf.DATASET_CARD
    assert "Jaccard 0.8" in publish_hf.DATASET_CARD


@pytest.mark.parametrize("bad_repo_id", ["no-owner", "owner/civic--data", "owner/bad.git"])
def test_invalid_repo_id_rejected_on_dry_run(tmp_path: Path, bad_repo_id: str):
    (tmp_path / "civic_docs.parquet").write_bytes(b"data")
    with pytest.raises(ValueError):
        publish(kind="dataset", repo_id=bad_repo_id, folder=tmp_path, fills=DATASET_FILLS, dry_run=True)


def test_unknown_fill_keys_raise_naming_keys():
    with pytest.raises(ValueError) as exc_info:
        build_card("dataset", {**DATASET_FILLS, "arm": "grpo-base", "extra_key": "1"})
    for key in ("arm", "extra_key"):
        assert key in str(exc_info.value)


def test_duplicate_fill_keys_raise_naming_keys():
    with pytest.raises(ValueError) as exc_info:
        parse_fills(["code_url=https://a", "code_url=https://b"])
    assert "code_url" in str(exc_info.value)


def test_filled_value_with_braces_appears_verbatim():
    table = "| col | note |\n|---|---|\n| {x} | }} |"
    card = build_card("model", {**MODEL_FILLS, "results_table": table})
    assert table in card


@pytest.mark.parametrize("missing_file", ["index.html", "README.md"])
def test_space_dry_run_missing_required_file_raises(tmp_path: Path, missing_file: str):
    if missing_file != "README.md":
        (tmp_path / "README.md").write_text("---\nsdk: static\n---\n\n# Results\n", encoding="utf-8")
    if missing_file != "index.html":
        (tmp_path / "index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")
    with patch.object(publish_hf, "HfApi") as mock_api_cls, pytest.raises(ValueError, match=missing_file):
        publish(kind="space", repo_id="owner/civic-space", folder=tmp_path, fills={}, dry_run=True)
    mock_api_cls.assert_not_called()


def test_space_dry_run_lists_files_and_makes_no_network_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    readme_text = "---\ntitle: Civic Space\nsdk: static\npinned: false\ntags: [halo-competition]\n---\n\nBody\n"
    (tmp_path / "README.md").write_text(readme_text, encoding="utf-8")
    (tmp_path / "index.html").write_text("<!DOCTYPE html><html><body>Hi</body></html>", encoding="utf-8")
    argv = ["--kind=space", "--repo-id=owner/civic-space", f"--folder={tmp_path}", "--dry-run"]
    with patch.object(publish_hf, "HfApi") as mock_api_cls:
        main(argv)
    mock_api_cls.assert_not_called()
    out = capsys.readouterr().out
    for expected in ("owner/civic-space (space)", "Visibility: private", "README.md", "index.html", "sdk: static"):
        assert expected in out


@pytest.mark.parametrize(("public", "expected_private"), [(False, True), (True, False)])
def test_space_upload_creates_static_space_and_uploads_folder_as_is(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    public: bool,
    expected_private: bool,
):
    monkeypatch.setenv("HF_TOKEN", "hf_space_secret_token")
    readme_text = "---\nsdk: static\n---\n\nSpace body\n"
    (tmp_path / "README.md").write_text(readme_text, encoding="utf-8")
    (tmp_path / "index.html").write_text("<html></html>", encoding="utf-8")
    mock_api = MagicMock()
    with patch.object(publish_hf, "HfApi", return_value=mock_api) as mock_api_cls:
        returned = publish(kind="space", repo_id="owner/civic-space", folder=tmp_path, fills={}, public=public)
    assert returned == readme_text
    mock_api_cls.assert_called_once_with(token="hf_space_secret_token")
    mock_api.create_repo.assert_called_once_with(
        repo_id="owner/civic-space",
        repo_type="space",
        space_sdk="static",
        private=expected_private,
        exist_ok=True,
    )
    mock_api.update_repo_settings.assert_called_once_with(
        repo_id="owner/civic-space", repo_type="space", private=expected_private
    )
    mock_api.upload_folder.assert_called_once_with(
        repo_id="owner/civic-space", repo_type="space", folder_path=str(tmp_path)
    )
    mock_api.upload_file.assert_not_called()


def test_space_rejects_fill_values(tmp_path: Path):
    (tmp_path / "README.md").write_text("---\nsdk: static\n---\n", encoding="utf-8")
    (tmp_path / "index.html").write_text("<html></html>", encoding="utf-8")
    with patch.object(publish_hf, "HfApi") as mock_api_cls, pytest.raises(ValueError, match="--fill"):
        publish(kind="space", repo_id="owner/civic-space", folder=tmp_path, fills={"code_url": "x"}, dry_run=True)
    mock_api_cls.assert_not_called()
