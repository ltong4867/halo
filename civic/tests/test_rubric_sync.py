"""Each readability rubric holds the five requirements the judge returns a verdict on, one per line."""

import re
from pathlib import Path

import pytest

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "civic"
LANGUAGES = ("es", "zh")
REQUIREMENTS_PER_LANGUAGE = 5


def rubric_lines(language: str) -> list[str]:
    """The eval harness's reading: one requirement per non-blank line, ``#`` lines are comments, list markers off."""
    lines = (CONFIGS / f"readability_{language}.txt").read_text(encoding="utf-8").splitlines()
    kept = [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]
    return [re.sub(r"^(?:[-*•]|\d+[.)])\s*", "", line) for line in kept]


@pytest.mark.parametrize("language", LANGUAGES)
def test_each_rubric_holds_five_requirements(language):
    assert len(rubric_lines(language)) == REQUIREMENTS_PER_LANGUAGE
