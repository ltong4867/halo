"""The language gate passes a rewrite in its target language and script, and fails English, the other target
language, and Traditional Chinese."""

import pytest

from civic.reward.language import ZH_MIN_SIMPLIFIED_SHARE, assess_language

SPANISH = (
    "Usted debe presentar la solicitud antes del 15 de enero de 2026. Si tiene preguntas, llame a la oficina del "
    "condado. La oficina puede ayudarle con su caso y con los documentos que necesita para la solicitud."
)
ENGLISH = (
    "You must file the application by January 15, 2026. If you have questions, call the county office. The office "
    "can help you with your case and with the documents that you need for the application."
)
SIMPLIFIED = "您必须在2026年1月15日之前提交申请。如有问题，请致电县政府办公室。办公室可以帮助您准备所需的文件。"
TRADITIONAL = "您必須在2026年1月15日之前提交申請。如有問題，請致電縣政府辦公室。辦公室可以幫助您準備所需的文件。"


def test_simplified_chinese_passes():
    verdict = assess_language(SIMPLIFIED, "zh")
    assert verdict.ok and verdict.share == pytest.approx(1.0)


def test_traditional_chinese_fails_the_simplified_gate():
    assert not assess_language(TRADITIONAL, "zh").ok


def test_english_and_spanish_fail_the_chinese_gate():
    assert assess_language(ENGLISH, "zh").share == 0.0
    assert not assess_language(SPANISH, "zh").ok


def test_mostly_english_with_some_chinese_falls_below_the_share():
    mixed = ENGLISH + " " + SIMPLIFIED[:20]
    verdict = assess_language(mixed, "zh")
    assert verdict.share < ZH_MIN_SIMPLIFIED_SHARE and not verdict.ok


def test_spanish_passes_and_english_or_chinese_fail_the_spanish_gate():
    assert assess_language(SPANISH, "es").ok
    assert not assess_language(ENGLISH, "es").ok
    assert not assess_language(SIMPLIFIED, "es").ok


def test_spanish_with_english_sentences_left_in_fails():
    assert not assess_language(SPANISH + " " + ENGLISH, "es").ok


def test_an_unknown_language_raises():
    with pytest.raises(ValueError, match="target_lang"):
        assess_language(SPANISH, "hi")
