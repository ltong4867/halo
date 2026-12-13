"""Cross-language date and amount normalization: an English reference and a Spanish or Chinese answer agree exactly
when they state the same value, and disagree when one digit differs."""

from decimal import Decimal

import pytest

from civic.reward.normalization import (
    Amount,
    CalendarDate,
    chinese_numeral_value,
    extract_amounts,
    extract_dates,
    normalize_text,
    values_agree,
)

JAN_15_2026 = CalendarDate(2026, 1, 15)


@pytest.mark.parametrize(
    ("text", "order", "expected"),
    [
        ("January 15, 2026", "mdy", JAN_15_2026),
        ("Jan. 15, 2026", "mdy", JAN_15_2026),
        ("15 January 2026", "mdy", JAN_15_2026),
        ("15 de enero de 2026", "dmy", JAN_15_2026),
        ("el 15 de enero del 2026", "dmy", JAN_15_2026),
        ("2026年1月15日", "mdy", JAN_15_2026),
        ("2026年1月15号", "mdy", JAN_15_2026),
        ("二〇二六年一月十五日", "mdy", JAN_15_2026),
        ("2026-01-15", "mdy", JAN_15_2026),
        ("1/15/2026", "mdy", JAN_15_2026),
        ("15/01/2026", "dmy", JAN_15_2026),
        ("15/01/2026", "mdy", JAN_15_2026),  # 15 cannot be a month, whatever the order
        ("1º de marzo de 2026", "dmy", CalendarDate(2026, 3, 1)),
        ("septiembre de 2026", "dmy", CalendarDate(2026, 9, None)),
        ("1月15日", "mdy", CalendarDate(None, 1, 15)),
    ],
)
def test_dates_read_alike_across_languages(text, order, expected):
    assert extract_dates(text, order) == [expected]


def test_an_ambiguous_numeric_date_follows_the_language_order():
    assert extract_dates("02/03/2026", "mdy") == [CalendarDate(2026, 2, 3)]
    assert extract_dates("02/03/2026", "dmy") == [CalendarDate(2026, 3, 2)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$1,200", Amount(Decimal(1200), "usd")),
        ("1200美元", Amount(Decimal(1200), "usd")),
        ("1,200 dólares", Amount(Decimal(1200), "usd")),
        ("1.200 dólares", Amount(Decimal(1200), "usd")),
        ("US$1.200,50", Amount(Decimal("1200.50"), "usd")),
        ("$1,200.50", Amount(Decimal("1200.50"), "usd")),
        ("一千二百美元", Amount(Decimal(1200), "usd")),
        ("0.12万美元", Amount(Decimal(1200), "usd")),
        ("$1.5 million", Amount(Decimal(1_500_000), "usd")),
        ("1,5 millones de dólares", Amount(Decimal(1_500_000), "usd")),
        ("150万美元", Amount(Decimal(1_500_000), "usd")),
        ("3 mil millones de dólares", Amount(Decimal(3_000_000_000), "usd")),
        ("5 mil dólares", Amount(Decimal(5000), "usd")),
        ("5 000 dólares", Amount(Decimal(5000), "usd")),
        ("5%", Amount(Decimal(5), "percent")),
        ("5 por ciento", Amount(Decimal(5), "percent")),
        ("百分之五", Amount(Decimal(5), "percent")),
    ],
)
def test_amounts_read_alike_across_languages(text, expected):
    assert [(amount.value, amount.unit) for amount in extract_amounts(text)] == [(expected.value, expected.unit)]


def test_a_spanish_date_agrees_with_its_english_reference_and_a_wrong_day_does_not():
    reference = extract_dates("Apply by January 15, 2026.", "mdy")
    assert values_agree(reference, extract_dates("Presente la solicitud antes del 15 de enero de 2026.", "dmy"))
    assert values_agree(reference, extract_dates("请在2026年1月15日前申请。", "mdy"))
    assert not values_agree(reference, extract_dates("antes del 16 de enero de 2026", "dmy"))
    assert not values_agree(reference, extract_dates("2027年1月15日", "mdy"))


def test_a_year_stated_on_one_side_only_does_not_contradict():
    assert values_agree(extract_dates("January 15, 2026"), extract_dates("1月15日"))
    assert not values_agree(extract_dates("January 15, 2026"), extract_dates("enero de 2026", "dmy"))


def test_amounts_agree_across_languages_and_differ_on_value_or_unit():
    reference = extract_amounts("The fee is $1,200.")
    assert values_agree(reference, extract_amounts("La tarifa es de 1.200 dólares."))
    assert values_agree(reference, extract_amounts("费用为1200美元。"))
    assert values_agree(reference, extract_amounts("1200"))  # no unit stated: not a contradiction
    assert not values_agree(reference, extract_amounts("La tarifa es de 1.300 dólares."))
    assert not values_agree(extract_amounts("5%"), extract_amounts("5 dólares"))


def test_dates_are_not_read_as_amounts():
    assert extract_amounts("Pay $50 by January 15, 2026.") == [Amount(Decimal(50), "usd")]


def test_a_bare_chinese_numeral_is_prose_not_an_amount():
    assert extract_amounts("一个人可以申请第一次补助") == []


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("十五", 15),
        ("二十", 20),
        ("一千零五", 1005),
        ("十二万", 120_000),
        ("三百万", 3_000_000),
        ("两亿", 200_000_000),
    ],
)
def test_chinese_numerals(text, value):
    assert chinese_numeral_value(text) == value


def test_normalize_text_ignores_case_punctuation_and_width():
    assert normalize_text("  (410) 313-2350. ") == normalize_text("（410）313 2350")
    assert normalize_text("Howard County, MD") == "howard county md"
