"""Cross-language normalization of the dates and amounts an answer states, in English, Spanish or Chinese, so a reader's
answer and an English reference compare as values; plus the plain-text form two answers compare in otherwise."""

import re
import string
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal

NumericDateOrder = Literal["mdy", "dmy"]

_MONTHS = {
    **dict.fromkeys(("january", "jan", "enero", "ene"), 1),
    **dict.fromkeys(("february", "feb", "febrero"), 2),
    **dict.fromkeys(("march", "mar", "marzo"), 3),
    **dict.fromkeys(("april", "apr", "abril", "abr"), 4),
    **dict.fromkeys(("may", "mayo"), 5),
    **dict.fromkeys(("june", "jun", "junio"), 6),
    **dict.fromkeys(("july", "jul", "julio"), 7),
    **dict.fromkeys(("august", "aug", "agosto", "ago"), 8),
    **dict.fromkeys(("september", "sep", "sept", "septiembre", "setiembre"), 9),
    **dict.fromkeys(("october", "oct", "octubre"), 10),
    **dict.fromkeys(("november", "nov", "noviembre"), 11),
    **dict.fromkeys(("december", "dec", "diciembre", "dic"), 12),
}
# Longest first, so "septiembre" is never read as "sep".
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
# Text is NFKC-normalized first, which turns the Spanish ordinal "º" into "o".
_ORDINAL = r"(?:\.?o|°|ro|st|nd|rd|th)?"
_CN_DIGITS = {
    "〇": 0,
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "兩": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}
_CN_SECTIONS = {"万": 10**4, "萬": 10**4, "亿": 10**8, "億": 10**8}
_CN_NUMERAL = "[" + "".join(_CN_DIGITS) + "".join(_CN_UNITS) + "".join(_CN_SECTIONS) + "]"
_CN_DATE_PART = "[0-9" + "".join(_CN_DIGITS) + "十]"

# Most specific first: a later pattern's match overlapping an earlier one's is skipped.
_DATE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (kind, re.compile(pattern, re.IGNORECASE))
    for kind, pattern in (
        ("ymd", r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)"),
        (
            "cn",
            rf"(?:({_CN_DATE_PART}{{2,4}})\s*年\s*)?({_CN_DATE_PART}{{1,3}})\s*月"
            rf"(?:\s*({_CN_DATE_PART}{{1,3}})\s*[日号號])?",
        ),
        (
            "day_month",
            rf"(?<![\d.,])(\d{{1,2}}){_ORDINAL}\s+(?:de\s+)?({_MONTH})\b\.?(?:,?\s+(?:de\s+|del\s+)?(\d{{4}}))?",
        ),
        ("month_day", rf"\b({_MONTH})\b\.?\s+(\d{{1,2}})(?!\d)(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?"),
        ("month_year", rf"\b({_MONTH})\b\.?,?\s+(?:de\s+|del\s+)?(\d{{4}})(?!\d)"),
        ("numeric", r"(?<![\d.,])(\d{1,2})[/-](\d{1,2})[/-](\d{4}|\d{2})(?![\d/])"),
    )
)

_NUMBER = r"\d{1,3}(?:[,. ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?"
_SCALES = {
    "mil millones": Decimal(10) ** 9,
    "millones": Decimal(10) ** 6,
    "millón": Decimal(10) ** 6,
    "millon": Decimal(10) ** 6,
    "million": Decimal(10) ** 6,
    "billones": Decimal(10) ** 12,
    "billón": Decimal(10) ** 12,
    "billon": Decimal(10) ** 12,
    "billion": Decimal(10) ** 9,
    "thousand": Decimal(10) ** 3,
    "mil": Decimal(10) ** 3,
    "千万": Decimal(10) ** 7,
    "百万": Decimal(10) ** 6,
    "万": Decimal(10) ** 4,
    "萬": Decimal(10) ** 4,
    "亿": Decimal(10) ** 8,
    "億": Decimal(10) ** 8,
    "千": Decimal(10) ** 3,
}
_SCALE = "|".join(re.escape(word) for word in sorted(_SCALES, key=len, reverse=True))
_CURRENCY_AFTER = r"dólares|dolares|dólar|dolar|dollars?|usd|美元|美金|元|块"
_PERCENT_AFTER = r"%|percent|per\s+cent|por\s+ciento|por\s+cien"
_AMOUNT = re.compile(
    rf"(?P<currency_before>us\$|\$|usd)?\s*(?P<percent_before>百分之)?\s*"
    rf"(?:(?P<number>{_NUMBER})(?:\s*(?P<scale>{_SCALE})(?![a-záéíóúñ]))?|(?P<cn_number>{_CN_NUMERAL}+))"
    rf"\s*(?:(?:de\s+)?(?P<currency_after>{_CURRENCY_AFTER})|(?P<percent_after>{_PERCENT_AFTER}))?",
    re.IGNORECASE,
)
_GROUPED_COMMA = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?")
_GROUPED_DOT = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?")
_GROUPED_SPACE = re.compile(r"\d{1,3}(?: \d{3})+(?:[.,]\d+)?")

_PUNCTUATION = str.maketrans(dict.fromkeys(string.punctuation + "，。、；：？！“”‘’（）《》「」【】¿¡", " "))


@dataclass(frozen=True)
class CalendarDate:
    """A date as stated: a missing year or day is ``None`` (``"January 2026"``, ``"1月15日"``)."""

    year: int | None
    month: int
    day: int | None

    def agrees_with(self, other: "CalendarDate") -> bool:
        """Month and day equal; a year stated on one side only does not contradict the other."""
        years_agree = self.year is None or other.year is None or self.year == other.year
        return self.month == other.month and self.day == other.day and years_agree


@dataclass(frozen=True)
class Amount:
    """A number with its unit, ``"usd"``, ``"percent"`` or ``None`` when the text names none."""

    value: Decimal
    unit: str | None

    def agrees_with(self, other: "Amount") -> bool:
        """Equal values; a unit stated on one side only does not contradict the other."""
        units_agree = self.unit is None or other.unit is None or self.unit == other.unit
        return self.value == other.value and units_agree


def normalize_text(text: str) -> str:
    """NFKC, casefolded, punctuation to spaces and whitespace collapsed."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().translate(_PUNCTUATION).split())


def chinese_numeral_value(text: str) -> int | None:
    """The value of a Chinese numeral (``一千二百`` 1200, ``十二万`` 120000, ``两亿`` 2e8), ``None`` when malformed."""
    total, section, digit = 0, 0, None
    for char in text:
        if char in _CN_DIGITS:
            if digit is not None and digit != 0:
                return None
            digit = _CN_DIGITS[char]
        elif char in _CN_UNITS:
            section += (1 if digit is None else digit) * _CN_UNITS[char]
            digit = None
        elif char in _CN_SECTIONS:
            section += digit or 0
            if section == 0:
                return None
            total += section * _CN_SECTIONS[char]
            section, digit = 0, None
        else:
            return None
    return total + section + (digit or 0)


def _calendar_date(year: int | None, month: int | None, day: int | None) -> CalendarDate | None:
    if month is None or not 1 <= month <= 12 or (day is not None and not 1 <= day <= 31):
        return None
    if year is not None and year < 100:
        year += 2000
    return CalendarDate(year, month, day)


def _optional_int(text: str | None) -> int | None:
    return None if text is None else int(text)


def _cn_date_part(text: str | None) -> int | None:
    """A year spelled digit by digit (``二〇二六``) or a small Chinese or Arabic number (``十五``, ``15``)."""
    if text is None:
        return None
    if text.isdigit():
        return int(text)
    if len(text) == 4 and all(char in _CN_DIGITS for char in text):
        return int("".join(str(_CN_DIGITS[char]) for char in text))
    return chinese_numeral_value(text)


def _numeric_date(first: int, second: int, year: int, order: NumericDateOrder) -> CalendarDate | None:
    """``first/second/year``: a part above 12 is the day; otherwise ``order`` decides."""
    if first > 12 >= second:
        return _calendar_date(year, second, first)
    if second > 12 >= first or order == "mdy":
        return _calendar_date(year, first, second)
    return _calendar_date(year, second, first)


def _date_from(kind: str, groups: tuple[str | None, ...], order: NumericDateOrder) -> CalendarDate | None:
    if kind == "ymd":
        return _calendar_date(int(groups[0]), int(groups[1]), int(groups[2]))
    if kind == "cn":
        return _calendar_date(_cn_date_part(groups[0]), _cn_date_part(groups[1]), _cn_date_part(groups[2]))
    if kind == "day_month":
        return _calendar_date(_optional_int(groups[2]), _MONTHS[groups[1].casefold()], int(groups[0]))
    if kind == "month_day":
        return _calendar_date(_optional_int(groups[2]), _MONTHS[groups[0].casefold()], int(groups[1]))
    if kind == "month_year":
        return _calendar_date(int(groups[1]), _MONTHS[groups[0].casefold()], None)
    return _numeric_date(int(groups[0]), int(groups[1]), int(groups[2]), order)


def _scan_dates(text: str, order: NumericDateOrder) -> tuple[list[CalendarDate], list[tuple[int, int]]]:
    """The dates of NFKC ``text`` and the spans they were read from."""
    dates: list[CalendarDate] = []
    taken: list[tuple[int, int]] = []
    for kind, pattern in _DATE_PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span()
            if start == end or any(start < taken_end and taken_start < end for taken_start, taken_end in taken):
                continue
            date = _date_from(kind, match.groups(), order)
            if date is not None:
                dates.append(date)
                taken.append((start, end))
    return dates, taken


def _unique[T](values: Iterable[T]) -> list[T]:
    return list(dict.fromkeys(values))


def extract_dates(text: str, numeric_order: NumericDateOrder = "mdy") -> list[CalendarDate]:
    """Every date the text states, once each. ``numeric_order`` reads an all-numeric ``a/b/yyyy`` whose parts could each
    be a month (``01/02/2026``)."""
    dates, _ = _scan_dates(unicodedata.normalize("NFKC", text), numeric_order)
    return _unique(dates)


def _parse_number(text: str) -> Decimal | None:
    """English (``1,200.50``), Spanish (``1.200,50``) and space grouping; a separator followed by exactly three digits
    after a 1-3 digit head is grouping (``1.200`` is 1200)."""
    if _GROUPED_COMMA.fullmatch(text):
        text = text.replace(",", "")
    elif _GROUPED_DOT.fullmatch(text):
        text = text.replace(".", "").replace(",", ".")
    elif _GROUPED_SPACE.fullmatch(text):
        text = text.replace(" ", "").replace(",", ".")
    else:
        text = text.replace(",", ".")
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def _amount_from(match: re.Match[str]) -> Amount | None:
    groups = match.groupdict()
    has_percent = bool(groups["percent_before"] or groups["percent_after"])
    if groups["cn_number"] is not None:
        # A bare Chinese numeral is prose ("一个", "第一"); it counts only beside a unit.
        if groups["currency_after"] is None and not has_percent:
            return None
        whole = chinese_numeral_value(groups["cn_number"])
        if whole is None:
            return None
        value = Decimal(whole)
    else:
        number = _parse_number(groups["number"])
        if number is None:
            return None
        value = number * (_SCALES[groups["scale"].casefold()] if groups["scale"] else 1)
    if has_percent:
        unit = "percent"
    elif groups["currency_before"] or groups["currency_after"]:
        unit = "usd"
    else:
        unit = None
    return Amount(value.normalize(), unit)


def extract_amounts(text: str) -> list[Amount]:
    """Every amount the text states outside its dates, once each: US dollars, percents or bare numbers, with English,
    Spanish and Chinese grouping, scale words and Chinese numerals."""
    text = unicodedata.normalize("NFKC", text)
    _, date_spans = _scan_dates(text, "mdy")
    for start, end in date_spans:
        text = text[:start] + " " * (end - start) + text[end:]
    return _unique(amount for match in _AMOUNT.finditer(text) if (amount := _amount_from(match)) is not None)


def values_agree[V: (CalendarDate, Amount)](reference: Iterable[V], candidate: Iterable[V]) -> bool:
    """Every reference value is stated, in agreement, among the candidate's; the candidate may state more."""
    stated = list(candidate)
    return all(any(value.agrees_with(other) for other in stated) for value in reference)
