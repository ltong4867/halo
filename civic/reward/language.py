"""The language gate: how much of a rewrite is in its target language, Simplified Chinese (``zh``) by its share of
Simplified Han letters, Spanish (``es``) by its share of Spanish function words against English ones."""

import re
from dataclasses import dataclass

# Thresholds of the gate: the share at or above which a rewrite counts as written in its target language.
ZH_MIN_SIMPLIFIED_SHARE = 0.6
# Most Han letters read alike in both scripts, so a Traditional rewrite shows only in its Traditional-only forms.
ZH_MAX_TRADITIONAL_SHARE = 0.05
ES_MIN_FUNCTION_WORD_SHARE = 0.8
# A Spanish rewrite is also written in Latin letters, and says enough to identify.
ES_MIN_LATIN_SHARE = 0.9
ES_MIN_FUNCTION_WORDS = 5

_HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
_LATIN = re.compile(r"[a-zA-ZÀ-ɏ]")
_WORD = re.compile(r"[a-záéíóúüñ]+")
# Traditional forms whose Simplified form differs: a Traditional rewrite is not the Simplified one asked for.
_TRADITIONAL_ONLY = frozenset(
    "們這個國來時會說對發開關與為還學過電車門長見問題機點經從應頭實體當給變讓認議處義業權區縣請記費稅證歷場線網頁"
    "聯絡資訊項規則務總統選舉醫險協隨辦補貼價條傳報導兒親東書買賣錢銀單號碼員動態負責準備術層計確種類級顯齡屬戶際"
    "環護療檢驗鄉鎮濟節華頓樣麼裡後臺灣語話讀寫聽間幫歲歡簽屆齊構圖聲擇標優額稱須續訂註冊狀況願參獲獎勵損壞災難緊"
    "係違罰審許執駕駛雙於並將進產現無數結設劃錄該預約繳納據歸職誰幾遞郵庫週聞習練氣質"
)
# Disjoint by construction: words both languages spell alike ("a", "no", "me", "son") identify neither.
_SPANISH_WORD_LIST = (
    "de la que el en y los se del las un por con una su para es al lo como más pero sus le ha si sin sobre este ya entre "
    "cuando todo esta ser dos también fue había muy hasta desde está porque qué sólo solo han hay vez puede todos así "
    "nos ni tiene él uno donde bien mismo ese ahora cada otro después otros aunque esa eso hace otra durante siempre "
    "tanto ella usted ustedes debe deben pueden puede según menos estos estas ante bajo hacia sea mediante cuál "
    "cómo dónde quién"
)
_ENGLISH_WORD_LIST = (
    "the and of to in is you that it for are with as on be this your or by from have will can not if an at must which "
    "their they we our all any more should been these those who what when where how also would there about into than "
    "other only its after before under such each was were do does"
)
_SPANISH_WORDS = frozenset(_SPANISH_WORD_LIST.split())
_ENGLISH_WORDS = frozenset(_ENGLISH_WORD_LIST.split())


@dataclass(frozen=True)
class LanguageVerdict:
    """``share`` is the target-language measure the gate thresholds; ``ok`` whether the rewrite passes."""

    share: float
    ok: bool


def _zh_verdict(text: str) -> LanguageVerdict:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return LanguageVerdict(0.0, False)
    han = [char for char in letters if _HAN.match(char)]
    traditional = sum(1 for char in han if char in _TRADITIONAL_ONLY)
    share = (len(han) - traditional) / len(letters)
    mostly_simplified = traditional <= ZH_MAX_TRADITIONAL_SHARE * len(han)
    return LanguageVerdict(share, share >= ZH_MIN_SIMPLIFIED_SHARE and mostly_simplified)


def _es_verdict(text: str) -> LanguageVerdict:
    letters = [char for char in text if char.isalpha()]
    words = _WORD.findall(text.casefold())
    spanish = sum(1 for word in words if word in _SPANISH_WORDS)
    english = sum(1 for word in words if word in _ENGLISH_WORDS)
    if not letters or not spanish + english:
        return LanguageVerdict(0.0, False)
    share = spanish / (spanish + english)
    latin_share = sum(1 for char in letters if _LATIN.match(char)) / len(letters)
    ok = share >= ES_MIN_FUNCTION_WORD_SHARE and latin_share >= ES_MIN_LATIN_SHARE and spanish >= ES_MIN_FUNCTION_WORDS
    return LanguageVerdict(share, ok)


_VERDICTS = {"es": _es_verdict, "zh": _zh_verdict}
SUPPORTED_LANGUAGES = tuple(_VERDICTS)


def assess_language(text: str, target_lang: str) -> LanguageVerdict:
    """Raises ``ValueError`` on a language the gate does not know."""
    if target_lang not in _VERDICTS:
        raise ValueError(f"target_lang {target_lang!r} is not one of {SUPPORTED_LANGUAGES}")
    return _VERDICTS[target_lang](text)
