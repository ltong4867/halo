"""Grading a rewrite on its QA pairs: the reader answers every question from the rewrite alone; a date or amount answer
is compared as normalized values, anything else by exact text and then the reader's yes/no equivalence check."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

from civic.reward.normalization import (
    NumericDateOrder,
    extract_amounts,
    extract_dates,
    normalize_text,
    values_agree,
)
from civic.reward.reader import NOT_STATED, EquivalenceItem, Reader

AnswerType = Literal["date", "amount", "deadline", "condition", "contact", "other"]
ANSWER_TYPES: tuple[str, ...] = get_args(AnswerType)
# How a pair was decided, as ``QADetail.method`` records it.
MatchMethod = Literal["not_stated", "date", "amount", "exact", "equivalence"]

_NOT_STATED = normalize_text(NOT_STATED)
_DATE_TYPES = frozenset({"date", "deadline"})


@dataclass(frozen=True)
class QAPair:
    doc_id: str
    qid: str
    question: str
    answer: str
    answer_type: AnswerType


@dataclass(frozen=True)
class QADetail:
    qid: str
    reader_answer: str
    correct: bool
    method: MatchMethod


def match_by_rule(pair: QAPair, candidate: str, numeric_order: NumericDateOrder) -> tuple[bool, MatchMethod] | None:
    """The verdict on ``candidate`` where no model is needed, else ``None``. The reference is English, so its numeric
    dates read month first; ``numeric_order`` reads the candidate's."""
    text = normalize_text(candidate)
    if not text or text.startswith(_NOT_STATED):
        return False, "not_stated"
    if pair.answer_type in _DATE_TYPES:
        reference_dates, candidate_dates = extract_dates(pair.answer, "mdy"), extract_dates(candidate, numeric_order)
        if reference_dates and candidate_dates:
            return values_agree(reference_dates, candidate_dates), "date"
    if pair.answer_type == "amount":
        reference_amounts, candidate_amounts = extract_amounts(pair.answer), extract_amounts(candidate)
        if reference_amounts and candidate_amounts:
            return values_agree(reference_amounts, candidate_amounts), "amount"
    if text == normalize_text(pair.answer):
        return True, "exact"
    return None


async def grade_answers(
    reader: Reader,
    pairs: Sequence[QAPair],
    rewrite: str,
    numeric_order: NumericDateOrder,
    *,
    empty_means_not_stated: bool = False,
) -> tuple[list[QADetail], str]:
    """One detail per pair, in order, and the provider that served the reader; ``empty_means_not_stated`` as for
    :meth:`Reader.answer`. Raises :class:`~civic.reward.openrouter.ScorerCallError` when a reader call fails past its
    retries."""
    answered = await reader.answer(
        rewrite, [pair.question for pair in pairs], empty_means_not_stated=empty_means_not_stated
    )
    verdicts = [match_by_rule(pair, answer, numeric_order) for pair, answer in zip(pairs, answered.value, strict=True)]
    undecided = [index for index, verdict in enumerate(verdicts) if verdict is None]
    same: dict[int, bool] = {}
    if undecided:
        compared = await reader.equivalent(
            [EquivalenceItem(pairs[i].question, pairs[i].answer, answered.value[i]) for i in undecided]
        )
        same = dict(zip(undecided, compared.value, strict=True))
    details = [
        QADetail(pair.qid, answer, *(verdict if verdict is not None else (same[index], "equivalence")))
        for index, (pair, answer, verdict) in enumerate(zip(pairs, answered.value, verdicts, strict=True))
    ]
    return details, answered.provider
