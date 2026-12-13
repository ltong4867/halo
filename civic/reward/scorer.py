"""The faithfulness score of a rewrite: the share of its document's QA pairs the reader answers correctly from the
rewrite alone, 0 when the rewrite fails the language gate or the length guard, and no score when the reader could not
be reached."""

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from civic.reward.grading import ANSWER_TYPES, QADetail, QAPair, grade_answers
from civic.reward.language import SUPPORTED_LANGUAGES, assess_language
from civic.reward.normalization import NumericDateOrder
from civic.reward.openrouter import OpenRouterClient, ScorerCallError
from civic.reward.reader import Reader

logger = logging.getLogger(__name__)

# Least completion chars per source char before a rewrite counts as dropping content; Chinese packs more per char.
DEFAULT_MIN_LENGTH_RATIO = {"es": 0.25, "zh": 0.10}
# How a reader answer copied from a rewrite writes an all-numeric date.
_NUMERIC_DATE_ORDER: dict[str, NumericDateOrder] = {"es": "dmy", "zh": "mdy"}
_QA_FIELDS = ("doc_id", "qid", "question_en", "answer_en", "answer_type")


@dataclass(frozen=True)
class ScoreResult:
    """``score`` is ``None`` exactly when ``invalid_reason`` says why the rewrite could not be scored; it is 0 when
    ``lang_ok`` or ``length_ok`` is false. ``provider`` is the one that served the reader (``None``: no call made)."""

    score: float | None
    n_q: int
    n_correct: int
    lang_share: float
    lang_ok: bool
    length_ratio: float
    length_ok: bool
    details: tuple[QADetail, ...]
    provider: str | None
    invalid_reason: str | None

    def to_record(self) -> dict[str, Any]:
        """A JSON-ready copy."""
        record = asdict(self)
        record["details"] = [asdict(detail) for detail in self.details]
        return record


def load_qa(path: str | Path) -> dict[str, tuple[QAPair, ...]]:
    """QA pairs by ``doc_id`` from a JSONL file of ``doc_id, qid, question_en, answer_en, answer_type`` rows."""
    by_doc: dict[str, list[QAPair]] = {}
    with open(path, encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [field for field in _QA_FIELDS if not isinstance(row.get(field), str) or not row[field]]
            if missing:
                raise ValueError(f"{path}:{number}: QA row lacks non-empty string field(s) {missing}")
            if row["answer_type"] not in ANSWER_TYPES:
                raise ValueError(f"{path}:{number}: answer_type {row['answer_type']!r} is not one of {ANSWER_TYPES}")
            by_doc.setdefault(row["doc_id"], []).append(
                QAPair(row["doc_id"], row["qid"], row["question_en"], row["answer_en"], row["answer_type"])
            )
    if not by_doc:
        raise ValueError(f"{path} holds no QA pairs")
    return {doc_id: tuple(pairs) for doc_id, pairs in by_doc.items()}


def load_source_chars(path: str | Path) -> dict[str, int]:
    """Characters of each document's English source (``text_en``) by ``doc_id``, from the docs parquet."""
    table = pq.read_table(path, columns=["doc_id", "text_en"])
    return {
        doc_id: len(text)
        for doc_id, text in zip(table["doc_id"].to_pylist(), table["text_en"].to_pylist(), strict=True)
    }


class Scorer:
    """Scores rewrites of the documents in ``qa``. ``min_length_ratio`` overrides :data:`DEFAULT_MIN_LENGTH_RATIO` per
    language."""

    def __init__(
        self,
        qa: Mapping[str, Sequence[QAPair]],
        source_chars: Mapping[str, int],
        reader: Reader,
        min_length_ratio: Mapping[str, float] | None = None,
    ):
        unsourced = sorted(doc_id for doc_id in qa if source_chars.get(doc_id, 0) <= 0)
        if unsourced:
            raise ValueError(
                f"{len(unsourced)} QA document(s) have no non-empty source text, e.g. {unsourced[:3]}: the length "
                "guard divides by it. Load QA and docs from the same dataset version."
            )
        ratios = {**DEFAULT_MIN_LENGTH_RATIO, **(min_length_ratio or {})}
        unknown = sorted(set(ratios) - set(SUPPORTED_LANGUAGES))
        if unknown or not all(0 <= ratio < 1 for ratio in ratios.values()):
            raise ValueError(
                f"min_length_ratio must map {SUPPORTED_LANGUAGES} to ratios in [0, 1), got {dict(ratios)}"
            )
        self.qa = {doc_id: tuple(pairs) for doc_id, pairs in qa.items()}
        self.source_chars = dict(source_chars)
        self.reader = reader
        self.min_length_ratio = ratios

    async def score(self, doc_id: str, target_lang: str, completion: str) -> ScoreResult:
        """Raises ``ValueError`` on a document with no QA pairs or an unsupported language (a data error, never an
        outage); a reader failure past its retries returns an invalid result instead."""
        pairs = self.qa.get(doc_id)
        if not pairs:
            raise ValueError(f"doc_id {doc_id!r} has no QA pairs: the prompts and the QA file disagree")
        language = assess_language(completion, target_lang)
        length_ratio = len(completion.strip()) / self.source_chars[doc_id]
        length_ok = length_ratio >= self.min_length_ratio[target_lang]

        def result(**fields: Any) -> ScoreResult:
            return ScoreResult(
                n_q=len(pairs),
                lang_share=language.share,
                lang_ok=language.ok,
                length_ratio=length_ratio,
                length_ok=length_ok,
                **fields,
            )

        if not (language.ok and length_ok):
            return result(score=0.0, n_correct=0, details=(), provider=None, invalid_reason=None)
        try:
            details, provider = await grade_answers(self.reader, pairs, completion, _NUMERIC_DATE_ORDER[target_lang])
        except ScorerCallError as error:
            logger.warning("doc %s: the reader failed, the rewrite is left unscored: %s", doc_id, error)
            return result(score=None, n_correct=0, details=(), provider=None, invalid_reason=str(error))
        n_correct = sum(detail.correct for detail in details)
        return result(
            score=n_correct / len(pairs),
            n_correct=n_correct,
            details=tuple(details),
            provider=provider,
            invalid_reason=None,
        )

    async def verify(self) -> str:
        """One tiny reader call through the pinned provider, closed after; returns the provider that served it and
        raises :class:`~civic.reward.openrouter.ScorerCallError` when it does not serve the model."""
        try:
            return await self.reader.verify()
        finally:
            await self.reader.client.aclose()

    async def aclose(self) -> None:
        await self.reader.client.aclose()


def build_scorer(
    qa_path: str | Path,
    docs_path: str | Path,
    reader_model: str,
    reader_provider: str,
    min_length_ratio: Mapping[str, float] | None = None,
    **client_options: Any,
) -> Scorer:
    """A scorer over the QA and docs files whose reader is pinned to one OpenRouter provider; ``client_options`` go to
    :class:`OpenRouterClient`."""
    client = OpenRouterClient(reader_model, reader_provider, **client_options)
    return Scorer(load_qa(qa_path), load_source_chars(docs_path), Reader(client), min_length_ratio)
