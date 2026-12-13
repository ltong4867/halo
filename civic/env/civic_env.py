"""The ``civic_rewrite`` environment: one turn in which the policy rewrites an English civic page as plain-language
Spanish or Simplified Chinese, graded by the faithfulness scorer (:mod:`civic.reward.scorer`)."""

import asyncio
import logging
from pathlib import Path
from typing import Any

from civic.reward.language import SUPPORTED_LANGUAGES
from civic.reward.openrouter import OPENROUTER_BASE_URL
from civic.reward.scorer import build_scorer
from halo.environments.environment_base import AsyncEnvironmentBase
from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY, EPISODE_SLICES_KEY, LAST_TURN_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.inference.response import ENGINE_CUT_FINISH_REASONS
from halo.rewards.samples import CUT_TOOL_CALLS_KEY

logger = logging.getLogger(__name__)

ENVIRONMENT_NAME = "civic_rewrite"
# The system prompt the policy is trained under, shared with the data pipeline and the eval.
DEFAULT_SYSTEM_PROMPT_FILE = Path(__file__).resolve().parents[1] / "data" / "prompt.txt"
# Dataset columns the run forwards through ``context_fields``.
DOC_ID_FIELD = "doc_id"
TARGET_LANG_FIELD = "target_lang"
# ``info`` keys: the delivered rewrite, the scorer's record of it, and the slice the rollout metrics split by.
FINAL_RESPONSE_KEY = "final_response"
SCORE_KEY = "civic_score"
LANGUAGE_SLICE = "language"


class CivicRewriteEnvironment(AsyncEnvironmentBase):
    """The objective is the scorer's faithfulness score; a rewrite the reader could not score is invalid, out of its
    group's baseline. The row's ``doc_id`` and ``target_lang`` arrive through ``context_fields``."""

    DEFAULT_MAX_TURNS = 1
    # Sent only when a run allows more than one turn; one turn ends the episode on the first unproductive turn.
    LENGTH_CUTOFF_NUDGE = (
        "Your previous answer was cut off before it ended, so nothing was recorded. Write the complete rewrite now."
    )
    EMPTY_TURN_NUDGE = "Your previous turn ended without a rewrite, so nothing was recorded. Write the rewrite now."

    def __init__(
        self,
        qa_path: str,
        docs_path: str,
        reader_model: str,
        reader_provider: str,
        system_prompt_file: str | None = None,
        reader_base_url: str = OPENROUTER_BASE_URL,
        reader_max_concurrency: int = 32,
        reader_request_timeout: float = 60.0,
        reader_max_retries: int = 3,
        min_length_ratio: dict[str, float] | None = None,
        **kwargs,
    ):
        """``qa_path`` (``qa.jsonl``) and ``docs_path`` (``civic_docs.parquet``) are absolute, since a Ray actor's
        working directory is not the launch directory. ``system_prompt_file`` defaults to
        :data:`DEFAULT_SYSTEM_PROMPT_FILE`. ``reader_max_concurrency`` bounds the calls in flight per environment
        instance (one per Ray actor)."""
        super().__init__(**kwargs)
        relative = [
            name for name, path in (("qa_path", qa_path), ("docs_path", docs_path)) if not Path(path).is_absolute()
        ]
        if relative:
            raise ValueError(
                f"{type(self).__name__}: {relative} must be absolute paths, readable on every node at that path"
            )
        prompt_file = DEFAULT_SYSTEM_PROMPT_FILE if system_prompt_file is None else Path(system_prompt_file)
        self.system_prompt = prompt_file.read_text(encoding="utf-8").strip()
        if not self.system_prompt:
            raise ValueError(f"{type(self).__name__}: the system prompt file {prompt_file} is empty")
        self.scorer = build_scorer(
            qa_path,
            docs_path,
            reader_model,
            reader_provider,
            min_length_ratio,
            base_url=reader_base_url,
            max_concurrency=reader_max_concurrency,
            request_timeout=reader_request_timeout,
            max_retries=reader_max_retries,
        )

    def verify_backend(self) -> None:
        """Probes the reader through its pinned provider before the external terms."""
        provider = asyncio.run(self.scorer.verify())
        logger.info(
            "%s: the reader %s answered through %s", ENVIRONMENT_NAME, self.scorer.reader.client.model, provider
        )
        super().verify_backend()

    def close(self) -> None:
        self._run_or_schedule(self.scorer.aclose())
        super().close()

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        record = trajectory.info.get(SCORE_KEY)
        if record is not None:
            metrics["episode/lang_share"] = float(record["lang_share"])
            metrics["episode/length_ratio"] = float(record["length_ratio"])
            metrics["episode/n_q"] = float(record["n_q"])
            metrics["episode/scorer_failed"] = 0.0 if record["invalid_reason"] is None else 1.0
        return metrics

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        row = context or {}
        doc_id, target_lang = row.get(DOC_ID_FIELD), row.get(TARGET_LANG_FIELD)
        if target_lang not in SUPPORTED_LANGUAGES or doc_id not in self.scorer.qa:
            raise ValueError(
                f"{ENVIRONMENT_NAME} needs {DOC_ID_FIELD!r} naming a document of the QA file and {TARGET_LANG_FIELD!r} "
                f"in {SUPPORTED_LANGUAGES} in every row's context, got {doc_id!r} and {target_lang!r}: list both under "
                "context_fields and load the QA file of the same dataset version"
            )
        trajectory = self._init_trajectory(prompt, context, system_prompt=self.system_prompt)
        trajectory.info.setdefault(EPISODE_SLICES_KEY, {})[LANGUAGE_SLICE] = target_lang
        return trajectory

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        raise TypeError(f"{ENVIRONMENT_NAME} scores over the network: drive it through step_async")

    async def _step_single_async(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        step = context or {}
        last_turn = bool(step.get(LAST_TURN_KEY))
        if step.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return self._recover_length_cutoff(
                trajectory, in_tool_call=bool(step.get(CUT_TOOL_CALLS_KEY)), last_turn=last_turn
            )
        if not action.strip():
            return self._recover_empty_turn(trajectory, last_turn=last_turn)
        row = trajectory.info[CONTEXT_KEY]
        result = await self.scorer.score(row[DOC_ID_FIELD], row[TARGET_LANG_FIELD], action)
        trajectory.info.update({COMPLETED_KEY: True, FINAL_RESPONSE_KEY: action, SCORE_KEY: result.to_record()})
        return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        """0 for an episode that delivered no rewrite (a cut or empty turn it could not retry)."""
        if not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0)
        record = trajectory.info[SCORE_KEY]
        if record["invalid_reason"] is not None:
            return self._invalid_grade(trajectory, f"faithfulness scorer: {record['invalid_reason']}")
        return EpisodeGrade(record["score"])

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        return trajectory.info.get(FINAL_RESPONSE_KEY) if trajectory.info.get(COMPLETED_KEY) else None
