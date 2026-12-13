"""The in-process faithfulness scorer: an OpenRouter reader answers each document's English QA pairs from a rewrite
alone, behind a language gate and a length guard. Imports no torch and no Halo."""

from civic.reward.scorer import Scorer, ScoreResult, build_scorer

__all__ = ["ScoreResult", "Scorer", "build_scorer"]
