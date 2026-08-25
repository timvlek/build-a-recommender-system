from __future__ import annotations

from typing import Protocol
from ..evaluation_context import EvaluationContext


class Scorer(Protocol):
    """
    Callable interface for an evaluation scorer.

    A scorer consumes an EvaluationContext and returns a
    scalar evaluation score.
    """

    requires_predictions: bool
    requires_rankings: bool

    def __call__(
        self,
        context: EvaluationContext,
    ) -> float:
        ...