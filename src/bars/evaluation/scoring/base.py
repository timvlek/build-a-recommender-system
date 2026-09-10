from __future__ import annotations

from abc import ABC, abstractmethod

from ...model_selection.evaluation_context import EvaluationContext

class Scorer(ABC):
    """
    Base class for an evaluation scorer.

    A scorer consumes an EvaluationContext and returns a
    scalar evaluation score.
    """

    lower_is_better: bool
    requires_predictions: bool
    requires_recommendations: bool

    @abstractmethod
    def __call__(
        self,
        context: EvaluationContext,
    ) -> float:
        ...