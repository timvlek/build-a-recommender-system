from __future__ import annotations

from ...evaluation_context import EvaluationContext
from ...metrics.ranking import precision
from ..base import Scorer


class PrecisionAtK(Scorer):
    """
    Precision@k evaluation scorer.
    """

    lower_is_better = False
    requires_predictions = False
    requires_rankings = True

    def __init__(
        self, 
        k: int = 10
    ) -> None:
        self.k = k

    def __call__(
        self,
        context: EvaluationContext,
    ) -> float:
        return precision(
            rankings=context.rankings,
            relevant_items=context.relevant_items,
            k=self.k,
        )