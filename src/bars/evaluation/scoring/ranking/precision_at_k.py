from __future__ import annotations

from ....model_selection.evaluation_context import EvaluationContext
from ...metrics.ranking import precision
from ..base import Scorer


class PrecisionK(Scorer):
    """
    Precision@k evaluation scorer.
    """

    lower_is_better: bool = False
    requires_predictions: bool = False
    requires_recommendations: bool = True

    def __init__(
        self, 
        k: int = 10
    ) -> None:
        self.k = k

    def __call__(
        self,
        ec: EvaluationContext,
    ) -> float:
        return precision(
            recommendations=ec.recommendations,
            relevant_items=ec.relevant_items,
            k=self.k,
        )