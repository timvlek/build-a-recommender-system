from __future__ import annotations

from ...evaluation_context import EvaluationContext
from ...metrics.ranking import ndcg
from ..base import Scorer


class NDCGAtK(Scorer):
    """
    NDCG@k evaluation scorer.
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
        return ndcg(
            rankings=context.rankings,
            relevant_items=context.relevant_items,
            k=self.k,
        )