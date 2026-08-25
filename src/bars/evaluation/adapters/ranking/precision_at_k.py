from __future__ import annotations

from bars.evaluation.evaluation_context import EvaluationContext
from bars.evaluation.metrics.ranking import precision


def precision_at_k(
    context: EvaluationContext,
    *,
    k: int = 10,
) -> float:
    
    return precision(
        rankings=context.rankings,
        relevant_items=context.relevant_items,
        k=k,
    )