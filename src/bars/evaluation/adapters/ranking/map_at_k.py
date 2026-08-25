from __future__ import annotations

from bars.evaluation.evaluation_context import EvaluationContext
from bars.evaluation.metrics.ranking import mean_average_precision


def map_at_k(
    context: EvaluationContext,
    *,
    k: int = 10,
) -> float:
    return mean_average_precision(
        rankings=context.rankings,
        relevant_items=context.relevant_items,
        k=k,
    )