from __future__ import annotations

from surprise import accuracy

from bars.evaluation.evaluation_context import EvaluationContext


def fcp(
    eval_results: EvaluationContext,
    *,
    verbose: bool = False,
) -> float:

    return accuracy.fcp(
        eval_results.predictions,
        verbose=verbose,
    )