from __future__ import annotations

from surprise import accuracy

from bars.evaluation.evaluation_context import EvaluationContext


def rmse(
    eval_results: EvaluationResults,
    *,
    verbose: bool = False,
) -> float:
    
    return accuracy.rmse(
        eval_results.predictions,
        verbose=verbose,
    )