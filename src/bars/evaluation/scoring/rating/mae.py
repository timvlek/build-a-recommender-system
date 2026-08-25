from __future__ import annotations

from surprise import accuracy

from ..base import Scorer


class MAE(Scorer):
    """Mean Absolute Error (MAE) evaluation scorer."""
    
    lower_is_better = True
    requires_predictions = True
    requires_rankings = False

    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose
    
    def __call__(self, context) -> float:
        return accuracy.mae(
            context.predictions,
            verbose=self.verbose,
    )