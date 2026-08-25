from __future__ import annotations

from surprise import accuracy

from ..base import Scorer


class FCP(Scorer):
    """Fraction of Concordant Pairs (FCP) evaluation scorer."""

    lower_is_better = False
    requires_predictions = True
    requires_rankings = False

    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose
        
    def __call__(self, context) -> float:
        return accuracy.fcp(
            context.predictions,
            verbose=self.verbose,
    )