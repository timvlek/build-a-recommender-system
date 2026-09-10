from surprise import accuracy

from ....model_selection.evaluation_context import EvaluationContext
from ..base import Scorer


class FCP(Scorer):
    """Fraction of Concordant Pairs (FCP) evaluation scorer."""

    lower_is_better = False
    requires_predictions = True
    requires_recommendations = False

    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose
        
    def __call__(self, context: EvaluationContext) -> float:
        return accuracy.fcp(
            context.predictions,
            verbose=self.verbose,
    )