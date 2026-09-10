from surprise import accuracy

from ..base import Scorer
from ....model_selection.evaluation_context import EvaluationContext


class MAE(Scorer):
    """Mean Absolute Error (MAE) evaluation scorer."""
    
    lower_is_better = True
    requires_predictions = True
    requires_recommendations = False

    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose
    
    def __call__(self, context: EvaluationContext) -> float:
        return accuracy.mae(
            context.predictions,
            verbose=self.verbose,
    )