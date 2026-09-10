from dataclasses import dataclass

from surprise import Prediction
from .types import Recommendations, RelevantItems


@dataclass(frozen=True)
class EvaluationContext:
    predictions: list[Prediction]
    recommendations: Recommendations
    relevant_items: RelevantItems