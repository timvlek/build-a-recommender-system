from __future__ import annotations

from dataclasses import dataclass

from surprise import Prediction

from .ranking import UserRankings
from .relevance import RelevantItems


@dataclass(frozen=True)
class EvaluationContext:
    predictions: list[Prediction]
    rankings: UserRankings
    relevant_items: RelevantItems