from __future__ import annotations

from math import log2

from ....model_selection.types import Recommendations


class Novelty:
    """Measures the average self-information of recommended items."""

    def __init__(
        self,
        item_counts: Mapping[str | int, int],
    ) -> None:
        self.item_counts = item_counts

    def __call__(
        self,
        recommendations: Recommendations,
    ) -> float:
        total_interactions = sum(self.item_counts.values())
        scores = []

        if total_interactions == 0:
            return 0.0

        for user_recommendations in recommendations.values():
            for prediction in user_recommendations:
                item_id = prediction.iid
                item_count = self.item_counts.get(item_id, 0)

                if item_count > 0:
                    probability = item_count / total_interactions
                    scores.append(log2(1 / probability))

        if not scores:
            return 0.0

        return sum(scores) / len(scores)