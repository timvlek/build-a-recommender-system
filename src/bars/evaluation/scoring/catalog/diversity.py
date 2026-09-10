from __future__ import annotations

from collections.abc import Mapping

from ....model_selection.types import Recommendations


class Diversity:
    """Measures average pairwise dissimilarity within recommendation lists."""

    def __init__(
        self,
        item_features: Mapping[str | int, set[str]],
    ) -> None:
        self.item_features = item_features

    def __call__(
        self,
        recommendations: Recommendations,
    ) -> float:
        scores = []

        for user_recommendations in recommendations.values():
            item_ids = [prediction.iid for prediction in user_recommendations]
            pair_scores = []

            for index, first_item in enumerate(item_ids):
                for second_item in item_ids[index + 1:]:
                    first_features = self.item_features[first_item]
                    second_features = self.item_features[second_item]

                    union = first_features | second_features

                    if not union:
                        similarity = 1.0
                    else:
                        similarity = len(
                            first_features & second_features
                        ) / len(union)

                    pair_scores.append(1.0 - similarity)

            if pair_scores:
                scores.append(sum(pair_scores) / len(pair_scores))

        if not scores:
            return 0.0

        return sum(scores) / len(scores)