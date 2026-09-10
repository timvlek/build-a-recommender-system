from __future__ import annotations

from ....model_selection.types import Recommendations


class Coverage:
    """Measures the proportion of catalog items that were recommended."""

    def __init__(self, catalog_items: set[str | int]) -> None:
        self.catalog_items = catalog_items

    def __call__(
        self,
        recommendations: Recommendations,
    ) -> float:
        recommended_items = {
            prediction.iid
            for user_items in recommendations.values()
            for prediction in user_items
        }

        if not self.catalog_items:
            return 0.0

        return len(recommended_items) / len(self.catalog_items)