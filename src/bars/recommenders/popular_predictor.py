from collections import defaultdict
from typing import Self

import pandas as pd
from surprise import PredictionImpossible, Trainset


class PopularRecommender:
    """Recommend unseen items ordered by rating count."""

    def __init__(self, **kwargs: object) -> None:
        self.popularity: defaultdict[int | str, float] = defaultdict(float)
        self._seen_items: defaultdict[int | str, set[int | str]] = defaultdict(set)

    def fit(self, trainset: Trainset, **kwargs: object) -> Self:
        """Fit popularity scores and record each user's seen raw item IDs."""
        self.trainset = trainset
        item_counts: defaultdict[int, int] = defaultdict(int)
        self.popularity.clear()
        self._seen_items.clear()

        for inner_uid, inner_iid, _ in trainset.all_ratings():
            raw_uid = trainset.to_raw_uid(inner_uid)
            raw_iid = trainset.to_raw_iid(inner_iid)
            item_counts[inner_iid] += 1
            self._seen_items[raw_uid].add(raw_iid)

        for inner_iid, count in item_counts.items():
            raw_iid = trainset.to_raw_iid(inner_iid)
            self.popularity[raw_iid] = count

        return self

    def estimate(self, inner_uid: int, inner_iid: int) -> float:
        """Return the popularity score for an inner item ID."""
        try:
            raw_iid = self.trainset.to_raw_iid(inner_iid)
            return self.popularity[raw_iid]
        except KeyError as error:
            raise PredictionImpossible(
                "Item is unknown to the training set"
            ) from error

    def recommend(
        self,
        user_id: int | str,
        items: pd.DataFrame,
        n: int = 10,
        *,
        item_col: str = "item_id",
    ) -> pd.DataFrame:
        """Return the top ``n`` unseen items joined with item metadata."""
        if n < 0:
            raise ValueError("n must be non-negative")
        if item_col not in items.columns:
            raise ValueError(f"items must contain a '{item_col}' column")

        seen_items = self._seen_items.get(user_id, set())
        popular_items = (
            pd.DataFrame(
                [
                    {item_col: raw_iid, "popularity_score": score}
                    for raw_iid, score in self.popularity.items()
                ]
            )
            .sort_values("popularity_score", ascending=False, kind="stable")
        )
        recommendations = popular_items.loc[
            ~popular_items[item_col].isin(seen_items)
        ].head(n)
        return recommendations.merge(items, on=item_col, how="left")
