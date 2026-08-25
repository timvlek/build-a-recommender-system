from __future__ import annotations

from collections import Counter
from collections.abc import (
    Iterable, 
    Sequence,
)
from dataclasses import dataclass
from typing import (
    Any, 
    Self,
)
import heapq

from surprise import (
    AlgoBase, 
    Trainset,
)


# @dataclass(frozen=True, slots=True)
# class Recommendation:
#     """
#     An item with its predicted relevance score.
#     """

#     iid: str | int
#     score: int | float


type Recommendation = tuple[str | int, int | float]
type Recommendations = Sequence[Recommendation]


class Recommender:
    """
    Wrapper adding recommendation functionality to Surprise algos.
    """

    def __init__(
        self, 
        algo: AlgoBase,
    ) -> None:
        self.algo = algo
    
    def __getattr__(
        self, 
        name: str,
    ) -> Any:
        return getattr(self.algo, name)
    
    def fit(
        self, 
        trainset: Trainset,
    ) -> Self:

        # Train the algorithm.
        self.algo.fit(trainset)

        # Identify all items in train data.
        self._all_items = {
            trainset.to_raw_iid(inner_iid)
            for inner_iid in trainset.all_items()
        }

        # Identify items seen for each user.
        self._seen_items = {
            trainset.to_raw_uid(inner_uid): {
                trainset.to_raw_iid(inner_iid)
                for inner_iid, _
                in trainset.ur[inner_uid]
            }
            for inner_uid in trainset.all_users()
        }

        # Identify candidate pool for each user.
        self._candidate_items = {
            user_id: (
                self._all_items
                - seen_items
            )
            for user_id, seen_items
            in self._seen_items.items()
        }

        item_count = Counter()

        for ratings in trainset.ur.values():
            for inner_iid, _ in ratings:
                item_count[trainset.to_raw_iid(inner_iid)] += 1

        self._item_count = item_count

        # Pre-sort popular items once.
        self._popular_items = [
            iid
            for iid, _
            in self._item_count.most_common()
        ]

        return self

    def recommend(
        self,
        user_id: str | int,
        candidate_items: Iterable[str | int] | None = None,
        k: int | None = None,
    ) -> Recommendations:

        if candidate_items is None:
            candidate_items = self._candidate_items[user_id]

        predict = self.algo.predict

        scores = (
            (
                item,
                predict(user_id, item).est,
            )
            for item in candidate_items
        )
        
        if k is None:
            return sorted(
                scores,
                key=lambda r: (-r[1], r[0]),
            )

        else:
            return  heapq.nlargest(
                n=k,
                iterable=scores,
                key=lambda r: (r[1], r[0]),
            )