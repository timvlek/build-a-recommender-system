from __future__ import annotations

import random
from collections.abc import Sequence

from ..types import CandidateStrategy


class CandidateSampler:
    """
    Generate candidate items for recommender evaluation.
    """

    def __init__(
        self,
        strategy: CandidateStrategy = "full",
        n_random: int = 100,
        n_popular: int = 100,
        random_state: int | None = None,
    ) -> None:

        self.strategy = strategy
        self.n_random = n_random
        self.n_popular = n_popular
        self.random = random.Random(
            random_state
        )


    def fit(
        self,
        *,
        all_items: set[int | str],
        seen_items: dict[int | str, set[int | str]],
        popular_items: Sequence[int | str] | None = None,
    ) -> None:

        self._all_items = all_items
        self._seen_items = seen_items

        if self.strategy in {
            "popular",
            "hybrid",
        }:

            if popular_items is None:
                raise ValueError(
                    "popular_items required for popular sampling"
                )

            self._popular_items = popular_items


    def sample(
        self,
        *,
        user_id: int | str,
        relevant_items: set[int | str],
    ) -> set[int | str]:

        # Full catalog evaluation.
        if self.strategy == "full":

            return (
                self._all_items
                - self._seen_items[user_id]
            )

        seen_items = self._seen_items[user_id]
        candidates = set(relevant_items)

        # Random negatives.
        if self.strategy in {
            "random",
            "hybrid",
        }:

            candidates.update(
                self._random_candidates(
                    seen_items,
                    relevant_items,
                )
            )

        # Popular negatives.
        if self.strategy in {
            "popular",
            "hybrid",
        }:

            candidates.update(
                self._popular_candidates(
                    seen_items,
                    relevant_items,
                )
            )

        return candidates


    def _random_candidates(
        self,
        seen_items: set[int | str],
        relevant_items: set[int | str],
    ) -> set[int | str]:

        available = (
            self._all_items
            - seen_items
            - relevant_items
        )

        population = sorted(
            available
        )

        return set(
            self.random.sample(
                population,
                k=min(
                    self.n_random,
                    len(population),
                ),
            )
        )


    def _popular_candidates(
        self,
        seen_items: set[int | str],
        relevant_items: set[int | str],
    ) -> set[int | str]:

        candidates = []

        for item_id in self._popular_items:

            if item_id in seen_items:
                continue

            if item_id in relevant_items:
                continue

            candidates.append(item_id)

            if len(candidates) >= self.n_popular:
                break

        return set(candidates)