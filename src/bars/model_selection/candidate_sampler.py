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
        user_items: dict[int | str, set[int | str]],
        popular_items: Sequence[int | str] | None = None,
    ) -> None:
        """Store the fold catalog, user history, and popular item order."""

        self._all_items = all_items
        self._user_items = user_items
        self._popular_items = popular_items

        if (
            self.strategy in {"popular", "hybrid"}
            and self._popular_items is None
        ):
            raise ValueError(
                "popular_items is required for popular or hybrid sampling"
            )


    def sample(
        self,
        *,
        raw_uid: int | str,
        relevant_items: set[int | str],
    ) -> set[int | str]:
        """Return relevant items plus negatives for one raw user ID."""

        seen_items = self._user_items.get(raw_uid, set())
        candidate_items = set(relevant_items)
    
        # Full catalog evaluation.
        if self.strategy == "full":

            return self._all_items - seen_items

        # Random negatives.
        if self.strategy in {"random", "hybrid"}:

            candidate_items.update(
                self._random_candidates(
                    seen_items,
                    relevant_items,
                )
            )

        # Popular negatives.
        if self.strategy in {"popular", "hybrid"}:

            candidate_items.update(
                self._popular_candidates(
                    seen_items,
                    relevant_items,
                )
            )

        return candidate_items

    def _random_candidates(
        self,
        user_items: set[int | str],
        relevant_items: set[int | str],
    ) -> set[int | str]:

        available = (
            self._all_items
            - user_items
            - relevant_items
        )

        population = sorted(available)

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
        user_items: set[int | str],
        relevant_items: set[int | str],
    ) -> set[int | str]:

        candidates = []

        for raw_iid in self._popular_items:

            if raw_iid in user_items:
                continue

            if raw_iid in relevant_items:
                continue

            candidates.append(raw_iid)

            if len(candidates) >= self.n_popular:
                break

        return set(candidates)