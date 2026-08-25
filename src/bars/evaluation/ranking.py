from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..recommenders.recommender import (
    Recommendation,
    Recommender,
)
from ..types import UserId
from .candidate_sampler import CandidateSampler


@dataclass(frozen=True)
class UserRankings:
    """
    Ranked candidate items for each user.
    """

    rankings: Mapping[
        UserId,
        Sequence[Recommendation],
    ]

    def for_user(
        self,
        uid: UserId,
    ) -> Sequence[Recommendation]:

        return self.rankings.get(uid, ())

    def top_k(
        self,
        uid: UserId,
        k: int = 10,
    ) -> Sequence[Recommendation]:

        return self.for_user(uid)[:k]


def generate_rankings(
    recommender: Recommender,
    users: Sequence[UserId],
    user_candidates: CandidateSampler,
    k: int | None = None,
) -> UserRankings:

    return UserRankings(
        rankings={
            user_id: recommender.recommend(
                user_id=user_id,
                candidate_items=user_candidates[user_id],
                k=k,
            )
            for user_id in users
        }
    )