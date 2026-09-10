from __future__ import annotations

from collections.abc import Mapping

from ..recommenders.recommender import Recommender
from ..model_selection.types import Recommendations


def generate_recommendations(
    recommender: Recommender,
    user_candidates: Mapping[int | str, set[int | str]],
    *,
    n: int,
) -> Recommendations:
    """Generate ranked Surprise predictions for each user's candidates."""
    return {
        raw_uid: recommender.recommend(
            raw_uid=raw_uid,
            candidate_items=candidates,
            n=n,
        )
        for raw_uid, candidates in user_candidates.items()
    }
