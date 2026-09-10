from __future__ import annotations

import math

from ....model_selection.types import Recommendations, RelevantItems


def ndcg(
    recommendations: Recommendations,
    relevant_items: RelevantItems,
    *,
    k: int = 10,
) -> float:
    """Compute mean binary NDCG@k for ranked recommendations."""
    if k < 1:
        raise ValueError("k must be positive and non-zero.")

    scores = []
    for raw_uid, user_recommendations in recommendations.items():
        relevant = relevant_items.get(raw_uid, set())
        if not relevant:
            continue

        dcg = sum(
            1 / math.log2(rank + 1)
            for rank, prediction in enumerate(
                user_recommendations[:k],
                start=1,
            )
            if prediction.iid in relevant
        )
        ideal_length = min(len(relevant), k)
        idcg = sum(
            1 / math.log2(rank + 1)
            for rank in range(1, ideal_length + 1)
        )
        scores.append(dcg / idcg)

    return sum(scores) / len(scores) if scores else 0.0
