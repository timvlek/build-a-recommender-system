from __future__ import annotations

from surprise import Prediction

from ....model_selection.types import Recommendations, RelevantItems


def mean_average_precision(
    recommendations: Recommendations,
    relevant_items: RelevantItems,
    *,
    k: int = 10,
) -> float:
    """Compute mean Average Precision@k for ranked recommendations."""
    if k < 1:
        raise ValueError("k must be positive and non-zero.")

    scores = []
    for raw_uid, user_recommendations in recommendations.items():
        relevant = relevant_items.get(raw_uid, set())
        if not relevant:
            continue

        hits = 0
        precision_sum = 0.0
        for rank, prediction in enumerate(
            user_recommendations[:k],
            start=1,
        ):
            if prediction.iid in relevant:
                hits += 1
                precision_sum += hits / rank

        scores.append(precision_sum / min(len(relevant), k))

    return sum(scores) / len(scores) if scores else 0.0
