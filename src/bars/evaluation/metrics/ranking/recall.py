from __future__ import annotations

from ....model_selection.types import Recommendations, RelevantItems


def recall(
    recommendations: Recommendations,
    relevant_items: RelevantItems,
    *,
    k: int = 10,
) -> float:
    """Compute mean Recall@k for ranked recommendations."""
    if k < 1:
        raise ValueError("k must be positive and non-zero.")

    scores = []
    for raw_uid, user_recommendations in recommendations.items():
        relevant = relevant_items.get(raw_uid, set())
        if not relevant:
            continue

        recommended_ids = {
            prediction.iid
            for prediction in user_recommendations[:k]
        }
        scores.append(len(recommended_ids & relevant) / len(relevant))

    return sum(scores) / len(scores) if scores else 0.0
