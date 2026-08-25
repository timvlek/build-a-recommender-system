from __future__ import annotations

import math

from bars.evaluation.ranking import UserRankings
from bars.evaluation.relevance import RelevantItems


def ndcg(
    rankings: UserRankings,
    relevant_items: RelevantItems, 

    *,
    k: int = 10,
) -> float:
    """
    Compute Normalized Discounted Cumulative Gain@k (NDCG@k).

    NDCG@k measures the quality of the ranking by rewarding relevant
    items that appear higher in the recommendation list.

    Parameters
    ----------
    rankings:
        Ranked candidate items for each user.

    relevant_items:
        Ground-truth relevant items for each user.

    k:
        Number of top-ranked items to evaluate.

    Returns
    -------
    float:
        Mean NDCG@k across all evaluated users.

    Notes
    -----
    Relevance is treated as binary: an item is either relevant or
    not relevant based on the provided RelevantItems object.
    """

    ndcgs = []

    # Iterate over every user.
    for uid, items in rankings.rankings.items():

        # Retrieve the user's relevant items.
        # relevant = relevant_items.for_user(
        #     uid,
        # )
        relevant = relevant_items[uid]

        # Skip users without relevant items.
        if not relevant:
            continue

        # Select the top-k recommended items.
        # recommendations = [
        #     prediction.iid
        #     for prediction in items[:k]
        # ]
        recommendations = [
            iid
            for iid, _ in items[:k]
        ]

        # Calculate discounted cumulative gain.
        dcg = 0.0

        # Iterate over ranked recommendations.
        for rank, iid in enumerate(
            recommendations,
            start=1,
        ):

            # Calculate gain for relevant items.
            if iid in relevant:
                dcg += (
                    1
                    /
                    math.log2(rank + 1)
                )

        # Calculate ideal discounted cumulative gain.
        ideal_length = min(
            len(relevant),
            k,
        )

        idcg = sum(
            1 / math.log2(rank + 1)
            for rank in range(
                1,
                ideal_length + 1,
            )
        )

        # Normalize DCG.
        ndcgs.append(
            dcg / idcg
        )

    # Return zero when no users were evaluated.
    if not ndcgs:
        return 0.0

    # Return mean NDCG across users.
    return (
        sum(ndcgs)
        /
        len(ndcgs)
    )


# from __future__ import annotations

# from collections import defaultdict
# from math import log2
# from surprise import Trainset

# from ..recommenders import Recommender
# from ..types import Testset


# def ndcg_at_k(
#     recommender: Recommender,
#     trainset: Trainset,
#     testset: Testset,
#     *,
#     threshold: float = 4,
#     k: int = 10,
# ) -> float:
#     """
#     Compute normalized discounted cumulative gain at k.

#     Parameters
#     ----------
#     recommender:
#         A trained recommender.

#     trainset:
#         Training set (unused but included for a consistent API).

#     testset:
#         Test set.

#     threshold:
#         Minimum rating considered relevant.

#     k:
#         Number of recommendations considered.

#     Returns
#     -------
#     float
#         Mean NDCG@k across users.
#     """

#     # Train the recommender.
#     recommender.fit(
#         trainset=trainset
#     )

#     # Generate predictions.
#     predictions = recommender.test(
#         testset=testset
#     )

#     # Group predictions by user.
#     user_predictions = defaultdict(list)

#     for pred in predictions:
#         user_predictions[pred.uid].append(
#             (
#                 pred.iid,
#                 pred.est,
#             )
#         )

#     # Top-k recommendations.
#     top_k = {}

#     for uid, items in user_predictions.items():

#         items.sort(
#             key=lambda x: x[1],
#             reverse=True,
#         )

#         top_k[uid] = [
#             iid
#             for iid, _ in items[:k]
#         ]

#     # Relevant items.
#     relevant_items = defaultdict(set)

#     for uid, iid, rating in testset:

#         if rating >= threshold:
#             relevant_items[uid].add(iid)

#     ndcgs = []

#     for uid, recommendations in top_k.items():

#         relevant = relevant_items.get(
#             uid, 
#             set(),
#         )

#         if not relevant:
#             continue

#         # DCG
#         dcg = 0.0

#         for rank, iid in enumerate(recommendations, start=1):

#             if iid in relevant:
#                 dcg += 1 / log2(rank + 1)

#         # Ideal DCG
#         ideal_hits = min(len(relevant), k)

#         idcg = sum(
#             1 / log2(rank + 1)
#             for rank in range(1, ideal_hits + 1)
#         )

#         ndcgs.append(
#             dcg / idcg if idcg > 0 else 0.0
#         )

#     return sum(ndcgs) / len(ndcgs)