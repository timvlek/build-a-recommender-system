from __future__ import annotations

from bars.evaluation.ranking import UserRankings
from bars.evaluation.relevance import RelevantItems


def recall(
    rankings: UserRankings,
    relevant_items: RelevantItems,
    *,
    k: int = 10,
) -> float:
    """
    Compute Recall@k for ranked recommendations.

    Recall@k measures the proportion of relevant items that are
    retrieved within the top-k recommendations.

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
        Mean Recall@k across all evaluated users.

    Notes
    -----
    Relevance is treated as binary: an item is either relevant or
    not relevant based on the provided RelevantItems object.
    """

    recalls = []

    # Iterate over every user.
    for uid, items in rankings.rankings.items():

        # Select the top-k recommended items.
        # recommendations = [
        #     prediction.iid
        #     for prediction in items[:k]
        # ]
        recommendations = [
            iid
            for iid, _ in items[:k]
        ]


        # Retrieve the user's relevant items.
        # relevant = relevant_items.for_user(
        #     uid,
        # )
        relevant = relevant_items[uid]

        # Skip users without relevant items.
        if not relevant:
            continue

        # Calculate the number of relevant recommendations.
        hits = len(
            set(recommendations)
            &
            relevant
        )

        # Calculate recall at k.
        recalls.append(
            hits / len(relevant)
        )

    # Return zero when no users were evaluated.
    if not recalls:
        return 0.0

    # Return mean recall across users.
    return sum(recalls) / len(recalls)
    
    
# from __future__ import annotations

# from collections import defaultdict
# from surprise import Trainset

# from ..recommenders import Recommender
# from ..types import Testset


# def recall_at_k(
#     recommender: Recommender,
#     trainset: Trainset,
#     testset: Testset,
#     *,
#     threshold: int = 4,
#     k: int = 10,
# ) -> float:
#     """
#     Compute recall at k for a given recommender.

#     Parameters
#     ----------
#     recommender:
#         A trained recommender system.

#     trainset:
#         The training dataset.

#     testset:
#         The test dataset.

#     threshold:
#         Minimum rating considered relevant.

#     k:
#         Number of recommendations considered.

#     Returns
#     -------
#     float:
#         Recall@k score.
#     """

#     # Train the recommender.
#     recommender.fit(
#         trainset=trainset
#     )

#     # Generate predictions.
#     predictions = recommender.test(
#         testset=testset
#     )

#     # Group predicted ratings by user.
#     user_predictions = defaultdict(list)

#     for pred in predictions:
#         user_predictions[pred.uid].append(
#             (
#                 pred.iid,
#                 pred.est,
#             )
#         )

#     # Create top-k recommendations.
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

#     # Calculate recall per user.
#     recalls = []

#     for uid, recommendations in top_k.items():

#         relevant = relevant_items.get(
#             uid,
#             set(),
#         )

#         if not relevant:
#             continue

#         hits = len(
#             set(recommendations)
#             & relevant
#         )

#         recalls.append(
#             hits / len(relevant)
#         )

#     # Mean Recall@K across users.
#     return sum(recalls) / len(recalls)