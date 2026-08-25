from __future__ import annotations

from bars.evaluation.ranking import UserRankings
from bars.evaluation.relevance import RelevantItems


def mean_average_precision(
    rankings: UserRankings,
    relevant_items: RelevantItems,
    *,
    k: int = 10,
) -> float:
    """
    Compute Mean Average Precision@k (MAP@k).

    MAP@k measures the average precision of ranked recommendations,
    rewarding relevant items that appear earlier in the recommendation
    list.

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
        Mean Average Precision@k across all evaluated users.

    Notes
    -----
    Relevance is treated as binary: an item is either relevant or
    not relevant based on the provided RelevantItems object.
    """

    average_precisions = []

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
        
        # Initialize counters for hits and precision sum.
        hits = 0
        precision_sum = 0.0

        # Iterate over the ranked recommendations.
        for rank, iid in enumerate(
            recommendations,
            start=1,
        ):

            # Update precision when a relevant item is found.
            if iid in relevant:

                hits += 1

                precision_sum += (
                    hits
                    /
                    rank
                )

        # Calculate average precision for the user.
        average_precisions.append(
            precision_sum
            /
            min(
                len(relevant),
                k,
            )
        )

    # Return zero when no users were evaluated.
    if not average_precisions:
        return 0.0

    # Return mean average precision across users.
    return (
        sum(average_precisions)
        /
        len(average_precisions)
    )
    

# from __future__ import annotations

# from collections import defaultdict
# from surprise import Trainset
# from ..recommenders import Recommender
# from ..types import Testset

# import numpy as np

# def map_at_k(
#     recommender: Recommender,
#     trainset: Trainset,
#     testset: Testset,
#     *,
#     threshold: int = 4,
#     k: int = 10,
# ) -> float:
#     """
#     Compute Mean Average Precision at k (MAP@k).

#     Parameters
#     ----------
#     recommender : Recommender
#         A trained recommender system.

#     trainset : Trainset
#         The training dataset.

#     testset : Testset
#         The test dataset.

#     threshold : int, optional
#         Minimum rating considered relevant.

#     k : int, optional
#         Number of recommendations to evaluate.

#     Returns
#     -------
#     float
#         Mean Average Precision at k.
#     """

# def map_at_k(
#     rankings,
#     relevant_items,
#     *,
#     k=10,
# ):
#     aps = []

#     for uid, ranked_items in rankings.items():

#         relevant = relevant_items.get(uid)

#         if not relevant:
#             continue

#         hits = 0
#         precision_sum = 0

#         for rank, (iid, _) in enumerate(
#             ranked_items[:k],
#             start=1,
#         ):

#             if iid in relevant:

#                 hits += 1

#                 precision_sum += (
#                     hits / rank
#                 )

#         aps.append(
#             precision_sum
#             /
#             min(
#                 len(relevant),
#                 k,
#             )
#         )

#     return sum(aps) / len(aps)

    # # # Train the recommender.
    # # recommender.fit(
    # #     trainset=trainset,
    # # )

    # all_items = trainset.all_items()

    # all_items = [
    #     trainset.to_raw_iid(i)
    #     for i in trainset.all_items()
    # ]

    # seen_items = {
    #     trainset.to_raw_iid(i)
    #     for i, _ in trainset.ur[
    #         trainset.to_inner_uid(uid)
    #     ]
    # }

    # candidate_items = [
    #     iid
    #     for iid in all_items
    #     if iid not in seen_items
    # ]

    # # Generate predictions.
    # predictions = [
    #     recommender.predict(uid, iid)
    #     for iid in candidate_items
    # ]

    # predictions.sort(
    #     key=lambda p: p.est,
    #     reverse=True,
    # )

    # # Initialize an empty dictionary to hold the predictions for each user.
    # user_predictions = defaultdict(list)

    # # Iterate through the predictions.
    # for pred in predictions:

    #     # Store the prediction for the user.
    #     user_predictions[pred.uid].append(
    #         (
    #             pred.iid,
    #             pred.est,
    #         )
    #     )

    # # Initialize an empty dictionary to hold the relevant items for each user.
    # relevant_items = defaultdict(set)

    # # Iterate through the testset.
    # for uid, iid, rating in testset:

    #     # Add items with ratings above the threshold as relevant.
    #     if rating >= threshold:
    #         relevant_items[uid].add(iid)

    # # Initialize an empty list to hold the average precision for each user.
    # average_precisions = []

    # # Iterate through each user and their predictions.
    # for uid, items in user_predictions.items():

    #     # Sort the items by their estimated rating in descending order.
    #     items.sort(
    #         key=lambda x: x[1],
    #         reverse=True,
    #     )

    #     # Select the top-k items for the user.
    #     recommendations = [
    #         iid
    #         for iid, _ in items[:k]
    #     ]

    #     # Get the relevant items for the user.
    #     relevant = relevant_items.get(
    #         uid,
    #         set(),
    #     )

    #     # Skip users with no relevant items.
    #     if not relevant:
    #         continue
        
    #     # Initialize counters for n_hits and precision sum.
    #     n_hits = 0
    #     precision_sum = 0.0

    #     # Iterate through the recommended items.
    #     for rank, iid in enumerate(
    #         recommendations,
    #         start=1,
    #     ):

    #         # Increment the counters if the item is relevant.
    #         if iid in relevant:
    #             n_hits += 1
    #             precision_sum += n_hits / rank

    #     # Calculate the average precision for the user.
    #     average_precision = (
    #         precision_sum
    #         /
    #         min(len(relevant), k)
    #     )

    #     # Append the average precision to the list.
    #     average_precisions.append(
    #         average_precision
    #     )

    # # Return nan if there are no average precisions.
    # if not average_precisions:
    #     return 0.0

    # # Return the mean of the average precisions.
    # return (
    #     sum(average_precisions) 
    #     / 
    #     len(average_precisions)
    # )