from __future__ import annotations

from bars.evaluation.ranking import UserRankings
from bars.evaluation.relevance import RelevantItems


def precision(
    rankings: UserRankings,
    relevant_items: RelevantItems,
    *,
    k: int = 10,
) -> float:
    """
    Compute Precision@k for ranked recommendations.

    Precision@k measures the proportion of recommended items in the
    top-k ranking that are relevant.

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
        Mean Precision@k across all evaluated users.

    Notes
    -----
    Relevance is treated as binary: an item is either relevant or
    not relevant based on the provided RelevantItems object.
    """

    precisions = []

    # Iterate over every user.
    for uid, items in rankings.rankings.items():

        # Select the top-k recommended items.
        recommendations = [
            iid
            for iid, _ in items[:k]
        ]

        # Retrieve the user's relevant items.
        # relevant = relevant_items.for_user(
        #     uid,
        # )
        relevant = relevant_items[uid]

        # Calculate the number of relevant recommendations.
        hits = len(
            set(recommendations)
            &
            relevant
        )

        # Calculate precision at k.
        precisions.append(
            hits / k
        )

    # Return zero when no users were evaluated.
    if not precisions:
        return 0.0

    # Return mean precision across users.
    return sum(precisions) / len(precisions)


# def precision_at_k(
#     recommender: Recommender,
#     trainset: Trainset,
#     testset: Testset,
#     *,
#     threshold: int = 4,
#     k: int = 10,
# ):
#     """
#     Compute precision at k for a given recommender and dataset.
    
#     Parameters
#     ----------
#     recommender (Recommender): 
#         A trained recommender system.

#     trainset (Trainset): 
#         The training dataset.
    
#     testset (Testset): 
#         The test dataset.
    
#     threshold (float, optional): 
#         The rating threshold to consider an item relevant. Defaults to 4.
    
#     k (int, optional): 
#         The number of top recommendations to consider. Defaults to 10.


#     Returns
#     -------
#     float:
#         The precision at k score.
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

#     # Create a dictionary to hold the relevant items for each user.
#     for pred in predictions:
#         user_predictions[pred.uid].append(
#             (
#                 pred.iid,
#                 pred.est,
#             )
#         )

#     # Initialize a dictionary to hold the top-k recommendations for each user.
#     top_k = {}

#     # Iterate over each user and their predictions.
#     for uid, items in user_predictions.items():

#         # Sort the items.
#         items.sort(
#             key=lambda x: x[1],
#             reverse=True,
#         )

#         # Select the top-k items for the user.
#         top_k[uid] = [
#             iid
#             for iid, _ in items[:k]
#         ]

#     # Relevant items.
#     relevant_items = defaultdict(set)

#     # Populate the relevant items.
#     for uid, iid, rating in testset:

#         if rating >= threshold:
#             relevant_items[uid].add(iid)

#     # Iterate over each users recommendations.
#     for uid, recommendations in top_k.items():

#         # Get the relevant items for the user.
#         relevant = relevant_items.get(
#             uid, 
#             set(),
#         )

#         # Calculate the number of hits.
#         hits = len(
#             set(recommendations)
#             & relevant
#         )


#         # Calculate the precision at k.
#         precision = hits / k

#     # Return the precision at k score.
#     return precision