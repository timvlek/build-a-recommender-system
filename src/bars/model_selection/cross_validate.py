from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import BaseCrossValidator
from surprise import Dataset, Prediction, Reader

from ..evaluation import (
    CandidateSampler,
    RelevantItems,
    Scorer,
    UserRankings,
    generate_rankings,
    get_relevant_items,
)
from ..recommenders import Recommender


@dataclass(frozen=True)
class EvaluationContext:
    predictions: list[Prediction] | None
    rankings: UserRankings | None
    relevant_items: RelevantItems | None


def cross_validate(
    *,
    recommender: Recommender,
    df: pd.DataFrame,
    reader: Reader,
    scoring: Mapping[str, Scorer],
    cv: BaseCrossValidator,
    candidate_sampler: CandidateSampler | None = None,
) -> pd.DataFrame:
    """
    Evaluate a recommender using temporal cross-validation.

    Parameters
    ----------
    recommender:
        Recommender algorithm.

    dataset:
        Surprise dataset.

    cv:
        Cross-validation splitter.

    scoring:
        Dictionary mapping metric names to metric functions.

    Returns
    -------
    pd.DataFrame
        Evaluation scores per fold.
    """

    # Initialize the candidate sampler if not provided.
    if candidate_sampler is None:
        candidate_sampler = CandidateSampler(
            strategy="all"
        )

    # Initialize results storage.
    results = defaultdict(list)

    # Determine which evaluation data is required.
    requires_predictions = any(
        scorer.requires_predictions
        for scorer in scoring.values()
    )

    requires_rankings = any(
        scorer.requires_rankings
        for scorer in scoring.values()
    )

    # # Iterate over each train/test fold.
    for train_idx, test_idx in cv.split(df):

        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]

        dataset = Dataset.load_from_df(
            df=train_df[["user_id", "item_id", "rating"]],
            reader=reader,
        )

        trainset = dataset.build_full_trainset()

        testset = [
            (
                row.user_id,
                row.item_id,
                row.rating,
            )
            for row in test_df.itertuples()
        ]

        # Fit the recommender.
        recommender.fit(trainset)

        # Initialize evaluation data.
        predictions = None
        user_rankings = None
        relevant_items = None

        # Calculate predictions if required.
        if requires_predictions:
            predictions = recommender.test(testset)
        
        # Calculate user_rankings if required.
        if requires_rankings:
                
            # Fit the candidate sampler to the current fold.
            candidate_sampler.fit(
                all_items=recommender._all_items,
                seen_items=recommender._seen_items,
                popular_items=recommender._popular_items,
            )

            # Identify relevant items.
            relevant_items = get_relevant_items(
                testset=testset,
            )

            # Identify users with relevant items.
            # users = [
            #     trainset.to_raw_uid(uid)
            #     for uid in trainset.all_users()
            # ]
            users = relevant_items.keys()

            # Generate candidate items for each user.
            user_candidates = {
                user_id: candidate_sampler.sample(
                    user_id=user_id,
                    relevant_items=relevant_items[user_id],
                )
                for user_id in users
            }

            max_k = max(
                scorer.k
                for scorer in scoring.values()
                if scorer.requires_rankings
            )

            # Predict and rank candidate items for each user.
            # user_rankings = generate_rankings(
            #     recommender=recommender,
            #     users=users,
            # )
            user_rankings = generate_rankings(
                recommender=recommender,
                users=users,
                user_candidates=user_candidates,
                # relevant_items=relevant_items,
                k=max_k,
            )

        # Bundle the data required by the scorers.
        eval_results = EvaluationContext(
            predictions=predictions,
            rankings=user_rankings,
            relevant_items=relevant_items,
        )

        # Calculate evaluation scores.
        for name, scorer in scoring.items():

            # score = (
            #     metric(
            #         eval_results
            #     )
            # )
            score = scorer(eval_results)            
            results[name].append(score)

    return pd.DataFrame(results)