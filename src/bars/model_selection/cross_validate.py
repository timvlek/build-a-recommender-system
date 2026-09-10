from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any
import copy
import time

import numpy as np
import pandas as pd
from surprise import (
    Dataset, 
    Prediction, 
    Reader,
)

from .candidate_sampler import CandidateSampler
from .evaluation_context import EvaluationContext
from .relevance import get_relevant_items
from .types import Recommendations, RelevantItems
from ..evaluation.scoring.base import Scorer


def cross_validate(
    *,
    model: Any,
    data: pd.DataFrame,
    reader: Reader,
    scoring: Mapping[str, Scorer],
    folds: Iterable[tuple[np.ndarray, np.ndarray]],
    cs: CandidateSampler | None = None,
    threshold: float = 4.0,
) -> dict[str, np.ndarray]:
    """
    Evaluate a model using temporal cross-validation.

    Parameters
    ----------
    model:
        Recommender model implementing ``fit`` and ``test``. Ranking
        scorers additionally require ``recommend``.

    data:
        DataFrame containing ``user_id``, ``item_id``, and ``rating``.

    folds:
        Materialized ``(train_indices, test_indices)`` fold pairs.

    scoring:
        Mapping from metric names to scorer objects.

    cs:
        Candidate sampler used when recommendation scorers are requested.

    threshold:
        Minimum held-out rating treated as relevant.

    Returns
    -------
    dict[str, np.ndarray]
        Fold-level scores and fit/test durations.
    """

    


    # Initialize empty lists to store fit and test times.
    fit_times = []
    test_times = []

    # Initialize the candidate sampler if not provided.
    if cs is None:
        cs = CandidateSampler(
            strategy="full"
        )

    # Initialize results storage.
    results = defaultdict(list)

    # Determine which evaluation data is required.
    requires_predictions = any(
        scorer.requires_predictions
        for scorer in scoring.values()
    )

    requires_recommendations = any(
        scorer.requires_recommendations
        for scorer in scoring.values()
    )

    # # Iterate over each train/test fold.
    for train_idx, test_idx in folds:

        start_fit = time.time()

        train_data = data.iloc[train_idx]
        test_data = data.iloc[test_idx]

        dataset = Dataset.load_from_df(
            df=train_data[[
                "user_id", 
                "item_id", 
                "rating"
            ]],
            reader=reader,
        )

        trainset = dataset.build_full_trainset()

        testset = list(
            test_data[[
                "user_id", 
                "item_id", 
                "rating"
            ]]
            .itertuples(
                index=False,
                name=None,
            )
        )

        # Clone a fresh model to avoid leakage.
        model_fold = copy.deepcopy(model)

        # 
        start_fit = time.time()

        # Fit the model.
        model_fold.fit(trainset=trainset)
        
        # 
        fit_times.append(time.time() - start_fit)

        # Initialize evaluation data.
        predictions: list[Prediction] = []
        recommendations: Recommendations = dict()
        relevant_items: RelevantItems = dict()

        # Calculate predictions if required.
        if requires_predictions:
            predictions = model_fold.test(testset)
        
        # Calculate recommendations if required.
        if requires_recommendations:
                
            # Fit the candidate sampler to the current fold.
            cs.fit(
                all_items=model_fold._all_items,
                user_items=model_fold._user_items,
                popular_items=model_fold._popular_items,
            )

            # Identify relevant items.
            relevant_items = get_relevant_items(
                testset=testset,
                threshold=threshold,
            )

            # Identify users with relevant items.
            users = relevant_items.keys()

            # Generate candidate items for each user.
            user_candidates = {
                raw_uid: cs.sample(
                    raw_uid=raw_uid,
                    relevant_items=relevant_items[raw_uid],
                )
                for raw_uid in users
            }

            # Determine the maximum value of k as used in the scorers.
            max_k = max(
                scorer.k
                for scorer in scoring.values()
                if scorer.requires_recommendations
            )

            recommendations = {
                raw_uid: model_fold.recommend(
                    raw_uid=raw_uid,
                    candidate_items=user_candidates[raw_uid],
                    n=max_k,
                )
                for raw_uid in users
            }

        # Bundle the data required by the scorers.
        eval_results = EvaluationContext(
            predictions=predictions,
            recommendations=recommendations,
            relevant_items=relevant_items,
        )

        # 
        start_test = time.time()

        # Calculate evaluation scores.
        for name, scorer in scoring.items():
    
            score = scorer(eval_results)
            results[name].append(score)

        # 
        test_times.append(time.time() - start_test)

    out = {
        f"test_{name.lower()}": np.asarray(scores)
        for name, scores in results.items()
        }
    out["fit_time"] = np.asarray(fit_times)
    out["test_time"] = np.asarray(test_times)

    return out
