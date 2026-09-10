from collections.abc import Mapping
from typing import (
    Any, 
    Literal,
)

import pandas as pd
from sklearn.model_selection import BaseCrossValidator
from surprise import Reader

from .candidate_sampler import CandidateSampler
from .average_cv_results import average_cv_results
from .cross_validate import cross_validate
from .get_test_results import get_test_results
from ..evaluation.scoring.base import Scorer


def evaluate_models(
    models: list[Any] | Any,
    data: pd.DataFrame,
    *,
    names: list[str] | str | None = None,
    reader: Reader,
    scoring: Mapping[str, Scorer],
    cv: BaseCrossValidator,
    cs: CandidateSampler,
    output_type: Literal["dataframe", "list"] = "dataframe",
) -> pd.DataFrame | list[dict[str, Any]]:
    """
    Evaluate multiple recommender models with shared cross-validation folds.

    Each model is evaluated against the same materialized folds. This avoids
    recomputing splits and ensures that all model scores are comparable.

    Parameters
    ----------
    models : AlgoBase or list[AlgoBase]
        Recommender model or models to evaluate.

    data : pd.DataFrame
        Ratings data used for cross-validation.

    names : list[str] | None, default=None
        Optional display name or names. Class names are used when omitted.

    reader : Reader
        Surprise reader describing the rating scale.

    scoring : Mapping[str, Scorer]
        Mapping of metric names to scorer objects.

    cv : BaseCrossValidator
        Cross-validation splitter used to create shared folds.

    cs : CandidateSampler
        Candidate sampler used for ranking metrics.
        
    output_type : {"dataframe", "list"}, default="dataframe"
        Return format.

    Returns
    -------
    pd.DataFrame or list[dict[str, Any]]
        One row per model containing its display name and mean test scores.

    Raises
    ------
    ValueError
        If `names` does not have one entry per model.
    """
    
    # Validate the models parameter.
    if not isinstance(models, list):
        models = [models]

    # Validate the names parameter.
    if isinstance(names, str):
        names = [names]

    # Validate the output_type parameter.
    if output_type not in ("dataframe", "list"):
        raise ValueError(
            "output_type must be one of 'dataframe' or 'list'."
        )

    # Infer the model names if not provided.
    names = (
        names
        if names is not None
        else [
            model._algorithm.__class__.__name__
            if hasattr(model, "_algorithm")
            else model.__class__.__name__
            for model in models
        ]
    )

    # Validate the length of the names and models parameters.
    if len(names) != len(models):
        raise ValueError("names must have one entry per model.")

    # Compute folds.
    folds = list(cv.split(X=data))

    # Initialize an empty list.
    rows = []

    # Iterate over the models.
    for name, model in zip(names, models):

        # Calculate the scores.
        cv_results = cross_validate(
            model=model,
            data=data,
            reader=reader,
            scoring=scoring,
            folds=folds,
            cs=cs,
        )
        
        # Calculate the mean of the scores.
        model_scores = average_cv_results(cv_results=cv_results)

        # Get the test scores.
        test_scores = get_test_results(
            cv_results=model_scores,
            scoring=scoring.keys()
        )

        # Append the scores to the list.
        rows.append({"Model": name, **test_scores})

    # Return the results in the specified format.
    if output_type == "dataframe":
        return pd.DataFrame(data=rows)

    # Return the results.
    return rows