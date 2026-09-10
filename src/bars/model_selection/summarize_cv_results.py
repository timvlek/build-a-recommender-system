from __future__ import annotations

from typing import(
    Any, 
    Mapping, 
    Sequence,
)

from scipy.stats import t
import numpy as np
import pandas as pd


def summarize_cv_results(
    model: Any,
    cv_results: Mapping[str, Sequence[float]],
    format: str = ":.4f",
) -> pd.DataFrame:
    """
    Summarize cross-validation performance for a single algorithm.

    Reports the mean and standard deviation of each evaluation metric
    across the cross-validation folds.

    Parameters
    ----------
    model:
        Surprise model instance.

    cv_results:
        Cross-validation results.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame containing the algorithm name and
        mean ± standard deviation for each evaluation metric.
    """

    metric_keys = [
        key
        for key in cv_results
        if key.startswith("test_")
    ]

    summary = {
        "Model": model.algo.__class__.__name__,
        **{
            key.removeprefix("test_"): (
                f"{np.mean(cv_results[key]):.4f} ± "
                f"{np.std(cv_results[key], ddof=1):.4f}"
            )
            for key in metric_keys
        },
    }
    return pd.DataFrame(data=[summary])