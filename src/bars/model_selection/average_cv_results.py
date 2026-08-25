from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd


def average_cv_results(
    model: Any,
    cv_results: Mapping[str, Sequence[float]],
) -> pd.DataFrame:
    """
    Calculate mean cross-validation metrics for a single modelrithm.

    Parameters
    ----------
    model:
        Surprise model instance.

    cv_results:
        Cross-validation results.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame containing the modelrithm name and
        average CV performance metrics.
    """
        
    metric_keys = [
        key 
        for key in cv_results.keys()
        if not key.endswith("_time")
    ]

    mean_cv_results = {
        "Model": model.algo.__class__.__name__,
        **{
            key.removeprefix("test_"): np.mean(cv_results[key])
            for key in metric_keys
        }
    }

    return pd.DataFrame(
        data=[mean_cv_results]
    )