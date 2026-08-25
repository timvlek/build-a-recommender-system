from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_DISTS = {
    "normal": stats.norm,
    "exponential": stats.expon,
    "gamma": stats.gamma,
    "lognormal": stats.lognorm,
    "weibull": stats.weibull_min,
}


CRITERION_GOAL = {
    "KS statistic": "min",
    "AIC": "min",
    "BIC": "min",
}


def fit_distributions(
    data: pd.Series | np.ndarray,
    distributions: dict | None = None,
    criterion: Literal["KS statistic", "AIC", "BIC"] = "BIC",
) -> pd.DataFrame:
    """
    Fit multiple distributions to a 1D dataset and compute
    goodness-of-fit metrics.

    Parameters
    ----------
    data : pd.Series | np.ndarray
        Input data.
    distributions : dict, optional
        Mapping of distribution names to scipy.stats
        distribution objects.

    Returns
    -------
    pd.DataFrame
        One row per distribution with:
        - Distribution
        - KS statistic
        - AIC
        - BIC
    """

    if distributions is None:
        distributions = DEFAULT_DISTS

    x = np.asarray(data, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    results = []

    if len(x) == 0:
        raise ValueError("No valid observations.")

    for name, dist in distributions.items():

        try:
            params = dist.fit(x)
            loglik = np.sum(dist.logpdf(x, *params))
            k = len(params)
            aval = (2 * k) - (2 * loglik)
            bval = (k * np.log(n)) - (2 * loglik)
            sval, _ = stats.kstest(x, dist.name, args=params)

            results.append({
                    "Distribution": name,
                    "KS statistic": sval,
                    "AIC": aval,
                    "BIC": bval,
            })

        except Exception:
            continue

    return pd.DataFrame(results)


def best_distribution(
    data: pd.Series | np.ndarray,
    criterion: Literal["KS statistic", "KS p-value", "AIC", "BIC"] = "BIC",
    distributions: dict | None = None,
) -> pd.Series:
    """
    Return the best-fitting distribution from a set of fitted distributions.

    Parameters
    ----------
    data : pd.Series | np.ndarray
        Input data.
    criterion : {'KS statistic', 'KS p-value', 'AIC', 'BIC'}
        Selection criterion.
    distributions : dict, optional
        Mapping of distribution names to scipy.stats distributions.

    Returns
    -------
    pd.Series
        Row corresponding to the best-fitting distribution.
    """

    results = fit_distributions(
        data=data,
        distributions=distributions,
    )

    if results.empty:
        raise ValueError("No distributions could be fitted.")

    if CRITERION_GOAL[criterion] == "min":
        best_idx = results[criterion].idxmin()
    else:
        best_idx = results[criterion].idxmax()

    return results.loc[best_idx]


def distributions_test(
    df: pd.DataFrame,
    criterion: Literal["KS statistic", "AIC", "BIC"] = "BIC",
    distributions: dict | None = None,
) -> pd.DataFrame:
    """
    Find the best-fitting distribution for each
    numeric column in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    criterion : {"KS statistic", "AIC", "BIC"}
        Selection criterion.

    Returns
    -------
    pd.DataFrame
        One row per feature containing the
        best-fitting distribution and metrics.
    """

    results = []
    num_cols = df.select_dtypes(include="number").columns.tolist()

    for col in num_cols:

        best = best_distribution(
            data=df[col].dropna(),
            criterion=criterion,
            distributions=distributions,
        )

        results.append(
            {
                "Feature": col,
                **best.to_dict(),
            }
        )

    return pd.DataFrame(results)