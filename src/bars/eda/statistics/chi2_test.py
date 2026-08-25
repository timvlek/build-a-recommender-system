from __future__ import annotations


from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.stats as stats


@dataclass
class TestResult:
    stats: pd.DataFrame
    pvals: pd.DataFrame


TESTS = {"Chi²": [stats.chisquare, {}]}


def _validate_df(df: pd.DataFrame):

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"Expected a pandas DataFrame for the 'df' parameter, got {type(df)}"
        )
    
    if df.empty:
        raise ValueError(
            "The input DataFrame is empty."
        )


def _validate_tests(tests: list[str]):
    
    if not isinstance(tests, list):
        raise TypeError(
            f"Expected a list for the 'tests' parameter, got {type(tests)}"
        )

    if not tests:
        raise ValueError(
            "The input list is empty."
        )
    
    for test in tests:
        if test not in TESTS:
            raise ValueError(
                f"Invalid test: {test}. Valid options are: {TESTS}"
            )


def chi2_test(
    data: pd.DataFrame,
    tests: list[str] | str | None = None,
    na: float = np.nan,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Perform goodness-of-fit test on categorical features.

    For each categorical column, the observed category frequencies are
    compared against a uniform expected distribution. The selected
    goodness-of-fit tests are applied and the resulting test statistics
    and p-values are returned.

    Parameters
    ----------
    data : pd.DataFrame
        Input DataFrame containing the features to test.

    tests : list[str] | str | None, default=None
        Goodness-of-fit tests to perform. May be provided as a single
        test name or a list of test names. If None, all available tests
        are executed.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        A tuple containing:

        - statistics : pd.DataFrame
            Test statistics for each feature and test.
        - pvalues : pd.DataFrame
            Corresponding p-values for each feature and test.

        Rows correspond to features and columns correspond to tests.

    Notes
    -----
    - Only non-numeric columns are tested.
    - Missing values are ignored.
    - Expected frequencies are assumed to be uniformly distributed
      across all observed categories.
    - If a test fails for a particular feature, the statistic and
      p-value are returned as ``pd.NA``.
    """
    
    if tests is None:
        tests = list(TESTS)
    
    if isinstance(tests, str):
        tests = [tests]
    
    _validate_df(df=data)
    _validate_tests(tests=tests)
    
    cat_cols = (data
        .select_dtypes(include=["bool", "boolean", "category"])
        .columns
        .tolist()
    )

    stats = {}
    pvals = {}

    for col in cat_cols:

        series = data[col].dropna()
        observations = series.value_counts().sort_index()
        n_categories = len(observations)
        n_observations = len(series)
        expectations = np.full(
            n_categories,
            n_observations / n_categories,
        )

        stats[col] = {}
        pvals[col] = {}

        for test in tests:

            func, kwargs = TESTS[test]

            try:
                stat, pval, *_ = func(
                    observations,
                    expectations,
                    **kwargs,
                )

            except Exception:
                stat, pval = na, na

            stats[col][test] = stat
            pvals[col][test] = pval

    stats = (pd.DataFrame
        .from_dict(data=stats, orient="index")
        .rename_axis(mapper="Feature")
        .reset_index()
    )

    pvals = (pd.DataFrame
        .from_dict(data=pvals, orient="index")
        .rename_axis(mapper="Feature")
        .reset_index()
    )

    return TestResult(stats, pvals)