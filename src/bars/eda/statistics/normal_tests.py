from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.stats as stats


@dataclass
class TestResult:
    stats: pd.DataFrame
    pvals: pd.DataFrame


TESTS = {
    "Shapiro-Wilk": (stats.shapiro, {}),
    "D'Agostino's K²": (stats.normaltest, {}),
    "Kolmogorov-Smirnov": (stats.kstest, {"cdf": stats.norm.cdf}),
    "Jarque-Bera": (stats.jarque_bera, {}),
}


def _validate_data(data: pd.DataFrame):

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            f"Expected a pandas DataFrame for the 'data' parameter, got {type(data)}"
        )
    
    if data.empty:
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
        

def normal_tests(
    data: pd.DataFrame,
    tests: list[str] | str | None = None,
    na: float = np.nan,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Perform various normality tests on each numeric column in the DataFrame.

    Parameters
    ----------
    data : pd.DataFrame
        The input DataFrame containing the data to test.
    tests : Dict[str, List[Callable, Dict]], optional
        A dictionary specifying the normality tests to perform.
        Keys are test names, values are lists containing the test function
        and a dictionary of additional arguments. Default includes Shapiro-Wilk,
        D'Agostino's K², Kolmogorov-Smirnov, and Jarque-Bera tests.

    Returns
    -------
    pd.DataFrame
        A DataFrame with the results of the normality tests for each numeric column.
        Rows represent different DataFrame columns, columns represent different tests.
        Each cell contains the p-value for the corresponding test and feature.

    Notes
    -----
    This function only tests numeric columns in the input DataFrame.
    Boolean columns and non-numeric columns are skipped.
    Some tests may not be applicable for small sample sizes or certain distributions.
    Errors during test execution are silently ignored.
    """

    if tests is None:
        tests = list(TESTS)

    if isinstance(tests, str):
        tests = [tests]

    _validate_data(data=data)
    _validate_tests(tests=tests)
           
    num_cols = data.select_dtypes(include="number").columns.tolist()

    pvals = {}
    stats = {}

    for col in num_cols:
        x = data[col].dropna()

        pvals[col] = {}
        stats[col] = {}

        for test in tests:
            func, kwargs = TESTS[test]
            stat, pval, *_ = func(x, **kwargs)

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
