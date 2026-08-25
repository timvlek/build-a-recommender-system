from __future__ import annotations

import numpy as np
import pandas as pd

from xml.etree.ElementInclude import include
from pandas.api import types
from pandas.api.types import (
    is_bool_dtype,
    is_categorical_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)


def _validate_inputs(
    data: pd.DataFrame,
) -> None:
    """Validate the input DataFrame."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(data)}.")

    if data.empty:
        raise ValueError("The input DataFrame is empty.")
    
    # if include is not None and exclude is not None:
    #     raise ValueError("Ambiguous filter. You cannot provide both `include` and `exclude` at the same time.")

    # if include is not None and not (isinstance(include, list) or isinstance(include, str)):
    #     raise ValueError("`include` parameter must be a list of data types or a single data type as a string.")
    
    # if exclude is not None and not (isinstance(exclude, list) or isinstance(exclude, str)):
    #     raise ValueError("`exclude` parameter must be a list of data types or a single data type as a string.")



def _freq_mode(s: pd.Series, dropna=True) -> (str, int):
    """Helper function to calculate the mode and its frequency."""

    if not s.empty:

        vc = s.value_counts(dropna=dropna)
        return vc.index[0], vc.iloc[0]

    return pd.NA, 0

def numerical_features(data: pd.DataFrame) -> pd.DataFrame:

    _validate_inputs(data=data)
    columns = data.select_dtypes(include=["number"]).columns.tolist()

    # ordinal_columns = [
    #         c for c in X.columns
    #         if is_categorical_dtype(X[c]) and X[c].cat.ordered
    #     ]
    
    # columns += ordinal_columns
    
    stats = []

    for col in columns:

        s = data[col]

        stats.append({
            "Feature": col,
            "Data type": s.dtype,
            "Min": s.min(),
            "Mean": s.mean(),
            "Median": s.median(),
            "Max": s.max(),
            "SD": s.std(),
            "Variance": s.var(),
            "Skew": s.skew(),
            "Kurtosis": s.kurtosis(),
        })

    return pd.DataFrame(stats)


def categorical_features(data: pd.DataFrame) -> pd.DataFrame:
    
    _validate_inputs(data=data)
    columns = data.select_dtypes(include=["bool", "boolean", "category"]).columns.tolist()
    stats = []

    for col in columns:

        s = data[col]        
        mode, freq = _freq_mode(s)
        n_unique = s.nunique()
    
        stats.append({
            "Feature": col,
            "Data type": s.dtype,
            "Mode": mode, 
            "Frequency": freq, 
            "No. categories": n_unique, 
        })

    return pd.DataFrame(stats)


def all_features(data: pd.DataFrame) -> pd.DataFrame:
    
    _validate_inputs(data=data)
    columns = data.columns.tolist()
    stats = []

    for col in columns:

        s = data[col]

        if is_numeric_dtype(s):
            stats.append({
                "Feature": col,
                "Data type": s.dtype,
                "No. categories": "-",
                "Mode": "-",
                "Frequency": "-",
                "Min": s.min(),
                "Mean": s.mean(),
                "Median": s.median(),
                "Max": s.max(),
                "SD": s.std(),
                "Variance": s.var(),
                "Skew": s.skew(),
                "Kurtosis": s.kurtosis(),
            })
        elif (
            is_bool_dtype(s) or 
            is_categorical_dtype(s) or 
            is_string_dtype(s)
        ):
            mode, freq = _freq_mode(s)
            n_unique = s.nunique()
            stats.append({
                "Feature": col,
                "Data type": s.dtype,
                "No. categories": n_unique, 
                "Mode": mode, 
                "Frequency": freq, 
                "Min": "-",
                "Mean": "-",
                "Median": "-",
                "Max": "-",
                "SD": "-",
                "Variance": "-",
                "Skew": "-",
                "Kurtosis": "-",
            })
        else:
            stats.append({
                "Feature": col,
                "Data type": s.dtype,
                "No. categories": "-",
                "Mode": "-",
                "Frequency": "-",
                "Mean": "-",
                "Median": "-",
                "Max": "-",
                "SD": "-",
                "Variance": "-",
                "Skew": "-",
                "Kurtosis": "-",
            })

    return pd.DataFrame(stats)


def profile_features(
    data: pd.DataFrame, 
    include: list[str] | str | None = None,
) -> pd.DataFrame:

    _validate_inputs(data=data)

    match include:

        case None:
            return all_features(data=data)

        case "number":
            return numerical_features(data=data)

        case "category":
            return categorical_features(data=data)

        case list():
            data = data.select_dtypes(include=include)
            return all_features(data=data)

        case _:
            raise ValueError(f"Invalid include value: {include}")


    
