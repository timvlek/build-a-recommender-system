from __future__ import annotations

import numpy as np
import pandas as pd

from pandas.api.types import (
    is_bool_dtype,
    is_categorical_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)


def _validate_dataframe(data:pd.DataFrame) -> pd.DataFrame:
    """Validate the input DataFrame for the statistics function."""

    # Validate the input type.
    if not isinstance(data, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")

    # Validate the input DataFrame.
    if data.empty:
        raise ValueError("Input DataFrame is empty.")


def _freq_mode(s: pd.Series, dropna=True) -> (str, int):
    """Helper function to calculate the mode and its frequency."""

    # Calculate the mode and its frequency, if the Series is not empty.
    if not s.empty:

        # Get the value counts of the Series.
        vc = s.value_counts(dropna=dropna)

        # Return the most common value and its count.
        return vc.index[0], vc.iloc[0]

    # Return 0, if the Series is empty.
    return pd.NA, 0


def summarize_features(data: pd.DataFrame, dropna=True) -> pd.DataFrame:
    """
    Generate summary statistics for all non-numerical columns in a DataFrame.

    Parameters
    ----------
    data : pandas.DataFrame
        The DataFrame to summarize.

    Returns
    -------
    pandas.DataFrame
        A DataFrame containing summary statistics for each non-numerical column:
        - dtype
        - number of unique values
        - most frequent value
        - frequency of most frequent value
        - number of missing values

    Raises
    ------
    ValueError
        If the input is not a pandas DataFrame or if the DataFrame is empty.
    """

    # Validate the input.
    _validate_dataframe(data)
    
    # Initialize an empty list.
    stats = []

    # Calculate the number of samples.
    n_samples = data.shape[0]

    # Iterate over columns.
    for col in data.columns:

        # Get the Series.
        s = data[col]

        # Calculate missing values.
        n_missing = s.isna().sum()

        # Calculate non-missing values.
        n_non_missing = s.notna().sum()

        # Calculate the frequency of missing values.
        freq_missing = n_missing / n_samples
     
        # Create summary statistics based on the data type.
        if is_numeric_dtype(s) :
            stats.append({
                'Feature': col,
                'Data type': s.dtype,
                'Unique': s.nunique() == n_samples,
                'No. missing': n_missing,
                'Frequency missing': freq_missing,

            })
        elif (
            is_bool_dtype(s) 
            or is_categorical_dtype(s) 
            or is_string_dtype(s)
        ):
            mode, freq = _freq_mode(s)
            n_unique = s.nunique()
            stats.append({
                'Feature': col,
                'Data type': s.dtype,
                'Unique': n_unique == n_samples,
                'No. missing': n_missing,
                'Frequency missing': freq_missing,
            })
        else:
            stats.append({
                'Feature': col,
                'Data type': s.dtype,
                'Unique': '-',
                'No. missing': n_missing,
                'Frequency missing': freq_missing,
            })

    # Return the summary statistics as a DataFrame.
    return pd.DataFrame(stats)