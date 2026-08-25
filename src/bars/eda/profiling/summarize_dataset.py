from __future__ import annotations

import pandas as pd


def summarize_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """
    Get a short summary of the DataFrame's statistics.

    Parameters
    ----------
    data : pandas.DataFrame
        The DataFrame to analyze.

    Returns
    -------
    pandas.DataFrame
        A DataFrame containing the short summary statistics.

    Raises
    ------
    ValueError
        If the input is not a pandas DataFrame or if the DataFrame is empty.
    """

    # Validate the input type.
    if not isinstance(data, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")

    # Validate the input DataFrame.
    if data.empty:
        raise ValueError("Input DataFrame is empty.")

    # Identify dictionary columns.
    dict_cols_list = [c for c in data.columns if any(isinstance(x, dict) for x in data[c])]

    # Create a DataFrame with summary statistics.
    stats_data = pd.DataFrame({
        'No. rows': [len(data)], 
        'No. columns': [len(data.columns)], 
        'No. duplicated rows': [data.drop(columns=dict_cols_list).duplicated().sum()],
        'No. missing values': [data.isna().sum().sum()],
        'Frequency missing': [data.isna().mean().mean()],
    })
    
    # Return the summary statistics.
    return stats_data