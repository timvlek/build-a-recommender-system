from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import pandas.io.formats.style as style

from bars.utils.data_formatting import Formatter


AXIS = 'index'
SUBSET = ['No. observations']


def vc_table(
    df: pd.DataFrame,
    column: str,
    color: str = '#57A6DC',
    dropna: bool = True,
    formatter: Callable = Formatter.custom,
    n_cats: int | None = None,
) -> style.Styler:
    """
    Displays the value counts of a categorical column in a DataFrame with a bar chart.

    Args:
        df: The DataFrame containing the data.
        column: The name of the categorical column.
        color: the color of the bars
        formatter: A callable function to format the values in the DataFrame.
        n_cats: The number of categories to display. If None, all categories are displayed.

    Returns:
        The styled DataFrame with the bar chart.
    """
    
    series = df[column]
    columns = dict(index=column, count='No. observations')
    sort = True

    if isinstance(series.dtype, pd.CategoricalDtype) and series.dtype.ordered:
        sort = False
        
    value_counts = (
        series
        .value_counts(sort=sort, dropna=dropna)
        .reset_index()
        .rename(columns=columns)
    )

    if n_cats is not None:
        value_counts = value_counts.iloc[:n_cats, :]
    
    return (
        value_counts
        .style
        .bar(subset=SUBSET, color=color)
        .format(formatter=formatter)
        .hide(axis=AXIS)
    )