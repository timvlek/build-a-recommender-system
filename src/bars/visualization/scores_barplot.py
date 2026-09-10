from matplotlib.axes import Axes
from matplotlib.colors import (
    Colormap,
    Normalize,
    to_hex,
)
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def scores_barplot(
    data: pd.DataFrame, 
    cmap: Colormap,
    ascending: bool,
    score_col: str,
    *,
    label_col: str = "Model",
    reference_bars=3,
    **kwargs,
) -> Axes:
    """Create a horizontal bar plot with score-based colors.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame containing labels and score values.
    score_col : str
        Name of the column containing the scores to plot.
    cmap : matplotlib.colors.Colormap
        Colormap used to color bars according to their scores.
    label_col : str, default="Model"
        Name of the column containing the bar labels.
    **kwargs
        Additional keyword arguments passed to ``seaborn.barplot``.

    Returns
    -------
    matplotlib.axes.Axes
        Matplotlib axes containing the bar plot.
    """

    n_bars = data[label_col].nunique()

    default_width, default_height = plt.rcParams["figure.figsize"]

    # Infer the existing physical bar height from the active default size.
    default_bar_height = default_height / reference_bars

    # Scale the figure height while preserving the default width.
    figure_height = (
        default_height 
        + (n_bars - reference_bars) * default_bar_height
    )

    fig, ax = plt.subplots(
        figsize=(
            default_width, 
            figure_height,
        )
    )

    # Select and sort the data to plot.
    data = (
        data[[label_col, score_col]]
        .sort_values(
            by=score_col, 
            ascending=ascending
        )
    )

    from ..utils.colors import _normalize_colors
    colors = _normalize_colors(
        series=data[score_col],
        cmap=cmap,
        lower_is_better=ascending,
    )

    # Create a palette with 
    # colors based on the score_col values.
    palette = {
        row[label_col]: to_hex(color)
        for (_, row), color in zip(data.iterrows(), colors)
    }

    # Create the barplot.
    ax = sns.barplot(
        data=data,
        x=score_col,
        y=label_col,
        hue=label_col,
        palette=palette,
        **kwargs,
    )

    return ax