from matplotlib.colors import (
    Colormap, 
    Normalize, 
)
import numpy as np
import pandas as pd


def _normalize_colors(
    series: pd.Series,
    cmap: Colormap,
    lower_is_better: bool,
) -> np.ndarray:
    """Map each value in a series to an RGBA color.

    Parameters
    ----------
    series : pd.Series
        Values to map to colors.
    cmap : matplotlib.colors.Colormap
        Colormap used to map normalized values to colors.
    lower_is_better : bool
        If True, the colormap is reversed and normalized against the
        series' own range so that lower values read as "better". 
        If False, the colormap is normalized against a fixed 0 lower bound.

    Returns
    -------
    numpy.ndarray
        RGBA colors, one per value in `series`.
    """

    # Invert the colormap if necessary.
    cmap = (
        cmap
        if not lower_is_better
        else cmap.reversed()
    )

    # Create a linear scaling function.
    if lower_is_better:

        normalize = Normalize(
            vmin=series.min(),
            vmax=series.max()*1.1,
        )
    else:

        normalize = Normalize(
            vmin=0,
            vmax=series.max(),
        )

    # Return the RGBA colors for each value in the series.
    return cmap(normalize(series))