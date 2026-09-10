import pandas as pd
from matplotlib.colors import (
    Colormap,
    rgb2hex,
)

from ._normalize_colors import _normalize_colors

def _css_colors(
    series: pd.Series,
    cmap: Colormap,
    lower_is_better: bool,
) -> list[str]:
    """Return CSS 'color: ...' strings for a single column."""

    # Create the normalized Colormap.
    cmap = _normalize_colors(
        series=series,
        cmap=cmap,
        lower_is_better=lower_is_better,
    )

    # Create the css hex colors.
    css_colors = [
        f"color: {rgb2hex(color)}"
        for color in cmap
    ]

    # Return the css colors.
    return css_colors