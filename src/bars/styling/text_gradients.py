from matplotlib.colors import (
    Colormap, 
    Normalize, 
    rgb2hex,
)
import pandas as pd

from ..evaluation.scoring.base import Scorer
from ..utils.colors import _css_colors

# def _normalize_cmap(
#     series: pd.Series,
#     cmap: Colormap,
#     lower_is_better: bool,
# ) -> Colormap:
#     """
#     """

#     # Invert the colormap if necessary.
#     cmap = cmap if not lower_is_better else cmap.reversed()

#     # Create a linear scaling function.
#     if lower_is_better:
#         normalize = Normalize(
#             vmin=series.min(),
#             vmax=series.max(),
#         )
#     else:
#         normalize = Normalize(
#             vmin=0,
#             vmax=series.max(),
#         )

#     # Return the normalized Colormap.
#     return normalize(cmap)

# def _css_colors(
#     series: pd.Series,
#     cmap: Colormap,
#     lower_is_better: bool,
# ) -> list[str]:
#     """Return CSS 'color: ...' strings for a single column."""


#     cmap = _normalize_cmap(
#         series=series,
#         camp=cmap,
#         lower_is_better=lower_is_better,
#     )

#     # Create the linearly scaled css hex colors.
#     css_colors = [
#         f"color: {rgb2hex(color)}"
#         for color in cmap
#     ]

#     # Return the css colors.
#     return css_colors


def text_gradients(
    data: pd.DataFrame,
    cmap: Colormap,
    scorers: dict[str, Scorer],
) -> pd.DataFrame:
    """Build a DataFrame of CSS styles matching `data`'s shape."""

    # Create an empty DataFrame.
    css_styles = pd.DataFrame(
        data="",
        index=data.index,
        columns=data.columns,
    )

    # Iterate over the scorers.
    for column, scorer in scorers.items():

        # Skip scorers not available in the data.
        if column not in data.columns:
            continue

        # Create the css styles.
        css_styles[column] = _css_colors(
            series=data[column],
            cmap=cmap,
            lower_is_better=scorer.lower_is_better,
        )

    # Return the css styles.
    return css_styles