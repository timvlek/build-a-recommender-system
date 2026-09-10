from sklearn.model_selection import BaseCrossValidator
import numpy as np

import pandas as pd

def get_folds(
    cv: BaseCrossValidator,
    data: pd.DataFrame,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Materialize a cv splitter's folds once, for reuse across multiple calls."""
    return list(cv.split(data))