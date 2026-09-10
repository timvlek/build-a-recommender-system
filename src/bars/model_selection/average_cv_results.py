from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def average_cv_results(
    cv_results: Mapping[str, np.ndarray],
) -> Mapping[str, np.floating]:
    """Average each cross-validation metric's per-fold scores."""
    return {
        key: np.mean(cv_results[key])
        for key in cv_results.keys()
    }