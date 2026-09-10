from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

def get_test_results(
    cv_results: Mapping[str, np.ndarray],
    *,
    scoring: Sequence[str] | None = None,
) -> Mapping[str, np.floating]:

    if scoring:
        return {
            key: value
            for key, value in 
            zip(scoring, cv_results.values())
        }

    return {
        key: value
        for key, value in cv_results.items()
        if key.startswith("test_")
    }
