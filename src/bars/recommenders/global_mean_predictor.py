from typing import Self

import numpy as np

from surprise import (
    AlgoBase,
    Trainset,
)


class GlobalMeanPredictor(AlgoBase):
    """Surprise-compatible global-mean predictor."""

    def fit(self, trainset: Trainset) -> Self:
        super().fit(trainset)

        self.mean = trainset.global_mean

        return self

    def estimate(self, u, i):
        return self.mean