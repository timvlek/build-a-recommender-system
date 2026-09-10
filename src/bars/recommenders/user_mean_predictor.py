from typing import Self

import numpy as np

from surprise import (
    AlgoBase,
    Trainset,
)


class UserMeanPredictor(AlgoBase):
    """Surprise-compatible user-mean predictor."""

    def fit(self, trainset: Trainset) -> Self:
        super().fit(trainset)

        self.mean = trainset.global_mean
        self.user_means = {
            u: np.mean([rating for (_, rating) in ratings])
            for u, ratings in trainset.ur.items()
        }

        return self

    def estimate(self, u, i):
        return self.user_means.get(u, self.mean)