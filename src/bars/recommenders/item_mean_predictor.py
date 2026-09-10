from typing import Self

import numpy as np

from surprise import (
    AlgoBase,
    Trainset,
)


class ItemMeanPredictor(AlgoBase):
    """Surprise-compatible item-mean predictor."""

    def fit(self, trainset: Trainset) -> Self:
        super().fit(trainset)

        self.mean = trainset.global_mean
        self.item_means = {
            inner_iid: np.mean([rating for _, rating in ratings])
            for inner_iid, ratings in trainset.ir.items()
        }

        return self

    def estimate(self, u, i):
        return self.item_means.get(i, self.mean)