from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any, TypeAlias

from surprise import Dataset, Reader, Trainset
from sklearn.model_selection import BaseCrossValidator
import pandas as pd

from ..types import Testset


class SurpriseCV:

    def __init__(
        self, 
        *,
        cv: BaseCrossValidator,
        reader: Reader,
        columns: Sequence[str],
    ):
        self.cv = cv
        self.reader = reader
        self.columns = columns
        self.n_splits = self.cv.n_splits

    def split(
        self, 
        X: pd.DataFrame,
        y: Any | None = None,
        groups: Any | None = None,
    ) -> Iterator[tuple[Trainset, Testset]]:
                
        for train_idx, test_idx in self.cv.split(
            X=X, y=y, 
            groups=groups,
        ):
            train = X.iloc[train_idx]
            test = X.iloc[test_idx]

            trainset = Dataset.load_from_df(
                df=train[self.columns],
                reader=self.reader,
            ).build_full_trainset()

            testset = list(
                test[self.columns].itertuples(
                    index=False,
                    name=None,
                )
            )

            yield trainset, testset

    def get_n_folds(self):
        return self.n_splits
    

def sklearn_to_surprise_cv(
    *,
    cv: BaseCrossValidator,
    reader: Reader,
    columns: Sequence[str],
)-> SurpriseCV:
    """Wrap an sklearn CV splitter so it can be used with Surprise."""
   
    return SurpriseCV(
        cv=cv,
        reader=reader,
        columns=columns,
    )

