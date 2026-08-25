from __future__ import annotations

from math import floor
from math import floor
import warnings

import pandas as pd
from sklearn.model_selection import BaseCrossValidator


class TemporalUserSplit(BaseCrossValidator):
    """
    User-aware expanding-window temporal cross-validator.
    """

    def __init__(
        self,
        n_splits: int = 5,
        test_size: float = 0.2,
        min_train_interactions: int = 50,
        min_test_interactions: int = 10,
        user_col: str = "user_id",
        timestamp_col: str = "timestamp",
    ) -> None:
        self.n_splits = n_splits
        self.test_size = test_size
        self.min_train_interactions = min_train_interactions
        self.min_test_interactions = min_test_interactions
        self.user_col = user_col
        self.timestamp_col = timestamp_col

    def get_n_splits(
        self,
        X=None,
        y=None,
        groups=None,
    ) -> int:
        return self.n_splits

    def split(
        self,
        X,
        y=None,
        groups=None,
    ):
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "X must be a pandas DataFrame."
            )

        if self.user_col not in X.columns:
            raise ValueError(
                f"Missing user column: {self.user_col}"
            )

        if self.timestamp_col not in X.columns:
            raise ValueError(
                f"Missing timestamp column: {self.timestamp_col}"
            )

        if not 0 < self.test_size < 1:
            raise ValueError(
                "test_size must be between 0 and 1."
            )

        if self.n_splits < 1:
            raise ValueError(
                "n_splits must be >= 1."
            )

        if self.min_train_interactions < 1:
            raise ValueError(
                "min_train_interactions must be >= 1."
            )

        if self.min_test_interactions < 1:
            raise ValueError(
                "min_test_interactions must be >= 1."
            )

        X_sorted = (
            X
            .sort_values(
                by=[
                    self.user_col,
                    self.timestamp_col,
                ]
            )
        )

        user_counts = (
            X_sorted[self.user_col]
            .value_counts()
        )

        # Determine how many test observations each user needs.
        #
        # The test size is calculated from the portion of the
        # user's history that remains after the initial training
        # window.
        # available_for_tests = (
        #     user_counts
        #     -
        #     self.min_train_interactions
        # )

        # test_counts = (
        #     available_for_tests * self.test_size
        # ).astype(int)

        # test_counts = test_counts.clip(
        #     lower=self.min_test_interactions
        # )

        # # A user must have enough data for all test folds.
        # required_interactions = (
        #     self.min_train_interactions
        #     +
        #     self.n_splits * self.min_test_interactions
        # )

        # eligible_user_counts = user_counts[
        #     user_counts >= required_interactions
        # ]

        # eligible_users = eligible_user.index

        # available_for_tests = (
        #     user_counts
        #     -
        #     self.min_train_interactions
        # )

        # user_test_counts = (
        #     eligible_user_counts * self.test_size
        # ).astype(int)

        test_counts = ( user_counts /
            (
                self.n_splits
                +
                (1 - self.test_size) / self.test_size
            )
        )

        test_counts = test_counts.apply(floor)

        train_counts = (
            user_counts
            -
            self.n_splits * test_counts
        )

        eligible_users = user_counts.index[
            (
                train_counts
                >=
                self.min_train_interactions
            )
            &
            (
                test_counts
                >=
                self.min_test_interactions
            )
        ]

        n_removed_users = (
            len(user_counts)
            -
            len(eligible_users)
        )

        if n_removed_users:
            warnings.warn(
                f"n_removed_users {n_removed_users} users without enough "
                "history for the requested temporal folds.",
                stacklevel=2,
            )

        if len(eligible_users) == 0:
            raise ValueError(
                "No users have enough interactions for the "
                "requested temporal cross-validation."
            )

        X_eligible = X_sorted[
            X_sorted[self.user_col].isin(eligible_users)
        ]

        for fold_number in range(self.n_splits):

            train_indices = []
            test_indices = []

            for user_id, user_data in X_eligible.groupby(by=self.user_col):

                n_test = test_counts[user_id]
                n_train = train_counts[user_id]

                test_start = (
                    n_train
                    +
                    fold_number * n_test
                )

                test_end = (
                    test_start
                    +
                    n_test
                )

                train_part = user_data.iloc[:test_start]
                test_part = user_data.iloc[test_start:test_end]

                train_indices.extend(
                    X
                    .index.get_indexer(
                        train_part.index
                    )
                )

                # Do the same conversion for the test observations.
                test_indices.extend(
                    X
                    .index.get_indexer(
                        test_part.index
                    )
                )

            # Yield the positional train/test indices for this fold.
            yield (
                train_indices,
                test_indices,
            )


def temporal_user_split(
    df: pd.DataFrame,
    user_col="user_id",
    timestamp_col="timestamp",
    *,
    test_size: float = 0.2,
    min_train_interactions: int = 50,
    min_test_interactions: int = 10,
):
    splitter = TemporalUserSplit(
        n_splits=1,
        test_size=test_size,
        min_train_interactions=min_train_interactions,
        min_test_interactions=min_test_interactions,
        user_col=user_col,
        timestamp_col=timestamp_col,
    )

    train_idx, test_idx = next(splitter.split(df))

    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[test_idx].reset_index(drop=True),
    )