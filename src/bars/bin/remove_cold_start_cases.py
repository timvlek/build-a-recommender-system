from __future__ import annotations

import pandas as pd
import warnings

def remove_cold_start_cases(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    user_col: str = "user_id",
    item_col: str = "item_id",
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Remove test interactions containing users or items not observed in training.
    Cold-start cases occur when:
    - a user appears in the test set but not in training
    - an item appears in the test set but not in training

    Parameters
    ----------
    train_df:
        Training interactions.

    test_df:
        Test interactions.

    user_col:
        Name of the user identifier column.

    item_col:
        Name of the item identifier column.

    verbose:
        Whether to print the number and percentage of removed cold start cases.

    Returns
    -------
    pd.DataFrame
        Test interactions containing only known users and items.

    Raises
    ------
    TypeError
        If train_df or test_df is not a pandas DataFrame.
    ValueError
        If train_df or test_df is missing required columns.
    ValueError
        If train_df is empty.
    """

    # -----------------------------
    # Validate inputs
    # -----------------------------

    if not isinstance(train_df, pd.DataFrame):
        raise TypeError(
            "train_df must be a pandas DataFrame."
        )

    if not isinstance(test_df, pd.DataFrame):
        raise TypeError(
            "test_df must be a pandas DataFrame."
        )

    required_columns = {
        user_col,
        item_col,
    }

    for df_name, df in {
        "train_df": train_df,
        "test_df": test_df,
    }.items():

        missing = required_columns - set(df.columns)

        if missing:
            raise ValueError(
                f"{df_name} is missing columns: {missing}"
            )

    if len(train_df) == 0:
        raise ValueError(
            "train_df cannot be empty."
        )

    # -----------------------------
    # Identify known entities
    # -----------------------------

    known_users = set(
        train_df[user_col]
    )

    known_items = set(
        train_df[item_col]
    )

    # -----------------------------
    # Filter cold-start cases
    # -----------------------------

    original_size = len(test_df)

    mask = (
        test_df[user_col].isin(known_users)
        &
        test_df[item_col].isin(known_items)
    )

    filtered_test_df = (
        test_df[mask]
        .copy()
        .reset_index(drop=True)
    )

    # -----------------------------
    # Report statistics
    # -----------------------------

    removed_n = (
        original_size
        -
        len(filtered_test_df)
    )

    removed_pct = (
        removed_n / original_size
        if original_size > 0
        else 0.0
    )

    if verbose:
        print(
            f"Removed cold-start cases: {removed_n}"
        )
        print(
            f"\n"
        )
        print(
            f"Removed percentage: {removed_pct:.2%}"
        )

    if len(filtered_test_df) == 0:
        warnings.warn(
            "All test interactions were removed as cold-start cases."
        )

    return filtered_test_df