from __future__ import annotations

from pathlib import Path


def get_folds_files(
    path: str | Path,
) -> list[tuple[str, str]]:
    """
    Retrieve train/test file pairs for Surprise PredefinedKFold.

    Parameters
    ----------
    path:
        Directory containing fold subdirectories.

    Returns
    -------
    list[tuple[str, str]]
        A list of (train_file, test_file) paths.

    Example
    -------
    [
        ("fold_1/train.csv", "fold_1/test.csv"),
        ("fold_2/train.csv", "fold_2/test.csv"),
    ]
    """

    # Convert path to a Path object.
    path = Path(path)

    # Generate a list of (train_file, test_file) tuples for each fold.
    folds_files = [
        (
            str(fold / "train.csv"),
            str(fold / "test.csv"),
        )
        for fold in sorted(path.glob("fold_*"))
    ]

    # Return the list of fold file pairs.
    return folds_files
