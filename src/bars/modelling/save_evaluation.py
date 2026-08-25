from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
import json

from surprise import AlgoBase
import pandas as pd
import yaml


StorageFormat = Literal["json", "yaml", "both"]


def save_evaluation(
    algo: AlgoBase | None = None,
    algo_name: str | None = None,
    scores: dict[str, Any] | pd.DataFrame = None,
    path: str | Path = Path("../algos"),
    format: StorageFormat = "json",
) -> None:
    """
    Save the evaluation results of a trained algo to disk in the specified format.

    Args:
        algo (AlgoBase): 
            The trained algo instance (used for directory naming).
        algo_name (str):
            The name of the algo (used for directory naming).
        scores (dict[str, Any]):
            Evaluation scores for the algo.
        path (str | Path):
            Directory where the evaluation results will be saved.
        format (StorageFormat):
            The format(s) in which to save the evaluation results.

    Raises:
        ValueError:
            If format is not one of 'json', 'yaml', or 'both'.
        ValueError:
            If neither 'algo' nor 'algo_name' is provided.
        ValueError:
            If 'scores' is not provided.

    Returns:
        None
    """

    # Determine the algorithm name if not provided.
    if algo_name is None:

        if algo is None:
            raise ValueError(
                "Either 'algo' or 'algo_name' must be provided."
            )

        else:
            algo_name = algo.__class__.__name__

    # Determine formats to save.
    if format not in {"json", "yaml", "both"}:
        raise ValueError(
            "formats must be 'json', 'yaml', or 'both'"
        )

    else:
        formats = (
            ("json", "yaml")
            if format == "both"
            else (format,)
        )

    # Validate scores.
    if scores is None:
        raise ValueError(
            "Scores must be provided for saving evaluation."
        )

    else:
        if isinstance(scores, pd.DataFrame):
            scores = scores.to_dict()

    # Create evaluation dictionary.
    evaluation = {
        "evaluation scores": scores 
        if scores is not None 
        else None,
    }

    # Create algo directory.
    algo_dir = Path(path) / algo_name
    algo_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if "json" in formats:
        with open(
            file=algo_dir / "evaluation.json",
            mode="w"
        ) as f:
            json.dump(
                obj=evaluation,
                fp=f,
                indent=4
            )

    if "yaml" in formats:
        with open(
            file=algo_dir / "evaluation.yaml", 
            mode="w"
        ) as f:
            yaml.safe_dump(
                obj=evaluation,
                stream=f,
                sort_keys=False
            )