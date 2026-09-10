from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
import json

import joblib
import pickle
import yaml


MetadataFormat = Literal["json", "yaml", "both"]
SerializationFormat = Literal["joblib", "pickle", "both"]


def save_model(
    model: Any,
    name: str | None = None,
    *,
    path: str | Path = Path("../models"),
    metadata_format: MetadataFormat | None = None,
    format: SerializationFormat = "joblib",
) -> None:
    """
    Save one or more trained models and optional metadata to disk.

    Parameters
    ----------
    model : Any
        Model to save.

    name: str or None, default=None
        Directory and file name for the model. When omitted, the wrapped
        algorithm's class name, or otherwise the model's class name, is used.

    path : str or pathlib.Path, default=Path("../models")
        Parent directory in which model directories are created.

    format : {"joblib", "pickle", "both"}, default="joblib"
        Serialization format or formats to write.

    metadata_format : {"json", "yaml", "both"} or None, default=None
        Optional metadata format or formats to write.

    Raises
    ------
    ValueError
        If `names` does not have one entry per model, or either format option
        is invalid.
    """

    # Validate the metadata_format paramater.
    if metadata_format not in {None, "json", "yaml", "both"}:
        raise ValueError(
            "metadata_format must be None, 'json', 'yaml', or 'both'."
        )

    # Infer the model name if not provided.
    name = (
        name
        if name is not None
        else (
            model._algorithm.__class__.__name__
            if hasattr(model, "_algorithm")
            else model.__class__.__name__
        )
    )

    # Create model directory.
    model_dir = Path(path) / name
    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Determine metadata_format to save.
    metadata_format = (
        ("json", "yaml")
        if metadata_format == "both"
        else (
            () if metadata_format is None 
            else (metadata_format,)
        )
    )

    # Determine format to save.
    format = (
        ("joblib", "pickle")
        if format == "both"
        else (format,)
    )

    if "joblib" in format:

        # Save the model using joblib.
        joblib.dump(
            value=model,
            filename=model_dir / f"{name}.joblib"
        )
    
    if "pickle" in format:

        # Save the model using pickle.
        with open(
            file=model_dir / f"{name}.pkl",
            mode="wb"
        ) as file:
            pickle.dump(
                obj=model, 
                file=file
            )

    # Save metadata if requested.
    if metadata_format:

        # Create metadata dictionary.
        metadata = {
            "model name": name,
            "model type": model.__class__.__name__,
            "model parameters": model.__dict__,
        }

    # Save metadata to JSON file.
    if "json" in metadata_format:
        with open(
            file=model_dir / "metadata.json",
            mode="w"
        ) as f:
            json.dump(
                obj=metadata,
                fp=f,
                indent=4,
                default=str
            )

    # Save metadata to YAML file.
    if "yaml" in metadata_format:
        with open(
            file=model_dir / "metadata.yaml",
            mode="w"
        ) as f:
            yaml.safe_dump(
                data=metadata,
                stream=f,
                sort_keys=False
            )