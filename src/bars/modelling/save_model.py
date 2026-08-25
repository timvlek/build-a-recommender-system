from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
import json

from surprise import AlgoBase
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
    serialization_format: SerializationFormat = "joblib",
    metadata_format: MetadataFormat | None = None,
) -> None:
    """
    Save a trained model, its metadata, and related artifacts to disk.

    Args:
        model (AlgoBase):
            The trained model pipeline to be saved.
        name (str | None):
            The name of the model directory. If None, the final pipeline
            step name is used.
        path (str | Path):
            Directory where the model and related files will be saved.
        serialization_format (SerializationFormat):
            The serialization format in which the model will be saved.
        metadata_format (StorageFormat):
            The metadata_format in which metadata will be saved.

    Raises:
        ValueError:
            If metadata_format is not one of None, 'json', 'yaml', or 'both'.

    Returns:
        None
    """

    # Validate metadata_format.
    if metadata_format is not None and metadata_format not in {"json", "yaml", "both"}:
        raise ValueError(
            "metadata_format must be 'json', 'yaml', or 'both'"
        )

    # Use the provided name, or default to the final pipeline step name.
    name = (
        name 
        if name is not None 
        else model.__class__.__name__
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
        else (metadata_format,)
    )

    # Determine serialization_format to save.
    serialization_format = (
        ("joblib", "pickle")
        if serialization_format == "both"
        else (serialization_format,)
    )
   
    if "joblib" in serialization_format:

        # Save the model using joblib.
        joblib.dump(
            value=model,
            filename=model_dir / "model.joblib"
        )
    
    if "pickle" in serialization_format:

        # Save the model using pickle.
        with open(
            file=model_dir / "model.pkl",
            mode="wb"
        ) as file:
            pickle.dump(
                obj=model, 
                file=file
            )

    # Save metadata if requested.
    if metadata_format is not None:

        # Create metadata dictionary.
        metadata = {
            "model name": name,
            "model type": model.__class__.__name__,
            "model parameters": model.__dict__,
        }

        # Save metadata in JOSN file.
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

        # Save metadata in YAML file.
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