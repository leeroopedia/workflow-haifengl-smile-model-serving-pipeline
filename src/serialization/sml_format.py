"""
Smile .sml model serialization format.

The .sml format is a pickle-based serialization that mirrors the Java Serializable
pattern used by Smile's original Java implementation. Models are saved with their
schema metadata, algorithm name, and version tags.

In the original Smile (Java), .sml files use Java ObjectOutputStream. This Python
implementation uses pickle with a wrapper that preserves the same metadata contract:
model object, schema, algorithm name, and tags (ID + VERSION).
"""

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class ModelSchema:
    """Schema describing the input features of a model.

    Mirrors smile.data.type.StructType from the Java implementation.

    Attributes:
        fields: List of (name, dtype, nullable) tuples describing each input field.
    """
    fields: list[tuple[str, str, bool]] = field(default_factory=list)

    def length(self) -> int:
        """Returns the number of fields in the schema."""
        return len(self.fields)

    def field_names(self) -> list[str]:
        """Returns a list of field names."""
        return [f[0] for f in self.fields]

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """Converts the schema to a dictionary representation."""
        return {
            name: {"type": dtype, "nullable": nullable}
            for name, dtype, nullable in self.fields
        }


@dataclass
class SerializedModel:
    """Container for a serialized Smile model.

    Mirrors smile.model.Model from the Java implementation. Wraps the trained
    classifier or regressor along with schema metadata and version tags.

    Attributes:
        model: The trained model object (e.g., sklearn estimator or custom model).
        schema: The input schema describing expected features.
        algorithm: Name of the learning algorithm (e.g., "RandomForest", "GBM").
        tags: Dictionary of metadata tags (must include "id" and "version").
        model_type: Either "classification" or "regression".
    """
    model: Any
    schema: ModelSchema
    algorithm: str
    tags: dict[str, str] = field(default_factory=lambda: {"id": "model", "version": "1"})
    model_type: str = "classification"

    @property
    def id(self) -> str:
        """Returns the model identifier in {name}-{version} format."""
        return f"{self.tags.get('id', 'model')}-{self.tags.get('version', '1')}"


def save_model(
    model: Any,
    path: str | Path,
    schema: ModelSchema,
    algorithm: str,
    model_type: str = "classification",
    tags: Optional[dict[str, str]] = None,
) -> Path:
    """Serialize a trained model to .sml format.

    This mirrors the Java pattern of serializing Model objects that contain
    the trained classifier/regressor, schema, and metadata tags.

    Args:
        model: The trained model object.
        path: File path to save the .sml file.
        schema: ModelSchema describing the input features.
        algorithm: Name of the training algorithm.
        model_type: Either "classification" or "regression".
        tags: Optional metadata tags. Must include "id" and "version" keys.
            Defaults to {"id": "model", "version": "1"}.

    Returns:
        The Path where the model was saved.

    Example:
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> clf = RandomForestClassifier().fit(X_train, y_train)
        >>> schema = ModelSchema(fields=[("sepal_length", "double", False), ...])
        >>> save_model(clf, "iris.sml", schema, "RandomForest", tags={"id": "iris", "version": "1"})
    """
    if tags is None:
        tags = {"id": "model", "version": "1"}

    path = Path(path)
    serialized = SerializedModel(
        model=model,
        schema=schema,
        algorithm=algorithm,
        tags=tags,
        model_type=model_type,
    )

    with open(path, "wb") as f:
        pickle.dump(serialized, f, protocol=pickle.HIGHEST_PROTOCOL)

    logger.info("Model saved to '%s' (algorithm=%s, id=%s)", path, algorithm, serialized.id)
    return path


def load_model(path: str | Path) -> SerializedModel:
    """Deserialize a model from .sml format.

    Mirrors smile.io.Read.object(Path) from the Java implementation, which
    reads a serialized object from a file using ObjectInputStream.

    Args:
        path: File path to the .sml model file.

    Returns:
        A SerializedModel containing the model, schema, and metadata.

    Raises:
        FileNotFoundError: If the model file does not exist.
        ValueError: If the file does not contain a valid SerializedModel.

    Example:
        >>> model = load_model("iris.sml")
        >>> print(model.id)
        iris-1
        >>> print(model.algorithm)
        RandomForest
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    with open(path, "rb") as f:
        obj = pickle.load(f)

    if not isinstance(obj, SerializedModel):
        raise ValueError(f"File '{path}' does not contain a valid SerializedModel (got {type(obj).__name__})")

    logger.info("Model loaded from '%s' (algorithm=%s, id=%s)", path, obj.algorithm, obj.id)
    return obj
