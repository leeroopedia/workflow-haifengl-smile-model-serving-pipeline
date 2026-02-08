"""
Model metadata representation.

Mirrors smile.serve.ModelMetadata from the Java implementation, providing
a structured view of model identity, algorithm, schema, and tags.
"""

from dataclasses import dataclass, field
from typing import Any

from src.serialization.sml_format import SerializedModel


@dataclass
class ModelMetadata:
    """Metadata about a loaded inference model.

    This is returned by the GET /v1/models/{id} endpoint and provides
    clients with the information needed to construct valid inference requests.

    Attributes:
        id: Model identifier in {name}-{version} format.
        algorithm: Name of the learning algorithm.
        model_type: Either "classification" or "regression".
        schema: Dictionary mapping field names to their type info.
        tags: Arbitrary metadata tags from the model.
    """
    id: str
    algorithm: str
    model_type: str
    schema: dict[str, dict[str, Any]]
    tags: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_serialized_model(cls, model: SerializedModel) -> "ModelMetadata":
        """Create metadata from a SerializedModel.

        Args:
            model: The loaded serialized model.

        Returns:
            A ModelMetadata instance.
        """
        return cls(
            id=model.id,
            algorithm=model.algorithm,
            model_type=model.model_type,
            schema=model.schema.to_dict(),
            tags=model.tags,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "id": self.id,
            "algorithm": self.algorithm,
            "model_type": self.model_type,
            "schema": self.schema,
            "tags": self.tags,
        }
