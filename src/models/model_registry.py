"""
In-memory model registry.

Manages the collection of loaded models, providing lookup by ID and
listing capabilities. Mirrors the TreeMap<String, InferenceModel>
in InferenceService.java.
"""

import logging
from typing import Optional

from src.models.metadata import ModelMetadata
from src.models.model_loader import ModelLoader
from src.serialization.sml_format import SerializedModel

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Registry that holds loaded models and provides lookup operations.

    The registry is populated at server startup and models are cached
    in memory for the lifetime of the application, matching the
    @ApplicationScoped behavior of Smile's InferenceService.

    Attributes:
        models: Dictionary mapping model IDs to SerializedModel instances.
    """

    def __init__(self) -> None:
        self._models: dict[str, SerializedModel] = {}
        self._loader = ModelLoader()

    def load(self, path: str) -> None:
        """Load models from a path into the registry.

        Args:
            path: Path to a .sml file or directory of .sml files.
        """
        loaded = self._loader.load_from_path(path)
        self._models.update(loaded)
        logger.info("Registry now contains %d model(s)", len(self._models))

    def list_models(self) -> list[str]:
        """Return a list of all registered model IDs.

        Mirrors InferenceService.models() which returns ArrayList of keys.

        Returns:
            Sorted list of model identifier strings.
        """
        return sorted(self._models.keys())

    def get_model(self, model_id: str) -> SerializedModel:
        """Retrieve a model by its ID.

        Mirrors InferenceService.getModel(String id) which throws
        NotFoundException if the model doesn't exist.

        Args:
            model_id: The model identifier.

        Returns:
            The SerializedModel instance.

        Raises:
            KeyError: If no model with the given ID is registered.
        """
        model = self._models.get(model_id)
        if model is None:
            raise KeyError(f"Model not found: {model_id}")
        return model

    def get_metadata(self, model_id: str) -> ModelMetadata:
        """Retrieve metadata for a model.

        Args:
            model_id: The model identifier.

        Returns:
            ModelMetadata for the requested model.

        Raises:
            KeyError: If no model with the given ID is registered.
        """
        model = self.get_model(model_id)
        return ModelMetadata.from_serialized_model(model)

    def find_model(self, model_id: str) -> Optional[SerializedModel]:
        """Look up a model without raising on miss.

        Args:
            model_id: The model identifier.

        Returns:
            The SerializedModel, or None if not found.
        """
        return self._models.get(model_id)

    @property
    def count(self) -> int:
        """Number of registered models."""
        return len(self._models)
