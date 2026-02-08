"""
Model loader for .sml model files.

Mirrors the loading logic from smile.serve.InferenceService, which scans
a directory or loads a single .sml file at startup. Each loaded model is
wrapped in an InferenceModel with its ID derived from tags.
"""

import logging
from pathlib import Path

from src.serialization.sml_format import SerializedModel, load_model

logger = logging.getLogger(__name__)


class ModelLoader:
    """Loads serialized .sml model files from disk.

    Supports loading a single model file or scanning a directory for all
    .sml files. This mirrors the behavior of InferenceService's constructor
    in the Smile Java implementation.

    Example:
        >>> loader = ModelLoader()
        >>> models = loader.load_from_path("./models")
        >>> for model_id, model in models.items():
        ...     print(f"Loaded: {model_id}")
    """

    def load_from_path(self, path: str | Path) -> dict[str, SerializedModel]:
        """Load models from a file path or directory.

        If the path points to a regular file, loads that single model.
        If the path points to a directory, loads all .sml files in it.

        Args:
            path: Path to a .sml file or directory containing .sml files.

        Returns:
            Dictionary mapping model IDs to SerializedModel instances.

        Raises:
            FileNotFoundError: If the path does not exist.
        """
        path = Path(path).resolve()

        if path.is_file():
            return self._load_single(path)
        elif path.is_dir():
            return self._load_directory(path)
        else:
            raise FileNotFoundError(f"Path does not exist: {path}")

    def _load_single(self, path: Path) -> dict[str, SerializedModel]:
        """Load a single model file.

        Args:
            path: Path to the .sml file.

        Returns:
            Dictionary with one entry mapping model ID to the model.
        """
        model = load_model(path)
        logger.info("Loaded model '%s' from '%s'", model.id, path)
        return {model.id: model}

    def _load_directory(self, directory: Path) -> dict[str, SerializedModel]:
        """Scan a directory and load all .sml files.

        Mirrors the InferenceService constructor logic:
        - List all files in the directory
        - Filter for .sml extension
        - Load each one and register by model ID

        Args:
            directory: Path to the model directory.

        Returns:
            Dictionary mapping model IDs to SerializedModel instances.
        """
        models: dict[str, SerializedModel] = {}

        sml_files = sorted(directory.glob("*.sml"))
        if not sml_files:
            logger.warning("No .sml files found in '%s'", directory)
            return models

        for file_path in sml_files:
            try:
                model = load_model(file_path)
                models[model.id] = model
                logger.info("Loaded model '%s' from '%s'", model.id, file_path)
            except Exception:
                logger.exception("Failed to load model from '%s'", file_path)

        logger.info("Loaded %d model(s) from '%s'", len(models), directory)
        return models
