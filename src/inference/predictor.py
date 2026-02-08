"""
Prediction engine for loaded models.

Mirrors smile.serve.InferenceModel.predict(), which handles both JSON
and CSV input, dispatches to classification or regression models, and
returns InferenceResponse objects.
"""

import csv
import io
import logging
from typing import Any

import numpy as np

from src.inference.response import InferenceResponse
from src.serialization.sml_format import SerializedModel

logger = logging.getLogger(__name__)


class Predictor:
    """Performs inference using a loaded SerializedModel.

    Handles input parsing (JSON dict or CSV string), feature extraction
    according to the model schema, and dispatches to the underlying model's
    predict method.

    Args:
        model: A loaded SerializedModel instance.
    """

    def __init__(self, model: SerializedModel) -> None:
        self._model = model
        self._schema = model.schema
        self._is_soft = self._check_soft_classifier()

    def _check_soft_classifier(self) -> bool:
        """Check if the model supports probability predictions.

        Returns True if the model has a predict_proba method (sklearn convention)
        or equivalent soft classification capability.
        """
        return (
            self._model.model_type == "classification"
            and hasattr(self._model.model, "predict_proba")
        )

    def predict_json(self, request: dict[str, Any]) -> InferenceResponse:
        """Perform inference from a JSON (dict) request.

        Mirrors InferenceModel.predict(JsonObject request). Extracts feature
        values from the JSON keys based on the model schema.

        Args:
            request: Dictionary with feature names as keys and values matching
                the model schema field types.

        Returns:
            InferenceResponse with prediction and optional probabilities.

        Raises:
            ValueError: If the request is missing required fields.
        """
        features = self._extract_features_from_json(request)
        return self._predict(features)

    def predict_csv(self, line: str) -> InferenceResponse:
        """Perform inference from a CSV line.

        Mirrors InferenceModel.predict(String request). Parses comma-separated
        values in schema field order.

        Args:
            line: A single CSV line with values in schema field order.

        Returns:
            InferenceResponse with prediction and optional probabilities.

        Raises:
            ValueError: If the CSV has too few fields.
        """
        features = self._extract_features_from_csv(line)
        return self._predict(features)

    def _predict(self, features: np.ndarray) -> InferenceResponse:
        """Run the model on extracted features.

        Dispatches to classification (with optional probabilities) or
        regression based on model_type.

        Args:
            features: 1D numpy array of input feature values.

        Returns:
            InferenceResponse with prediction and optional probabilities.
        """
        X = features.reshape(1, -1)

        if self._model.model_type == "classification":
            prediction = int(self._model.model.predict(X)[0])
            probabilities = None
            if self._is_soft:
                probabilities = self._model.model.predict_proba(X)[0].tolist()
            return InferenceResponse(prediction=prediction, probabilities=probabilities)
        else:
            prediction = float(self._model.model.predict(X)[0])
            return InferenceResponse(prediction=prediction)

    def _extract_features_from_json(self, request: dict[str, Any]) -> np.ndarray:
        """Extract features from a JSON dict in schema order.

        Mirrors InferenceModel.json(JsonObject values), which iterates over
        schema fields and pulls each value from the JSON object.

        Args:
            request: Dictionary of feature name -> value.

        Returns:
            Numpy array of feature values in schema field order.

        Raises:
            ValueError: If the request is missing required fields.
        """
        field_names = self._schema.field_names()
        if len(request) < self._schema.length():
            raise ValueError(
                f"Request has {len(request)} field(s), expected at least {self._schema.length()}"
            )

        values = []
        for name in field_names:
            if name not in request:
                raise ValueError(f"Missing required field: {name}")
            values.append(float(request[name]))

        return np.array(values, dtype=np.float64)

    def _extract_features_from_csv(self, line: str) -> np.ndarray:
        """Extract features from a CSV line in schema field order.

        Mirrors InferenceModel.csv(String line), which splits on comma
        and converts each value according to the schema field type.

        Args:
            line: Comma-separated values string.

        Returns:
            Numpy array of feature values.

        Raises:
            ValueError: If the CSV has too few fields or contains unparseable values.
        """
        reader = csv.reader(io.StringIO(line))
        values_str = next(reader)

        if len(values_str) < self._schema.length():
            raise ValueError(
                f"CSV has {len(values_str)} field(s), expected at least {self._schema.length()}"
            )

        try:
            values = [float(v) for v in values_str[: self._schema.length()]]
        except ValueError as e:
            raise ValueError(f"Failed to parse CSV values: {e}") from e

        return np.array(values, dtype=np.float64)
