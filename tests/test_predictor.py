"""Tests for the inference predictor."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression

from src.inference.predictor import Predictor
from src.inference.response import InferenceResponse
from src.serialization.sml_format import ModelSchema, SerializedModel, save_model, load_model


@pytest.fixture
def classification_model():
    """Create a classification model for testing."""
    np.random.seed(42)
    X = np.random.randn(100, 4)
    y = (X[:, 0] > 0).astype(int)
    clf = RandomForestClassifier(n_estimators=10, random_state=42)
    clf.fit(X, y)

    schema = ModelSchema(
        fields=[
            ("f1", "double", False),
            ("f2", "double", False),
            ("f3", "double", False),
            ("f4", "double", False),
        ]
    )
    return SerializedModel(
        model=clf,
        schema=schema,
        algorithm="RandomForest",
        tags={"id": "test", "version": "1"},
        model_type="classification",
    )


@pytest.fixture
def regression_model():
    """Create a regression model for testing."""
    np.random.seed(42)
    X = np.random.randn(100, 2)
    y = X[:, 0] * 3 + X[:, 1] + 1
    reg = LinearRegression()
    reg.fit(X, y)

    schema = ModelSchema(
        fields=[
            ("x1", "double", False),
            ("x2", "double", False),
        ]
    )
    return SerializedModel(
        model=reg,
        schema=schema,
        algorithm="LinearRegression",
        tags={"id": "linreg", "version": "1"},
        model_type="regression",
    )


class TestPredictorClassification:
    def test_predict_json(self, classification_model):
        predictor = Predictor(classification_model)
        response = predictor.predict_json({"f1": 1.0, "f2": 0.5, "f3": -0.3, "f4": 0.1})
        assert isinstance(response, InferenceResponse)
        assert response.prediction in (0, 1)
        assert response.probabilities is not None
        assert len(response.probabilities) == 2

    def test_predict_csv(self, classification_model):
        predictor = Predictor(classification_model)
        response = predictor.predict_csv("1.0,0.5,-0.3,0.1")
        assert isinstance(response, InferenceResponse)
        assert response.prediction in (0, 1)

    def test_predict_json_missing_field(self, classification_model):
        predictor = Predictor(classification_model)
        with pytest.raises(ValueError, match="Missing required field"):
            predictor.predict_json({"f1": 1.0, "f2": 0.5})

    def test_predict_csv_too_few_fields(self, classification_model):
        predictor = Predictor(classification_model)
        with pytest.raises(ValueError, match="too few"):
            predictor.predict_csv("1.0,0.5")


class TestPredictorRegression:
    def test_predict_json(self, regression_model):
        predictor = Predictor(regression_model)
        response = predictor.predict_json({"x1": 2.0, "x2": 1.0})
        assert isinstance(response, InferenceResponse)
        assert isinstance(response.prediction, float)
        assert response.probabilities is None

    def test_predict_csv(self, regression_model):
        predictor = Predictor(regression_model)
        response = predictor.predict_csv("2.0,1.0")
        assert isinstance(response.prediction, float)


class TestInferenceResponse:
    def test_to_dict_classification(self):
        resp = InferenceResponse(prediction=1, probabilities=[0.2, 0.8])
        d = resp.to_dict()
        assert d["prediction"] == 1
        assert d["probabilities"] == [0.2, 0.8]

    def test_to_dict_regression(self):
        resp = InferenceResponse(prediction=3.14)
        d = resp.to_dict()
        assert d["prediction"] == 3.14
        assert "probabilities" not in d

    def test_to_text_classification(self):
        resp = InferenceResponse(prediction=0, probabilities=[0.95, 0.05])
        text = resp.to_text()
        assert text == "0 0.950 0.050"

    def test_to_text_regression(self):
        resp = InferenceResponse(prediction=2.5)
        assert resp.to_text() == "2.5"
