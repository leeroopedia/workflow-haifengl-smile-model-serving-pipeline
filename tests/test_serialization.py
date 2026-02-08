"""Tests for model serialization and deserialization."""

import tempfile
from pathlib import Path

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
import numpy as np

from src.serialization.sml_format import ModelSchema, SerializedModel, load_model, save_model


@pytest.fixture
def iris_classifier():
    """Train a simple classifier for testing."""
    np.random.seed(42)
    X = np.random.randn(100, 4)
    y = (X[:, 0] > 0).astype(int)
    clf = RandomForestClassifier(n_estimators=10, random_state=42)
    clf.fit(X, y)
    return clf


@pytest.fixture
def iris_schema():
    """Create a schema matching the Iris dataset."""
    return ModelSchema(
        fields=[
            ("sepal_length", "double", False),
            ("sepal_width", "double", False),
            ("petal_length", "double", False),
            ("petal_width", "double", False),
        ]
    )


class TestModelSchema:
    def test_length(self, iris_schema):
        assert iris_schema.length() == 4

    def test_field_names(self, iris_schema):
        assert iris_schema.field_names() == [
            "sepal_length", "sepal_width", "petal_length", "petal_width"
        ]

    def test_to_dict(self, iris_schema):
        d = iris_schema.to_dict()
        assert "sepal_length" in d
        assert d["sepal_length"]["type"] == "double"
        assert d["sepal_length"]["nullable"] is False


class TestSaveAndLoad:
    def test_save_and_load_classifier(self, iris_classifier, iris_schema):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.sml"
            save_model(
                model=iris_classifier,
                path=path,
                schema=iris_schema,
                algorithm="RandomForest",
                model_type="classification",
                tags={"id": "test", "version": "1"},
            )
            assert path.exists()

            loaded = load_model(path)
            assert isinstance(loaded, SerializedModel)
            assert loaded.id == "test-1"
            assert loaded.algorithm == "RandomForest"
            assert loaded.model_type == "classification"
            assert loaded.schema.length() == 4

    def test_save_and_load_regressor(self, iris_schema):
        X = np.random.randn(50, 4)
        y = X[:, 0] * 2 + 1
        reg = LinearRegression()
        reg.fit(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "reg.sml"
            save_model(
                model=reg,
                path=path,
                schema=iris_schema,
                algorithm="LinearRegression",
                model_type="regression",
                tags={"id": "regressor", "version": "2"},
            )
            loaded = load_model(path)
            assert loaded.id == "regressor-2"
            assert loaded.model_type == "regression"

    def test_load_nonexistent(self):
        with pytest.raises(FileNotFoundError):
            load_model("/nonexistent/path.sml")

    def test_model_id_default_tags(self, iris_classifier, iris_schema):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "default.sml"
            save_model(
                model=iris_classifier,
                path=path,
                schema=iris_schema,
                algorithm="RF",
            )
            loaded = load_model(path)
            assert loaded.id == "model-1"
