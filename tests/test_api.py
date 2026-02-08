"""Tests for the REST API endpoints."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from src.api.app import create_app
from src.models.model_registry import ModelRegistry
from src.serialization.sml_format import ModelSchema, save_model

import tempfile
from pathlib import Path


@pytest.fixture
def registry_with_model():
    """Create a registry with a test model loaded."""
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

    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "test.sml"
        save_model(
            model=clf,
            path=model_path,
            schema=schema,
            algorithm="RandomForest",
            model_type="classification",
            tags={"id": "test", "version": "1"},
        )

        registry = ModelRegistry()
        registry.load(str(model_path))
        yield registry


@pytest.fixture
def client(registry_with_model):
    """Create a test client with a loaded model."""
    app = create_app(registry_with_model)
    return TestClient(app)


class TestListModels:
    def test_list_models(self, client):
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        models = resp.json()
        assert isinstance(models, list)
        assert "test-1" in models


class TestGetMetadata:
    def test_get_metadata(self, client):
        resp = client.get("/v1/models/test-1")
        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == "test-1"
        assert data["algorithm"] == "RandomForest"
        assert "f1" in data["schema"]

    def test_get_metadata_not_found(self, client):
        resp = client.get("/v1/models/nonexistent-1")
        assert resp.status_code == 404


class TestPredict:
    def test_predict_json(self, client):
        resp = client.post(
            "/v1/models/test-1",
            json={"f1": 1.0, "f2": 0.5, "f3": -0.3, "f4": 0.1},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "prediction" in data

    def test_predict_bad_request(self, client):
        resp = client.post("/v1/models/test-1", json={"f1": 1.0})
        assert resp.status_code == 400

    def test_predict_model_not_found(self, client):
        resp = client.post("/v1/models/nope-1", json={"f1": 1.0})
        assert resp.status_code == 404


class TestStream:
    def test_stream_csv(self, client):
        csv_body = "1.0,0.5,-0.3,0.1\n-1.0,0.2,0.8,-0.5\n"
        resp = client.post(
            "/v1/models/test-1/stream",
            content=csv_body,
            headers={"Content-Type": "text/plain"},
        )
        assert resp.status_code == 200
        lines = resp.text.strip().split("\n")
        assert len(lines) == 2

    def test_stream_json(self, client):
        import json
        json_lines = "\n".join([
            json.dumps({"f1": 1.0, "f2": 0.5, "f3": -0.3, "f4": 0.1}),
            json.dumps({"f1": -1.0, "f2": 0.2, "f3": 0.8, "f4": -0.5}),
        ])
        resp = client.post(
            "/v1/models/test-1/stream",
            content=json_lines,
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 200
        lines = resp.text.strip().split("\n")
        assert len(lines) == 2
