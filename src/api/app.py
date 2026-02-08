"""
FastAPI application for model serving.

Mirrors the Quarkus JAX-RS endpoints in smile.serve.InferenceResource:
- GET  /v1/models           - List loaded models
- GET  /v1/models/{id}      - Get model metadata
- POST /v1/models/{id}      - Single inference request
- POST /v1/models/{id}/stream - Batch streaming inference
"""

import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from src.inference.predictor import Predictor
from src.inference.response import InferenceResponse
from src.models.model_registry import ModelRegistry

logger = logging.getLogger(__name__)


def create_app(registry: ModelRegistry) -> FastAPI:
    """Create and configure the FastAPI application.

    Sets up all REST endpoints that mirror the Smile Serve InferenceResource:
    - GET  /v1/models           -> list()
    - GET  /v1/models/{id}      -> get()
    - POST /v1/models/{id}      -> predict()
    - POST /v1/models/{id}/stream -> stream()

    Args:
        registry: The model registry containing loaded models.

    Returns:
        Configured FastAPI application instance.
    """
    app = FastAPI(
        title="Smile Model Serving Pipeline",
        description="REST API for serving trained Smile ML models. "
        "Mirrors the Quarkus-based Smile Serve module.",
        version="1.0.0",
    )

    # Cache predictors so we don't reconstruct them on every request
    _predictors: dict[str, Predictor] = {}

    def _get_predictor(model_id: str) -> Predictor:
        """Get or create a Predictor for the given model ID."""
        if model_id not in _predictors:
            try:
                model = registry.get_model(model_id)
            except KeyError:
                raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
            _predictors[model_id] = Predictor(model)
        return _predictors[model_id]

    @app.get("/v1/models", response_model=list[str])
    def list_models() -> list[str]:
        """List all available model IDs.

        Mirrors GET /models in InferenceResource.list().
        """
        return registry.list_models()

    @app.get("/v1/models/{model_id}")
    def get_model_metadata(model_id: str) -> dict[str, Any]:
        """Get metadata for a specific model.

        Mirrors GET /models/{id} in InferenceResource.get().
        Returns model ID, algorithm, schema, and tags.

        Args:
            model_id: The model identifier.
        """
        try:
            metadata = registry.get_metadata(model_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
        return metadata.to_dict()

    @app.post("/v1/models/{model_id}")
    def predict(model_id: str, request: dict[str, Any]) -> dict[str, Any]:
        """Perform a single inference request.

        Mirrors POST /models/{id} in InferenceResource.predict().
        Accepts a JSON body with feature names as keys.

        Args:
            model_id: The model identifier.
            request: JSON body with feature values.
        """
        predictor = _get_predictor(model_id)
        try:
            response = predictor.predict_json(request)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return response.to_dict()

    @app.post("/v1/models/{model_id}/stream")
    async def stream_predictions(model_id: str, request: Request) -> StreamingResponse:
        """Process batch predictions via streaming.

        Mirrors POST /models/{id}/stream in InferenceResource.csv().
        Accepts a body of newline-delimited JSON or CSV records.
        Returns predictions line by line.

        Args:
            model_id: The model identifier.
            request: The incoming HTTP request with streaming body.
        """
        predictor = _get_predictor(model_id)
        content_type = request.headers.get("content-type", "text/plain")
        is_json = "application/json" in content_type

        body = await request.body()
        lines = body.decode("utf-8").strip().split("\n")

        async def generate():
            import json
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    if is_json:
                        data = json.loads(line)
                        response = predictor.predict_json(data)
                    else:
                        response = predictor.predict_csv(line)
                    yield response.to_text() + "\n"
                except Exception as e:
                    logger.error("Error processing line: %s", e)
                    yield f"ERROR: {e}\n"

        return StreamingResponse(generate(), media_type="text/plain")

    return app
