#!/usr/bin/env python3
"""
Test inference against a running serving instance.

Sends sample requests to the model serving API and prints responses.
Run this after starting the server with `python scripts/serve.py`.

Usage:
    python scripts/test_inference.py
    python scripts/test_inference.py --base-url http://localhost:8080
    python scripts/test_inference.py --model-id iris-1
    python scripts/test_inference.py --help
"""

import argparse
import json
import logging
import sys

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://localhost:8080",
        help="Base URL of the serving instance (default: http://localhost:8080).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Specific model ID to test. If not set, tests the first available model.",
    )
    args = parser.parse_args()

    base = args.base_url.rstrip("/")

    # Step 1: List models
    logger.info("--- Step 1: Discover Available Models ---")
    resp = requests.get(f"{base}/v1/models")
    resp.raise_for_status()
    models = resp.json()
    logger.info("Available models: %s", models)

    if not models:
        logger.error("No models available. Train and load a model first.")
        sys.exit(1)

    model_id = args.model_id or models[0]
    logger.info("Using model: %s", model_id)

    # Step 2: Get model metadata
    logger.info("--- Step 2: Get Model Metadata ---")
    resp = requests.get(f"{base}/v1/models/{model_id}")
    resp.raise_for_status()
    metadata = resp.json()
    logger.info("Metadata: %s", json.dumps(metadata, indent=2))

    # Step 3: Single JSON prediction
    logger.info("--- Step 3: Single JSON Prediction ---")
    sample_request = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    logger.info("Request: %s", json.dumps(sample_request))
    resp = requests.post(f"{base}/v1/models/{model_id}", json=sample_request)
    resp.raise_for_status()
    prediction = resp.json()
    logger.info("Response: %s", json.dumps(prediction, indent=2))

    # Step 4: Batch CSV streaming
    logger.info("--- Step 4: Batch CSV Streaming ---")
    csv_body = "5.1,3.5,1.4,0.2\n4.9,3.0,1.4,0.2\n7.0,3.2,4.7,1.4\n6.3,3.3,6.0,2.5\n"
    logger.info("Sending %d CSV lines...", csv_body.strip().count("\n") + 1)
    resp = requests.post(
        f"{base}/v1/models/{model_id}/stream",
        data=csv_body,
        headers={"Content-Type": "text/plain"},
    )
    resp.raise_for_status()
    logger.info("Stream response:\n%s", resp.text)

    # Step 5: Batch JSON streaming
    logger.info("--- Step 5: Batch JSON Streaming ---")
    json_lines = "\n".join([
        json.dumps({"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}),
        json.dumps({"sepal_length": 6.3, "sepal_width": 3.3, "petal_length": 6.0, "petal_width": 2.5}),
    ])
    resp = requests.post(
        f"{base}/v1/models/{model_id}/stream",
        data=json_lines,
        headers={"Content-Type": "application/json"},
    )
    resp.raise_for_status()
    logger.info("Stream response:\n%s", resp.text)

    logger.info("All tests passed!")


if __name__ == "__main__":
    main()
