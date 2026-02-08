#!/usr/bin/env python3
"""
Start the Smile Model Serving Pipeline inference server.

Loads trained models from .sml files and exposes them via REST API endpoints
for single and batch predictions.

Usage:
    python scripts/serve.py --model-path ./models
    python scripts/serve.py --model-path ./models/iris.sml --port 8080
    python scripts/serve.py --config config/serving_config.yaml
    python scripts/serve.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import uvicorn
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.api.app import create_app
from src.models.model_registry import ModelRegistry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to a .sml model file or directory of .sml files.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML configuration file.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to bind the server to (default: 0.0.0.0).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port to listen on (default: 8080).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes (default: 1).",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="info",
        choices=["debug", "info", "warning", "error"],
        help="Log level (default: info).",
    )
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Configuration dictionary.
    """
    with open(config_path) as f:
        return yaml.safe_load(f)


def main() -> None:
    args = parse_args()

    # Resolve configuration
    model_path = args.model_path
    host = args.host
    port = args.port
    workers = args.workers

    if args.config:
        config = load_config(args.config)
        if model_path is None:
            model_path = config.get("models", {}).get("path", "../model")
        host = config.get("server", {}).get("host", host)
        port = config.get("server", {}).get("port", port)
        workers = config.get("server", {}).get("workers", workers)

    if model_path is None:
        model_path = "../model"

    # Load models into registry
    registry = ModelRegistry()
    logger.info("Loading models from '%s'...", model_path)
    try:
        registry.load(model_path)
    except FileNotFoundError:
        logger.error("Model path not found: %s", model_path)
        logger.info("Create the directory and add .sml model files, or use --model-path to specify a different path.")
        sys.exit(1)

    if registry.count == 0:
        logger.warning("No models loaded. The server will start but all prediction endpoints will return 404.")

    logger.info("Loaded %d model(s): %s", registry.count, registry.list_models())

    # Create and run the app
    app = create_app(registry)
    logger.info("Starting server on %s:%d", host, port)

    uvicorn.run(
        app,
        host=host,
        port=port,
        workers=workers,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
