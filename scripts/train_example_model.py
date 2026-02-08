#!/usr/bin/env python3
"""
Train and serialize an example model for testing the serving pipeline.

Trains a RandomForest classifier on the Iris dataset and saves it
as a .sml file that the serving pipeline can load.

Usage:
    python scripts/train_example_model.py
    python scripts/train_example_model.py --output models/iris.sml
    python scripts/train_example_model.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.serialization.sml_format import ModelSchema, save_model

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
        "--output",
        type=str,
        default="models/iris.sml",
        help="Output path for the serialized model (default: models/iris.sml).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data to use for testing (default: 0.2).",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Number of trees in the random forest (default: 100).",
    )
    args = parser.parse_args()

    # Load dataset
    logger.info("Loading Iris dataset...")
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=args.test_size, random_state=42
    )

    # Train model
    logger.info("Training RandomForest classifier (n_estimators=%d)...", args.n_estimators)
    clf = RandomForestClassifier(n_estimators=args.n_estimators, random_state=42)
    clf.fit(X_train, y_train)

    accuracy = clf.score(X_test, y_test)
    logger.info("Test accuracy: %.4f", accuracy)

    # Define schema matching the Iris feature names
    schema = ModelSchema(
        fields=[
            ("sepal_length", "double", False),
            ("sepal_width", "double", False),
            ("petal_length", "double", False),
            ("petal_width", "double", False),
        ]
    )

    # Serialize
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    save_model(
        model=clf,
        path=output_path,
        schema=schema,
        algorithm="RandomForest",
        model_type="classification",
        tags={"id": "iris", "version": "1"},
    )

    logger.info("Model saved to '%s'", output_path)
    logger.info("Completed successfully!")


if __name__ == "__main__":
    main()
