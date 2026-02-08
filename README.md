# Smile Model Serving Pipeline

> Serialize trained machine learning models from the Smile library and deploy them as a REST API for real-time and batch inference.

## Overview

### What is this?

This project implements an end-to-end pipeline for serving trained Smile machine learning models over HTTP. It takes serialized model files (`.sml` format), loads them into an inference server at startup, and exposes prediction endpoints that accept JSON or CSV input. Clients can discover available models, retrieve metadata, make single predictions, or stream batch predictions.

### Why use this?

Deploying ML models to production typically requires bridging the gap between training environments and serving infrastructure. This pipeline provides that bridge: once you've trained a classification or regression model, you can serialize it and immediately serve it through a standard REST API without writing custom serving code for each model.

### When to use this?

Use this pipeline when you have trained Smile classification or regression models that need to be:

- Served as a microservice behind a REST API
- Queried for single predictions in real time
- Used for batch inference over CSV or JSON streams
- Deployed in containers for scalable serving

**Example use cases:**
- Deploy an Iris species classifier as a prediction API
- Serve a regression model for real-time price estimation
- Process batch prediction files through a streaming endpoint
- Integrate ML predictions into a web application backend

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-haifengl-smile-model-serving-pipeline.git
cd workflow-haifengl-smile-model-serving-pipeline
pip install -r requirements.txt
```

### Basic Usage

**1. Train and serialize an example model:**

```bash
python scripts/train_example_model.py --output models/iris.sml
```

**2. Start the inference server:**

```bash
python scripts/serve.py --model-path models/
```

**3. Test predictions:**

```bash
# List available models
curl http://localhost:8080/v1/models

# Get model metadata
curl http://localhost:8080/v1/models/iris-1

# Single prediction (JSON)
curl -X POST http://localhost:8080/v1/models/iris-1 \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'

# Batch predictions (CSV stream)
curl -X POST http://localhost:8080/v1/models/iris-1/stream \
  -H "Content-Type: text/plain" \
  -d '5.1,3.5,1.4,0.2
4.9,3.0,1.4,0.2
7.0,3.2,4.7,1.4'
```

Or use the test script:

```bash
python scripts/test_inference.py --base-url http://localhost:8080
```

---

## Project Structure

```
workflow-haifengl-smile-model-serving-pipeline/
├── README.md
├── requirements.txt
├── Dockerfile
├── config/
│   └── serving_config.yaml      # Server and model configuration
├── src/
│   ├── api/
│   │   └── app.py               # FastAPI REST endpoints
│   ├── models/
│   │   ├── model_loader.py      # Load .sml files from disk
│   │   ├── model_registry.py    # In-memory model registry
│   │   └── metadata.py          # Model metadata representation
│   ├── inference/
│   │   ├── predictor.py         # Prediction engine (JSON + CSV input)
│   │   └── response.py          # Inference response format
│   └── serialization/
│       └── sml_format.py        # .sml serialization format
├── scripts/
│   ├── serve.py                 # Start the inference server
│   ├── train_example_model.py   # Train and export a demo model
│   └── test_inference.py        # Test a running server
└── tests/
    ├── test_serialization.py    # Serialization unit tests
    ├── test_predictor.py        # Predictor unit tests
    └── test_api.py              # API endpoint integration tests
```

**Why this structure?**

This follows the inference/serving pattern: models are loaded from serialized artifacts, managed in a registry, and exposed through API endpoints. The separation of `serialization/`, `models/`, `inference/`, and `api/` mirrors the layered architecture of the original Smile Serve module (InferenceService -> InferenceModel -> InferenceResource) while using Python conventions.

---

## Configuration

### YAML Configuration

Edit `config/serving_config.yaml` to customize the server:

```yaml
server:
  host: "0.0.0.0"
  port: 8080
  workers: 4

models:
  path: "../model"

inference:
  max_batch_size: 1000
  timeout: 30

logging:
  level: "INFO"
```

Then start with:

```bash
python scripts/serve.py --config config/serving_config.yaml
```

### Command-Line Arguments

All settings can also be passed directly:

```bash
python scripts/serve.py --model-path ./models --host 0.0.0.0 --port 9090 --workers 2
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model-path` | Path to .sml file or directory of .sml files | `../model` |
| `--host` | Host to bind the server to | `0.0.0.0` |
| `--port` | Port to listen on | `8080` |
| `--workers` | Number of worker processes | `1` |
| `--config` | Path to YAML configuration file | None |
| `--log-level` | Logging verbosity (debug/info/warning/error) | `info` |

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Train and Serialize a Model

Any scikit-learn compatible model can be serialized using the `.sml` format:

```python
from src.serialization.sml_format import ModelSchema, save_model
from sklearn.ensemble import RandomForestClassifier

# Train your model
clf = RandomForestClassifier().fit(X_train, y_train)

# Define the input schema
schema = ModelSchema(fields=[
    ("feature_1", "double", False),
    ("feature_2", "double", False),
])

# Serialize to .sml
save_model(
    model=clf,
    path="models/my_model.sml",
    schema=schema,
    algorithm="RandomForest",
    model_type="classification",
    tags={"id": "my_model", "version": "1"},
)
```

#### Step 2: Start the Server

```bash
python scripts/serve.py --model-path models/
```

The server loads all `.sml` files from the directory at startup.

#### Step 3: Discover Models

```bash
curl http://localhost:8080/v1/models
# Returns: ["my_model-1"]

curl http://localhost:8080/v1/models/my_model-1
# Returns: {"id": "my_model-1", "algorithm": "RandomForest", "schema": {...}, ...}
```

#### Step 4: Send Predictions

**JSON request:**
```bash
curl -X POST http://localhost:8080/v1/models/my_model-1 \
  -H "Content-Type: application/json" \
  -d '{"feature_1": 1.5, "feature_2": 2.3}'
```

**Response:**
```json
{"prediction": 0, "probabilities": [0.95, 0.05]}
```

#### Step 5: Batch Streaming

Send newline-delimited CSV or JSON for batch processing:

```bash
curl -X POST http://localhost:8080/v1/models/my_model-1/stream \
  -H "Content-Type: text/plain" \
  -d '1.5,2.3
3.1,0.7
-0.5,1.2'
```

### Docker Deployment

```bash
docker build -t smile-serving .
docker run -p 8080:8080 -v ./models:/app/models smile-serving
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/v1/models` | List all loaded model IDs |
| `GET` | `/v1/models/{id}` | Get metadata for a specific model |
| `POST` | `/v1/models/{id}` | Single inference (JSON body) |
| `POST` | `/v1/models/{id}/stream` | Batch inference (CSV or JSON lines) |

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints throughout.

```bash
# Type checking (optional)
mypy src/
```

---

## Architecture

This pipeline mirrors the [Smile Serve](https://github.com/haifengl/smile) module architecture:

| Smile (Java) | This Pipeline (Python) |
|--------------|----------------------|
| `InferenceService` | `ModelRegistry` + `ModelLoader` |
| `InferenceModel` | `Predictor` |
| `InferenceResource` | `src/api/app.py` (FastAPI) |
| `InferenceResponse` | `InferenceResponse` |
| `InferenceServiceConfig` | `config/serving_config.yaml` |
| `ModelMetadata` | `ModelMetadata` |
| `Read.object()` | `load_model()` |
| Quarkus / JAX-RS | FastAPI / Uvicorn |

---

## References

- [Smile - Statistical Machine Intelligence & Learning Engine](https://github.com/haifengl/smile)
- [Smile Documentation](https://haifengl.github.io/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Quarkus Guides](https://quarkus.io/guides/) (original Java server framework)

---

## License

This project is provided under the GNU General Public License v3.0, consistent with the Smile library.
