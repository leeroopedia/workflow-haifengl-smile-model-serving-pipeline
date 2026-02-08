"""
Inference response representation.

Mirrors smile.serve.InferenceResponse, which carries a prediction value
and optional posterior probabilities for soft classifiers.
"""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class InferenceResponse:
    """Response from a model prediction.

    For classification models, prediction is the predicted class label (int).
    For soft classifiers, probabilities contains posterior class probabilities.
    For regression models, prediction is the predicted numeric value (float).

    Attributes:
        prediction: The predicted value (class label or regression value).
        probabilities: Optional posterior probabilities for soft classifiers.
    """
    prediction: float | int
    probabilities: Optional[list[float]] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary.

        Mirrors the JSON output produced by Jackson serialization in
        the Java implementation. Probabilities are formatted to 3 decimal places.
        """
        result: dict[str, Any] = {"prediction": self.prediction}
        if self.probabilities is not None:
            result["probabilities"] = [round(p, 3) for p in self.probabilities]
        return result

    def to_text(self) -> str:
        """Convert to a plain-text string for streaming responses.

        Mirrors InferenceResponse.toString() in the Java implementation,
        which outputs the prediction followed by space-separated probabilities.
        """
        s = str(self.prediction)
        if self.probabilities is not None:
            probs = " ".join(f"{p:.3f}" for p in self.probabilities)
            s += " " + probs
        return s
