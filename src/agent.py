from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np


@dataclass
class PredictionResult:
    predicted_class: int
    confidence: float


class MLPredictionAgent:
    """A tiny agent that parses user input and returns model predictions."""

    REQUIRED_FEATURES: Tuple[str, ...] = ("feature_0", "feature_1", "feature_2", "feature_3")

    def __init__(self, model_path: str = "artifacts/model.joblib") -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at '{self.model_path}'. Run training first: python src/train.py"
            )
        self.model = joblib.load(self.model_path)

    def parse_input(self, raw_input: str) -> Dict[str, float]:
        """Parse comma-separated `key=value` pairs into numeric features."""
        values: Dict[str, float] = {}
        for chunk in raw_input.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            if "=" not in chunk:
                raise ValueError(f"Invalid token '{chunk}'. Expected key=value format.")
            key, val = [item.strip() for item in chunk.split("=", 1)]
            values[key] = float(val)

        missing = [feature for feature in self.REQUIRED_FEATURES if feature not in values]
        if missing:
            raise ValueError(f"Missing features: {missing}")

        return values

    def _to_vector(self, features: Dict[str, float]) -> np.ndarray:
        ordered: List[float] = [features[name] for name in self.REQUIRED_FEATURES]
        return np.array([ordered])

    def predict(self, raw_input: str) -> PredictionResult:
        parsed = self.parse_input(raw_input)
        vector = self._to_vector(parsed)

        pred = int(self.model.predict(vector)[0])
        proba = float(self.model.predict_proba(vector)[0][pred])
        return PredictionResult(predicted_class=pred, confidence=proba)

    def respond(self, raw_input: str) -> str:
        result = self.predict(raw_input)
        return (
            "Prediction complete. "
            f"Class={result.predicted_class}, Confidence={result.confidence:.3f}"
        )
