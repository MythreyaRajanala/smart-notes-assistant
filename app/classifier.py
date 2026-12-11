"""Loads the trained model and turns its probabilities into a prediction.

The model file is written by train.py. It holds the fitted scikit-learn
pipeline and the Uncertain threshold chosen during training.
"""
from dataclasses import dataclass, field
from pathlib import Path

import joblib

from app.paths import MODEL_PATH


@dataclass
class Prediction:
    category: str        # best guess, always one of the four labels
    uncertain: bool      # True when the top probability is below the threshold
    confidence: float    # the top probability, 0 to 1
    probabilities: dict = field(default_factory=dict)


class NoteClassifier:
    def __init__(self, path: Path = MODEL_PATH):
        if not Path(path).exists():
            raise FileNotFoundError(f"No model at {path}. Run: python train.py")
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.threshold = float(bundle["threshold"])
        self.model_name = bundle["model_name"]

    def predict(self, text: str) -> Prediction:
        probs = self.pipeline.predict_proba([text])[0]
        classes = list(self.pipeline.classes_)
        best = int(probs.argmax())
        confidence = round(float(probs[best]), 4)
        return Prediction(
            category=str(classes[best]),
            uncertain=bool(confidence < self.threshold),
            confidence=confidence,
            probabilities={str(c): round(float(p), 4) for c, p in zip(classes, probs)},
        )
