import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import FEATURE_COLS, METRICS_PATH, MODEL_PATH


def load_artifacts() -> tuple:
    model_path = Path(MODEL_PATH)
    metrics_path = Path(METRICS_PATH)
    if not model_path.exists() or not metrics_path.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Run 'python -m src.train' first."
        )

    pipeline = joblib.load(model_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return pipeline, metrics


def score_transactions(
    df: pd.DataFrame, pipeline, threshold: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    missing = [col for col in FEATURE_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    features = df[FEATURE_COLS]
    probabilities = pipeline.predict_proba(features)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    return probabilities, predictions
