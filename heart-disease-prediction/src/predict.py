"""
Inference helpers shared by the Streamlit app and any future API layer.

Keeping this separate from app.py means the prediction logic is unit
testable and reusable (e.g. from a FastAPI endpoint) without importing
streamlit.
"""

from __future__ import annotations

from functools import lru_cache

import joblib
import pandas as pd

from src import config


@lru_cache(maxsize=1)
def load_artifacts():
    """Load model + scaler once and cache them in memory."""
    if not config.MODEL_PATH.exists() or not config.SCALER_PATH.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Train the model first with "
            "`python -m src.train`."
        )
    model = joblib.load(config.MODEL_PATH)
    scaler = joblib.load(config.SCALER_PATH)
    return model, scaler


def predict_single(record: dict) -> dict:
    """
    Predict heart disease risk for a single patient record.

    Parameters
    ----------
    record : dict
        Keys must match ``config.FEATURE_COLUMNS``.

    Returns
    -------
    dict with keys: prediction (0/1), label (str), probability (float 0-1)
    """
    model, scaler = load_artifacts()

    missing = set(config.FEATURE_COLUMNS) - set(record.keys())
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    X = pd.DataFrame([record])[config.FEATURE_COLUMNS]
    X_scaled = scaler.transform(X)

    prediction = int(model.predict(X_scaled)[0])
    probability = float(model.predict_proba(X_scaled)[0, 1])

    return {
        "prediction": prediction,
        "label": "Heart Disease Likely" if prediction == 1 else "No Heart Disease Detected",
        "probability": probability,
    }
