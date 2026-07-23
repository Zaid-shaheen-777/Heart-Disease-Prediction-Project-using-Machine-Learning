"""
Standalone evaluation report for the saved model.

Run as:

    python -m src.evaluate

Reloads the persisted model/scaler, recreates the same train/test split
used during training (same random_state), and prints a full
classification report + confusion matrix. Useful as a sanity check
after retraining, or in CI, without re-running the whole training loop.
"""

from __future__ import annotations

import json

import joblib
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src import config
from src.data_preprocessing import get_feature_target_split, load_clean_data


def main() -> None:
    if not config.MODEL_PATH.exists() or not config.SCALER_PATH.exists():
        raise FileNotFoundError(
            "No trained model found. Run `python -m src.train` first."
        )

    model = joblib.load(config.MODEL_PATH)
    scaler = joblib.load(config.SCALER_PATH)

    df = load_clean_data()
    X, y = get_feature_target_split(df)

    _, X_test, _, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)

    print("Classification report:\n")
    print(classification_report(y_test, y_pred))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    if config.METRICS_PATH.exists():
        with open(config.METRICS_PATH) as f:
            saved = json.load(f)
        print(f"\nModel type: {saved.get('best_model')}")
        print(f"Saved test ROC-AUC: {saved['test_metrics']['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
