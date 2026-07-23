"""
Model training pipeline for Heart Disease prediction.

Run as a script:

    python -m src.train

This will:
1. Load and clean the data (src.data_preprocessing)
2. Split into train/test (split happens BEFORE scaling to avoid data leakage)
3. Fit a StandardScaler on the training data only
4. Train several candidate models with cross-validation
5. Pick the best model by mean CV ROC-AUC
6. Evaluate the chosen model on the untouched test set
7. Persist the model, scaler, metrics, and feature importances to /models
"""

from __future__ import annotations

import json
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config
from src.data_preprocessing import get_feature_target_split, load_clean_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def get_candidate_models() -> dict:
    """Models compared during model selection.

    Kept to plain scikit-learn estimators (no extra dependencies like
    XGBoost/LightGBM) so the project runs anywhere with just
    requirements.txt installed.
    """
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE),
        "random_forest": RandomForestClassifier(
            n_estimators=300, random_state=config.RANDOM_STATE
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=config.RANDOM_STATE),
        "svm_rbf": SVC(probability=True, random_state=config.RANDOM_STATE),
    }


def select_best_model(X_train_scaled: np.ndarray, y_train: pd.Series) -> tuple[str, dict]:
    """Run stratified k-fold CV for each candidate and rank by mean ROC-AUC."""
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    results = {}
    for name, model in get_candidate_models().items():
        scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="roc_auc")
        results[name] = {"cv_roc_auc_mean": scores.mean(), "cv_roc_auc_std": scores.std()}
        logger.info("%-20s CV ROC-AUC: %.4f (+/- %.4f)", name, scores.mean(), scores.std())

    best_name = max(results, key=lambda k: results[k]["cv_roc_auc_mean"])
    logger.info("Selected best model: %s", best_name)
    return best_name, results


def evaluate_model(model, X_test_scaled, y_test) -> dict:
    """Compute the standard classification metrics on the held-out test set."""
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }
    return metrics


def get_feature_importance(model, feature_names: list) -> dict:
    """Extract a feature -> importance/coefficient mapping, model-agnostic."""
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = np.abs(model.coef_[0])
    else:
        return {}
    importance = dict(zip(feature_names, values.tolist()))
    return dict(sorted(importance.items(), key=lambda kv: kv[1], reverse=True))


def run_training_pipeline() -> dict:
    """End-to-end training pipeline. Returns the final metrics dict."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_clean_data()
    X, y = get_feature_target_split(df)

    # Split BEFORE scaling: the scaler must only ever see training data,
    # otherwise information from the test set leaks into feature scaling
    # (a common, subtle bug in the original version of this project).
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    best_name, cv_results = select_best_model(X_train_scaled, y_train)
    best_model = get_candidate_models()[best_name]
    best_model.fit(X_train_scaled, y_train)

    test_metrics = evaluate_model(best_model, X_test_scaled, y_test)
    feature_importance = get_feature_importance(best_model, list(X.columns))

    logger.info("Test accuracy: %.4f | ROC-AUC: %.4f", test_metrics["accuracy"], test_metrics["roc_auc"])

    # Persist artifacts
    joblib.dump(best_model, config.MODEL_PATH)
    joblib.dump(scaler, config.SCALER_PATH)

    full_report = {
        "best_model": best_name,
        "cv_results": cv_results,
        "test_metrics": test_metrics,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "features": list(X.columns),
    }
    with open(config.METRICS_PATH, "w") as f:
        json.dump(full_report, f, indent=2)

    with open(config.FEATURE_IMPORTANCE_PATH, "w") as f:
        json.dump(feature_importance, f, indent=2)

    logger.info("Saved model to %s", config.MODEL_PATH)
    logger.info("Saved scaler to %s", config.SCALER_PATH)
    logger.info("Saved metrics to %s", config.METRICS_PATH)

    return full_report


if __name__ == "__main__":
    run_training_pipeline()
