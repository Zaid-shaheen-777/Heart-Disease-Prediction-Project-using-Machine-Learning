"""
Data loading and cleaning utilities.

This module is intentionally free of any model-training code so it can
be imported both by the training pipeline (`train.py`) and by the
Streamlit app (`app.py`) without pulling in scikit-learn estimators.
"""

from __future__ import annotations

import logging

import pandas as pd

from src import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_raw_data(path=config.RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV exactly as shipped (no cleaning applied yet)."""
    df = pd.read_csv(path)
    logger.info("Loaded raw data: %d rows, %d columns", *df.shape)
    return df


def clean_data(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """
    Clean the raw heart disease dataframe.

    Steps (in order, each justified by an issue found during EDA):
    1. ``chol`` is stored as a string column because of a stray non-numeric
       entry ("fff"); coerce to numeric so it can be used by any model.
    2. Impute the resulting/pre-existing missing values in ``chol`` and
       ``thalach`` with the column median (robust to outliers, unlike the
       mean, and keeps the row instead of dropping it).
    3. Drop exact duplicate rows. The raw file contains ~660 duplicated
       records (a known artifact of how this dataset was assembled from
       repeated UCI samples) which, if left in, inflate the apparent
       accuracy of any train/test split because the same patient can end
       up in both sets.
    4. Reset the index after row removal.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe as returned by :func:`load_raw_data`.
    drop_duplicates : bool
        Whether to drop duplicate rows. Exposed as a flag mainly so the
        EDA notebook can demonstrate the "before/after" effect.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe, ready for feature/target split.
    """
    df = df.copy()

    # 1 & 2. Fix `chol`
    df["chol"] = pd.to_numeric(df["chol"], errors="coerce")
    df["chol"] = df["chol"].fillna(df["chol"].median())

    # `thalach` already numeric but has genuine missing values in the raw file
    df["thalach"] = df["thalach"].fillna(df["thalach"].median())

    n_before = len(df)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
        logger.info(
            "Dropped %d duplicate rows (%d -> %d)",
            n_before - len(df), n_before, len(df),
        )

    # Defensive: make sure every expected column exists
    missing_cols = set(config.FEATURE_COLUMNS + [config.TARGET_COLUMN]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Expected columns missing from data: {missing_cols}")

    return df


def get_feature_target_split(df: pd.DataFrame):
    """Split a cleaned dataframe into X (features) and y (target)."""
    X = df[config.FEATURE_COLUMNS].copy()
    y = df[config.TARGET_COLUMN].copy()
    return X, y


def load_clean_data() -> pd.DataFrame:
    """Convenience wrapper: load raw data and immediately clean it."""
    return clean_data(load_raw_data())


if __name__ == "__main__":
    raw = load_raw_data()
    clean = clean_data(raw)
    print(clean.describe(include="all").T)
