from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.utils.config import CONFIG

@dataclass(frozen=True)
class PreprocessResult:
    cleaned_df: pd.DataFrame
    X_scaled: np.ndarray
    scaler: StandardScaler
    clustering_features_order: tuple[str, ...]


class PreprocessingError(Exception):
    """User-facing safe preprocessing exception."""


def _remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    return df if len(df) == before else df


def _impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    # Numeric: median
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for c in numeric_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())

    # Categorical: mode
    categorical_cols = [c for c in df.columns if c not in numeric_cols]
    for c in categorical_cols:
        if df[c].isna().any():
            mode = df[c].mode(dropna=True)
            if not mode.empty:
                df[c] = df[c].fillna(mode.iloc[0])

    return df


def _coerce_expected_numeric(df: pd.DataFrame) -> pd.DataFrame:
    # Coerce known expected numeric columns
    for c in ["Age", "Annual Income (k$)", "Spending Score (1-100)"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _validate_and_filter(df: pd.DataFrame) -> pd.DataFrame:
    # Apply validation rules; invalid rows removed.
    # Age > 0
    valid = df["Age"] > CONFIG.age_min_exclusive
    # Annual Income >= 0
    valid &= df["Annual Income (k$)"] >= CONFIG.income_min_inclusive
    # Spending Score between 1 and 100
    valid &= df["Spending Score (1-100)"].between(
        CONFIG.spending_score_min_inclusive, CONFIG.spending_score_max_inclusive, inclusive="both"
    )

    filtered = df.loc[valid].copy()
    return filtered


def preprocess_for_clustering(df: pd.DataFrame, scaler: StandardScaler | None = None) -> PreprocessResult:
    """
    Clean and preprocess customer data for K-Means clustering.

    Returns:
      - cleaned_df: after removing duplicates/invalid rows
      - X_scaled: scaled feature matrix (Age, Annual Income, Spending Score)
      - scaler: fitted (if scaler not provided)
      - clustering_features_order: exact order of features used
    """
    if df is None or df.empty:
        raise PreprocessingError("Input dataset is empty.")

    # Ensure required columns exist at this stage.
    for c in CONFIG.required_columns:
        if c not in df.columns:
            raise PreprocessingError(f"Input dataset missing required column: {c}")

    # Work on copy
    work = df.copy()

    # Coerce numeric fields
    work = _coerce_expected_numeric(work)

    # Remove duplicates
    work = _remove_duplicates(work)

    # Impute missing
    work = _impute_missing_values(work)

    # Validate numerics; remove invalid values
    before = len(work)
    work = _validate_and_filter(work)
    if work.empty:
        raise PreprocessingError("All rows were filtered out due to invalid values. Check dataset ranges.")
    if len(work) < before:
        pass

    clustering_features = tuple(CONFIG.clustering_features_raw)
    # Drop rows with NaN in clustering features after imputation/filtering.
    work = work.dropna(subset=list(clustering_features)).reset_index(drop=True)

    X = work.loc[:, list(clustering_features)].to_numpy(dtype=float)

    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    return PreprocessResult(
        cleaned_df=work,
        X_scaled=X_scaled,
        scaler=scaler,
        clustering_features_order=clustering_features,
    )


def save_scaler(scaler: StandardScaler, output_path: str) -> None:
    joblib.dump(scaler, output_path)


def load_scaler(path: str) -> StandardScaler:
    return joblib.load(path)
