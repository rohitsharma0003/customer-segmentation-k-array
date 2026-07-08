from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data.data_loader import load_mall_customers
from src.features.preprocessing import preprocess_for_clustering
from src.models.prediction import predict_customer_segment
from src.models.training import generate_metadata, train_kmeans_pipeline
from src.utils.config import resolve_path, CONFIG


@pytest.fixture(scope="session")
def sample_csv_path() -> Path:
    # Provide a safe loader path using the fixture CSV
    return resolve_path("tests/fixtures/sample.csv")


def _load_fixture_df(path: Path) -> pd.DataFrame:
    # Use pandas directly to avoid dataset loader requiring data/Mall_Customers.csv.
    return pd.read_csv(path)


def test_preprocessing_invalid_values_removed(sample_csv_path: Path) -> None:
    df = _load_fixture_df(sample_csv_path)
    res = preprocess_for_clustering(df, scaler=None)

    # Age must be > 0
    assert (res.cleaned_df["Age"] > 0).all()
    # Income must be >= 0
    assert (res.cleaned_df["Annual Income (k$)"] >= 0).all()
    # Spending score must be within 1..100 inclusive
    assert res.cleaned_df["Spending Score (1-100)"].between(1, 100, inclusive="both").all()


def test_feature_order_is_stable(sample_csv_path: Path) -> None:
    df = _load_fixture_df(sample_csv_path)
    res = preprocess_for_clustering(df, scaler=None)

    assert tuple(res.clustering_features_order) == tuple(CONFIG.clustering_features_raw)
    assert res.X_scaled.shape[1] == len(CONFIG.clustering_features_raw)


def test_scaler_transforms(sample_csv_path: Path) -> None:
    df = _load_fixture_df(sample_csv_path)
    res = preprocess_for_clustering(df, scaler=None)

    assert isinstance(res.X_scaled, np.ndarray)
    assert res.X_scaled.ndim == 2
    assert res.X_scaled.shape[1] == 3


def test_prediction_output(tmp_path: Path, sample_csv_path: Path) -> None:
    # Train a small model on fixture data and verify prediction works.
    df = _load_fixture_df(sample_csv_path)

    artifacts = train_kmeans_pipeline(df, k=3)
    models_root = tmp_path / "models"
    models_root.mkdir(parents=True, exist_ok=True)

    joblib.dump(artifacts.kmeans, models_root / "kmeans_model.pkl")
    joblib.dump(artifacts.scaler, models_root / "scaler.pkl")
    joblib.dump(artifacts.pca, models_root / "pca_model.pkl")

    metadata = generate_metadata(
        training_df=artifacts.cleaned_df,
        k=3,
        artifacts=artifacts,
        elbow_selected_k=3,
    )
    joblib.dump(metadata, models_root / "model_metadata.pkl")

    # Valid input
    pred = predict_customer_segment(age=30, income=40, spending_score=50, models_root=str(models_root))
    assert isinstance(pred.cluster_id, int)
    assert isinstance(pred.segment_name, str)
    assert isinstance(pred.distance_to_centroid, float)
    assert pred.distance_to_centroid >= 0.0
    assert "Age" in pred.input_summary
    assert "Annual Income" in pred.input_summary
    assert "Spending Score" in pred.input_summary
