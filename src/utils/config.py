from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class ProjectConfig:
    project_name: str = "AI-Powered Customer Segmentation & Retail Analytics System"

    # Paths (resolved relative to repository root at runtime via helper)
    data_relpath: str = "data/Mall_Customers.csv"
    models_dir: str = "models"

    # Model artifact filenames
    kmeans_model_path: str = "models/kmeans_model.pkl"
    scaler_path: str = "models/scaler.pkl"
    pca_model_path: str = "models/pca_model.pkl"
    metadata_path: str = "models/model_metadata.pkl"

    # Required dataset columns (as commonly present in this dataset)
    required_columns: List[str] = (
        "CustomerID",
        "Gender",
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)",
    )

    # Clustering feature selection (must not include CustomerID)
    clustering_features_raw: List[str] = ("Age", "Annual Income (k$)", "Spending Score (1-100)")

    # UI friendly names
    feature_ui_names: dict[str, str] = None  # type: ignore[assignment]

    # Defaults
    default_k: int = 5
    k_min: int = 2
    k_max: int = 10

    random_state: int = 42
    n_components_pca: int = 2

    # Imputation rules
    numeric_impute_strategy: str = "median"
    categorical_impute_strategy: str = "mode"

    # Validation rules
    age_min_exclusive: float = 0.0
    income_min_inclusive: float = 0.0
    spending_score_min_inclusive: int = 1
    spending_score_max_inclusive: int = 100


def get_feature_ui_names() -> dict[str, str]:
    return {
        "Annual Income (k$)": "Annual Income",
        "Spending Score (1-100)": "Spending Score",
        "Age": "Age",
    }


def repo_root() -> Path:
    # src/utils/config.py -> src/utils -> src -> customer-segmentation -> repo root
    # parents[2] == customer-segmentation/
    return Path(__file__).resolve().parents[2]


CONFIG = ProjectConfig(feature_ui_names=get_feature_ui_names())


def resolve_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return repo_root() / p
