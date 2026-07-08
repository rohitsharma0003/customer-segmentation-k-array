from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

# Ensure `src` is importable when executed from anywhere:
# (this file is in <repo_root>/scripts/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_loader import load_mall_customers, DataLoadingError
from src.features.preprocessing import save_scaler, preprocess_for_clustering
from src.models.evaluation import compute_elbow, compute_silhouette_scores
from src.models.training import generate_metadata, train_kmeans_pipeline
from src.utils.config import CONFIG, resolve_path
from src.utils.logger import get_logger

logger = get_logger("customer-segmentation")


def main() -> None:
    repo_root = resolve_path(".")

    try:
        df = load_mall_customers()
    except DataLoadingError as e:
        print(f"Training aborted: {e}")
        return

    try:
        # Elbow & silhouette computations (on scaled features)
        # Preprocess first to reuse scaler for evaluation.
        prep = preprocess_for_clustering(df, scaler=None)

        elbow = compute_elbow(
            prep.X_scaled,
            k_min=CONFIG.k_min,
            k_max=CONFIG.k_max,
            selected_k=CONFIG.default_k,
        )
        silhouette = compute_silhouette_scores(
            prep.X_scaled,
            k_min=CONFIG.k_min,
            k_max=CONFIG.k_max,
        )

        selected_k = CONFIG.default_k if CONFIG.default_k in elbow.ks else elbow.ks[len(elbow.ks) // 2]

        artifacts = train_kmeans_pipeline(df, k=selected_k)

        # Save artifacts
        models_dir = resolve_path(CONFIG.models_dir)
        models_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(artifacts.kmeans, models_dir / "kmeans_model.pkl")
        joblib.dump(artifacts.scaler, models_dir / "scaler.pkl")
        joblib.dump(artifacts.pca, models_dir / "pca_model.pkl")

        metadata = generate_metadata(
            training_df=artifacts.cleaned_df,
            k=selected_k,
            artifacts=artifacts,
            elbow_selected_k=int(elbow.selected_k),
        )
        joblib.dump(metadata, models_dir / "model_metadata.pkl")

        print("\n=== Training Summary ===")
        print(f"Project: {CONFIG.project_name}")
        print(f"Algorithm: K-Means Clustering (K={selected_k})")
        print(f"Training records (after cleaning): {len(artifacts.cleaned_df)}")
        print(f"Inertia (final model): {artifacts.inertia:.4f}")
        print(f"Silhouette score (K={selected_k}): {artifacts.silhouette_score if artifacts.silhouette_score is not None else 'N/A'}")
        print(f"Training features order: {list(artifacts.clustering_features_order)}")
        print("Artifacts saved to:")
        print(f"  - {models_dir / 'kmeans_model.pkl'}")
        print(f"  - {models_dir / 'scaler.pkl'}")
        print(f"  - {models_dir / 'pca_model.pkl'}")
        print(f"  - {models_dir / 'model_metadata.pkl'}")
        print("========================\n")

    except Exception as e:
        logger.exception("Training failed due to an unexpected error")
        print("Training aborted due to an unexpected error. Check logs for technical details.")
        return


if __name__ == "__main__":
    main()
