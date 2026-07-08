from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure `src` is importable when executed from anywhere:
# (this file is in <repo_root>/scripts/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.prediction import PredictionError, predict_customer_segment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Customer Segment Predictor (K-Means).")
    parser.add_argument("--age", type=float, required=True)
    parser.add_argument("--income", type=float, required=True, help="Annual Income (k$)")
    parser.add_argument("--spending-score", type=float, required=True, help="Spending Score (1-100)")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        res = predict_customer_segment(age=args.age, income=args.income, spending_score=args.spending_score)
    except PredictionError as e:
        raise SystemExit(str(e))

    print("CUSTOMER SEGMENT")
    print(f"Segment Name: {res.segment_name}")
    print(f"Cluster ID: {res.cluster_id}")
    print("\nCustomer Input Summary:")
    for k, v in res.input_summary.items():
        print(f"  - {k}: {v}")

    print(f"\nDistance to assigned cluster centroid (original scale): {res.distance_to_centroid:.4f}")
    print(
        "\nDisclaimer: Customer segmentation is generated using K-Means clustering based on age, annual income, and spending score. "
        "Segment labels are analytical interpretations of cluster characteristics (not guaranteed customer behavior)."
    )


if __name__ == "__main__":
    main()
