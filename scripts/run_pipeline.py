"""CLI entrypoint to run the SmartCart customer segmentation pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcart_segmentation.pipeline import run_segmentation_pipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line options for segmentation execution."""
    parser = argparse.ArgumentParser(
        description="Run SmartCart customer segmentation and generate cluster reports."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "data" / "smartcart_customers.csv",
        help="Path to smartcart_customers.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs",
        help="Directory to write figures, metrics, and cluster summaries",
    )
    parser.add_argument(
        "--clusters",
        type=int,
        default=None,
        help="Cluster count K (defaults to automatic elbow detection)",
    )
    parser.add_argument(
        "--algorithm",
        choices=["agglomerative", "kmeans"],
        default="agglomerative",
        help="Primary algorithm used for persona profiling",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Run pipeline without writing output artifacts",
    )
    return parser.parse_args()


def main() -> None:
    """Execute the segmentation pipeline and print key diagnostics."""
    args = parse_args()
    result = run_segmentation_pipeline(
        data_path=args.data,
        output_dir=args.output_dir,
        n_clusters=args.clusters,
        primary_algorithm=args.algorithm,
        save_outputs=not args.no_save,
    )

    print(
        f"Customers retained: {len(result.preprocessing.features_encoded)} "
        f"| Features: {result.preprocessing.features_encoded.shape[1]}"
    )
    print(
        "PCA explained variance ratio:",
        [round(v, 4) for v in result.pca_explained_variance_ratio],
    )
    print(
        f"Optimal K -> Elbow: {result.k_selection.elbow_k} | "
        f"Best Silhouette: {result.k_selection.best_silhouette_k}"
    )
    for name, model in result.models.items():
        print(
            f"[{name}] silhouette={model.silhouette:.4f}, "
            f"calinski_harabasz={model.calinski_harabasz:.2f}, "
            f"davies_bouldin={model.davies_bouldin:.4f}"
        )
    print("\nCluster Summary:")
    cols = [
        "Persona",
        "Customer_Count",
        "Share_Pct",
        "Income",
        "Total_Spending",
        "Age",
        "Total_Children",
        "Response",
    ]
    print(result.cluster_summary[cols].round(2).to_string())


if __name__ == "__main__":
    main()
