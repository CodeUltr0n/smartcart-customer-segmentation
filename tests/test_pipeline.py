"""Unit and integration tests for the SmartCart segmentation pipeline."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcart_segmentation.clustering import detect_elbow_k  # noqa: E402
from smartcart_segmentation.pipeline import run_segmentation_pipeline  # noqa: E402
from smartcart_segmentation.preprocessing import preprocess_customers  # noqa: E402

DATA_PATH = REPO_ROOT / "data" / "smartcart_customers.csv"


class TestSmartCartPipeline(unittest.TestCase):
    """Verify preprocessing invariants, clustering outputs, and artifacts."""

    def test_preprocessing_shape_and_nulls(self) -> None:
        raw_filtered, artifacts = preprocess_customers(DATA_PATH)
        self.assertEqual(len(raw_filtered), 2236)
        self.assertEqual(artifacts.features_encoded.shape, (2236, 18))
        self.assertEqual(artifacts.scaled_matrix.shape, (2236, 18))
        self.assertFalse(artifacts.features_encoded.isna().any().any())
        self.assertTrue((artifacts.features_encoded["Age"] < 90).all())
        self.assertTrue((artifacts.features_encoded["Income"] < 600_000).all())

    def test_elbow_detection_finds_knee(self) -> None:
        k_vals = [1, 2, 3, 4, 5, 6, 7]
        wcss = [1000.0, 600.0, 350.0, 200.0, 180.0, 165.0, 155.0]
        self.assertEqual(detect_elbow_k(k_vals, wcss), 4)

    def test_end_to_end_pipeline_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            result = run_segmentation_pipeline(
                data_path=DATA_PATH,
                output_dir=out_dir,
                n_clusters=None,
                primary_algorithm="agglomerative",
                save_outputs=True,
            )

            self.assertEqual(result.X_pca.shape, (2236, 3))
            self.assertEqual(result.k_selection.elbow_k, 4)
            self.assertEqual(len(result.cluster_summary), 4)
            self.assertEqual(int(result.cluster_summary["Customer_Count"].sum()), 2236)
            self.assertGreater(result.models["agglomerative"].silhouette, 0.25)
            self.assertGreater(result.models["kmeans"].silhouette, 0.25)

            expected_files = [
                out_dir / "cluster_summary.csv",
                out_dir / "clustered_customers.csv",
                out_dir / "metrics.json",
                out_dir / "figures" / "elbow_and_silhouette.png",
                out_dir / "figures" / "pca_3d_clusters.png",
                out_dir / "figures" / "cluster_distribution_and_spend.png",
                out_dir / "figures" / "cluster_feature_heatmap.png",
            ]
            for file_path in expected_files:
                self.assertTrue(file_path.is_file(), f"Missing output: {file_path}")


if __name__ == "__main__":
    unittest.main()
