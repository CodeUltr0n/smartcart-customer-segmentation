"""SmartCart Customer Segmentation package."""

from .pipeline import PipelineResult, run_segmentation_pipeline
from .preprocessing import preprocess_customers

__all__ = ["PipelineResult", "preprocess_customers", "run_segmentation_pipeline"]
