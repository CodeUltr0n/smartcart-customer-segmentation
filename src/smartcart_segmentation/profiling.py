"""Cluster profiling, persona naming, and summary report generation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def assign_persona_names(summary_df: pd.DataFrame) -> dict[int, str]:
    """Derive descriptive marketing persona labels from cluster centroids."""
    median_spend = summary_df["Total_Spending"].median()
    personas: dict[int, str] = {}

    for cluster_id, row in summary_df.iterrows():
        high_spend = row["Total_Spending"] >= median_spend
        partnered = row.get("Living_With_Partner", 0.0) >= 0.5

        if high_spend and partnered:
            label = "Affluent Partnered Big Spenders"
        elif high_spend and not partnered:
            label = "High-Income Solo VIPs"
        elif not high_spend and partnered:
            label = "Budget-Conscious Families"
        else:
            label = "Value-Conscious Solo Shoppers"

        # Disambiguate if two clusters share the same quadrant.
        if label in personas.values():
            label = f"{label} (Cluster {cluster_id})"
        personas[int(cluster_id)] = label

    return personas


def build_cluster_summary(
    features_encoded: pd.DataFrame, labels: np.ndarray
) -> pd.DataFrame:
    """Compute per-cluster customer counts, population shares, and feature means."""
    profiled = features_encoded.copy()
    profiled["Cluster"] = labels

    counts = profiled["Cluster"].value_counts().sort_index()
    means = profiled.groupby("Cluster").mean()
    means.insert(0, "Customer_Count", counts)
    means.insert(1, "Share_Pct", (counts / len(profiled) * 100.0).round(2))

    persona_map = assign_persona_names(means)
    means.insert(0, "Persona", [persona_map[int(cid)] for cid in means.index])
    return means
