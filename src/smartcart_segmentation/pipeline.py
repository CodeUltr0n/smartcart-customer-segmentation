"""End-to-end SmartCart customer segmentation pipeline and plot generation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .clustering import (
    ClusteringModelResult,
    KSelectionResult,
    evaluate_k_range,
    fit_clustering_models,
    project_pca,
)
from .config import (
    DEFAULT_N_CLUSTERS,
    N_PCA_COMPONENTS,
    RANDOM_STATE,
    REFERENCE_BIRTH_YEAR,
)
from .preprocessing import PreprocessingArtifacts, preprocess_customers
from .profiling import build_cluster_summary


@dataclass(frozen=True)
class PipelineResult:
    """Outputs and diagnostics from running the segmentation pipeline."""

    raw_filtered: pd.DataFrame
    preprocessing: PreprocessingArtifacts
    X_pca: np.ndarray
    pca_explained_variance_ratio: list[float]
    k_selection: KSelectionResult
    models: dict[str, ClusteringModelResult]
    primary_algorithm: str
    cluster_summary: pd.DataFrame


def _plot_elbow_and_silhouette(
    k_selection: KSelectionResult, output_path: Path
) -> None:
    fig, ax1 = plt.subplots(figsize=(9, 5.5))
    ax1.plot(
        k_selection.k_values,
        k_selection.wcss,
        marker="o",
        color="#1f77b4",
        linewidth=2,
        label="WCSS (Inertia)",
    )
    ax1.axvline(
        k_selection.elbow_k,
        color="#1f77b4",
        linestyle=":",
        alpha=0.8,
        label=f"Elbow K = {k_selection.elbow_k}",
    )
    ax1.set_xlabel("Number of Clusters (K)")
    ax1.set_ylabel("Within-Cluster Sum of Squares (WCSS)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")

    ax2 = ax1.twinx()
    ax2.plot(
        k_selection.silhouette_k_values,
        k_selection.silhouette_scores,
        marker="s",
        color="#d62728",
        linestyle="--",
        linewidth=2,
        label="Silhouette Score",
    )
    ax2.set_ylabel("Silhouette Score", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(0.28, 0.43)

    plt.title("Optimal Cluster Selection: Elbow WCSS & Silhouette Score", pad=28)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_pca_3d_comparison(
    X_pca: np.ndarray,
    models: dict[str, ClusteringModelResult],
    output_path: Path,
) -> None:
    fig = plt.figure(figsize=(14, 6))
    for idx, (name, res) in enumerate(models.items(), start=1):
        ax = fig.add_subplot(1, len(models), idx, projection="3d")
        palette = sns.color_palette("Set2", n_colors=res.n_clusters)
        cmap = ListedColormap(palette)
        norm = BoundaryNorm(np.arange(res.n_clusters + 1) - 0.5, res.n_clusters)
        scatter = ax.scatter(
            X_pca[:, 0],
            X_pca[:, 1],
            X_pca[:, 2],
            c=res.labels,
            cmap=cmap,
            norm=norm,
            s=18,
            alpha=0.8,
        )
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_zlabel("PC3")
        ax.set_title(
            f"{name.title()} (k={res.n_clusters}, sil={res.silhouette:.3f})"
        )
        cbar = fig.colorbar(
            scatter,
            ax=ax,
            shrink=0.55,
            pad=0.1,
            ticks=list(range(res.n_clusters)),
            label="Cluster",
        )
        cbar.ax.set_yticklabels([str(i) for i in range(res.n_clusters)])

    fig.suptitle("3D PCA Projection of SmartCart Customer Segments", y=0.98)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_cluster_distribution_and_spend(
    features_encoded: pd.DataFrame,
    labels: np.ndarray,
    cluster_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    df_plot = features_encoded.copy()
    df_plot["Cluster"] = labels
    persona_map = cluster_summary["Persona"].to_dict()
    df_plot["Segment"] = df_plot["Cluster"].map(
        lambda c: f"C{c}: {persona_map[c]}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))
    order = [f"C{c}: {persona_map[c]}" for c in sorted(persona_map)]
    colors = sns.color_palette("Set2", n_colors=len(order))
    color_map = dict(zip(order, colors))

    sns.countplot(
        data=df_plot,
        y="Segment",
        hue="Segment",
        order=order,
        hue_order=order,
        palette=color_map,
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Customer Count per Segment")
    axes[0].set_xlabel("Customers")
    axes[0].set_ylabel("")

    sns.scatterplot(
        data=df_plot,
        x="Total_Spending",
        y="Income",
        hue="Segment",
        hue_order=order,
        palette=color_map,
        alpha=0.72,
        s=32,
        ax=axes[1],
    )
    axes[1].set_title("Income vs. Total Spending by Customer Segment")
    axes[1].set_xlabel("Total Spending ($)")
    axes[1].set_ylabel("Annual Household Income ($)")
    axes[1].set_ylim(0, df_plot["Income"].max() * 1.15)
    axes[1].legend(
        title="Segment",
        fontsize=8,
        loc="upper right",
        framealpha=0.92,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_cluster_heatmap(
    cluster_summary: pd.DataFrame, output_path: Path
) -> None:
    feature_cols = [
        "Income",
        "Total_Spending",
        "Age",
        "Total_Children",
        "Customer_Tenure_Days",
        "Recency",
        "NumDealsPurchases",
        "NumWebPurchases",
        "NumCatalogPurchases",
        "NumStorePurchases",
        "NumWebVisitsMonth",
        "Response",
    ]
    available = [c for c in feature_cols if c in cluster_summary.columns]
    matrix = cluster_summary[available].copy()
    std = matrix.std(ddof=0).replace(0, 1.0)
    z_matrix = (matrix - matrix.mean()) / std
    z_matrix.index = [
        f"C{idx}: {cluster_summary.loc[idx, 'Persona']}"
        for idx in z_matrix.index
    ]

    fig, ax = plt.subplots(figsize=(13, 5))
    sns.heatmap(
        z_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0.0,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Standardized (Z-Score) Cluster Feature Profiles")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_pipeline_outputs(result: PipelineResult, output_dir: Path) -> None:
    """Persist cluster summaries, evaluation metrics, and visualization PNGs."""
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    primary = result.models[result.primary_algorithm]
    _plot_elbow_and_silhouette(
        result.k_selection, figures_dir / "elbow_and_silhouette.png"
    )
    _plot_pca_3d_comparison(
        result.X_pca, result.models, figures_dir / "pca_3d_clusters.png"
    )
    _plot_cluster_distribution_and_spend(
        result.preprocessing.features_encoded,
        primary.labels,
        result.cluster_summary,
        figures_dir / "cluster_distribution_and_spend.png",
    )
    _plot_cluster_heatmap(
        result.cluster_summary, figures_dir / "cluster_feature_heatmap.png"
    )

    result.cluster_summary.to_csv(output_dir / "cluster_summary.csv")

    clustered_customers = result.raw_filtered.copy()
    clustered_customers["Cluster"] = primary.labels
    persona_map = result.cluster_summary["Persona"].to_dict()
    clustered_customers["Persona"] = clustered_customers["Cluster"].map(persona_map)
    clustered_customers.to_csv(output_dir / "clustered_customers.csv", index=False)

    metrics_payload = {
        "n_customers_after_outlier_filter": int(
            len(result.preprocessing.features_encoded)
        ),
        "n_encoded_features": int(
            result.preprocessing.features_encoded.shape[1]
        ),
        "pca_components": int(result.X_pca.shape[1]),
        "pca_explained_variance_ratio": [
            round(float(v), 6) for v in result.pca_explained_variance_ratio
        ],
        "pca_cumulative_variance": round(
            float(sum(result.pca_explained_variance_ratio)), 6
        ),
        "elbow_k": result.k_selection.elbow_k,
        "best_silhouette_k": result.k_selection.best_silhouette_k,
        "k_search": [
            {
                "k": int(k),
                "wcss": round(float(w), 4),
                "silhouette": (
                    round(
                        float(
                            result.k_selection.silhouette_scores[
                                result.k_selection.silhouette_k_values.index(k)
                            ]
                        ),
                        6,
                    )
                    if k in result.k_selection.silhouette_k_values
                    else None
                ),
            }
            for k, w in zip(result.k_selection.k_values, result.k_selection.wcss)
        ],
        "primary_algorithm": result.primary_algorithm,
        "models": {
            name: {
                "n_clusters": res.n_clusters,
                "silhouette": round(res.silhouette, 6),
                "calinski_harabasz": round(res.calinski_harabasz, 4),
                "davies_bouldin": round(res.davies_bouldin, 6),
            }
            for name, res in result.models.items()
        },
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2) + "\n"
    )


def run_segmentation_pipeline(
    data_path: str | Path,
    output_dir: str | Path | None = None,
    n_clusters: int | None = DEFAULT_N_CLUSTERS,
    primary_algorithm: str = "agglomerative",
    save_outputs: bool = True,
) -> PipelineResult:
    """Execute preprocessing, PCA, K selection, clustering, and profiling."""
    raw_filtered, artifacts = preprocess_customers(
        data_path, reference_year=REFERENCE_BIRTH_YEAR
    )
    X_pca, pca = project_pca(
        artifacts.scaled_matrix,
        n_components=N_PCA_COMPONENTS,
        random_state=RANDOM_STATE,
    )
    k_selection = evaluate_k_range(X_pca, random_state=RANDOM_STATE)

    target_k = k_selection.elbow_k if n_clusters is None else n_clusters
    models = fit_clustering_models(
        X_pca, n_clusters=target_k, random_state=RANDOM_STATE
    )
    if primary_algorithm not in models:
        raise ValueError(
            f"Unknown primary_algorithm '{primary_algorithm}'. "
            f"Choose from {list(models)}."
        )

    cluster_summary = build_cluster_summary(
        artifacts.features_encoded, models[primary_algorithm].labels
    )

    result = PipelineResult(
        raw_filtered=raw_filtered,
        preprocessing=artifacts,
        X_pca=X_pca,
        pca_explained_variance_ratio=pca.explained_variance_ratio_.tolist(),
        k_selection=k_selection,
        models=models,
        primary_algorithm=primary_algorithm,
        cluster_summary=cluster_summary,
    )

    if save_outputs and output_dir is not None:
        save_pipeline_outputs(result, Path(output_dir))

    return result
