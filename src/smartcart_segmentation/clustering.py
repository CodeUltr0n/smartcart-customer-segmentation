"""Dimensionality reduction, optimal-K search, and clustering models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from .config import (
    DEFAULT_N_CLUSTERS,
    K_SEARCH_MAX,
    K_SEARCH_MIN,
    N_PCA_COMPONENTS,
    RANDOM_STATE,
)


@dataclass(frozen=True)
class KSelectionResult:
    """Diagnostics across candidate cluster counts K."""

    k_values: list[int]
    wcss: list[float]
    silhouette_k_values: list[int]
    silhouette_scores: list[float]
    elbow_k: int
    best_silhouette_k: int


@dataclass(frozen=True)
class ClusteringModelResult:
    """Fitted clustering assignment and internal validation scores."""

    algorithm: str
    n_clusters: int
    labels: np.ndarray
    silhouette: float
    calinski_harabasz: float
    davies_bouldin: float


def project_pca(
    X_scaled: np.ndarray,
    n_components: int = N_PCA_COMPONENTS,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, PCA]:
    """Project standardized features onto principal components."""
    pca = PCA(n_components=n_components, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)
    return X_pca, pca


def detect_elbow_k(k_values: list[int], wcss: list[float]) -> int:
    """Detect optimal elbow K via KneeLocator with geometric chord fallback."""
    if len(k_values) < 3 or len(k_values) != len(wcss):
        raise ValueError("Need at least 3 aligned (k, wcss) points to find an elbow.")

    try:
        from kneed import KneeLocator

        knee = KneeLocator(k_values, wcss, curve="convex", direction="decreasing")
        if knee.elbow is not None:
            return int(knee.elbow)
    except ImportError:
        pass

    # Geometric maximum-distance-to-chord fallback on normalized [0, 1] curve.
    x = np.asarray(k_values, dtype=float)
    y = np.asarray(wcss, dtype=float)
    x_norm = (x - x[0]) / (x[-1] - x[0])
    y_norm = (y - y[-1]) / (y[0] - y[-1]) if y[0] != y[-1] else np.zeros_like(y)

    line_vec = np.array([x_norm[-1] - x_norm[0], y_norm[-1] - y_norm[0]])
    line_norm = np.linalg.norm(line_vec)
    if line_norm == 0:
        return int(k_values[0])

    distances = np.abs(
        line_vec[0] * (y_norm - y_norm[0]) - line_vec[1] * (x_norm - x_norm[0])
    ) / line_norm
    return int(k_values[int(np.argmax(distances))])


def evaluate_k_range(
    X_pca: np.ndarray,
    k_min: int = K_SEARCH_MIN,
    k_max: int = K_SEARCH_MAX,
    random_state: int = RANDOM_STATE,
) -> KSelectionResult:
    """Compute WCSS (elbow) and silhouette scores over K in [k_min, k_max]."""
    k_values = list(range(k_min, k_max + 1))
    wcss: list[float] = []
    silhouette_k_values: list[int] = []
    silhouette_scores: list[float] = []

    for k in k_values:
        kmeans = KMeans(n_clusters=k, n_init="auto", random_state=random_state)
        labels = kmeans.fit_predict(X_pca)
        wcss.append(float(kmeans.inertia_))
        if k >= 2:
            silhouette_k_values.append(k)
            silhouette_scores.append(float(silhouette_score(X_pca, labels)))

    elbow_k = detect_elbow_k(k_values, wcss)
    best_silhouette_k = silhouette_k_values[int(np.argmax(silhouette_scores))]

    return KSelectionResult(
        k_values=k_values,
        wcss=wcss,
        silhouette_k_values=silhouette_k_values,
        silhouette_scores=silhouette_scores,
        elbow_k=elbow_k,
        best_silhouette_k=best_silhouette_k,
    )


def fit_clustering_models(
    X_pca: np.ndarray,
    n_clusters: int = DEFAULT_N_CLUSTERS,
    random_state: int = RANDOM_STATE,
) -> dict[str, ClusteringModelResult]:
    """Fit K-Means and Ward Agglomerative Clustering and compute cluster metrics."""
    builders = {
        "kmeans": lambda: KMeans(
            n_clusters=n_clusters, n_init="auto", random_state=random_state
        ),
        "agglomerative": lambda: AgglomerativeClustering(
            n_clusters=n_clusters, linkage="ward"
        ),
    }

    results: dict[str, ClusteringModelResult] = {}
    for name, build_model in builders.items():
        model = build_model()
        labels = model.fit_predict(X_pca)
        results[name] = ClusteringModelResult(
            algorithm=name,
            n_clusters=n_clusters,
            labels=labels,
            silhouette=float(silhouette_score(X_pca, labels)),
            calinski_harabasz=float(calinski_harabasz_score(X_pca, labels)),
            davies_bouldin=float(davies_bouldin_score(X_pca, labels)),
        )
    return results
