<div align="center">

# SmartCart Customer Segmentation System

### Unsupervised Machine Learning Pipeline for E-Commerce Customer Personas & Targeted Retention

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Clustering_%26_PCA-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Pandas](https://img.shields.io/badge/Pandas-Feature_Engineering-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557c?style=for-the-badge)](https://matplotlib.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)

An end-to-end customer segmentation project built on **2,240 SmartCart customer records** across 22 demographic, purchase-channel, and campaign-response attributes. Combines exploratory data analysis in [`notebooks/smartcart.ipynb`](notebooks/smartcart.ipynb) with a reproducible, tested Python package (`src/smartcart_segmentation/`) that surfaces **4 actionable customer personas** using PCA and Ward Agglomerative Clustering.

</div>

---

## Business Problem

SmartCart serves an international e-commerce customer base using uniform marketing campaigns across all buyers, leading to wasted ad spend, missed upsell opportunities for high-value shoppers, and delayed detection of deal-reliant or lower-engagement segments.

**Goal:** Build an unsupervised machine learning segmentation system to discover distinct customer groups based on purchasing power, channel preference, household structure, tenure, and campaign responsiveness—enabling targeted retention and personalized marketing strategies (see [problem specification](docs/SmartCart%20Clustering%20System.pdf)).

---

## Pipeline Architecture

```
Raw CSV (2,240 rows × 22 cols)
   │
   ▼
Preprocessing & Feature Engineering (src/smartcart_segmentation/preprocessing.py)
   ├── Median imputation on Income (24 missing values)
   ├── Domain features: Age, Customer_Tenure_Days, Total_Spending, Total_Children
   ├── Category consolidation: Education (3 tiers), Living_With (Partner vs. Alone)
   ├── Outlier removal (Age < 90 & Income < 600,000 -> 2,236 customers retained)
   └── One-Hot Encoding + StandardScaler -> 18 standardized features
   │
   ▼
Dimensionality Reduction & K Selection (src/smartcart_segmentation/clustering.py)
   ├── PCA (3 components -> 44.95% cumulative explained variance: 23.16% / 11.39% / 10.41%)
   └── Elbow WCSS (Kneedle/chord detector -> K = 4) + Silhouette sweep (K = 2..10)
   │
   ▼
Clustering & Persona Profiling (src/smartcart_segmentation/profiling.py)
   ├── K-Means (K = 4) vs. Ward Agglomerative Clustering (K = 4)
   └── Automated persona mapping, cluster summary CSV, JSON metrics & PNG diagnostics
```

---

## Model Evaluation (`K = 4` on 3D PCA Projection)

| Model | Silhouette Score (higher = better) | Calinski-Harabasz Index (higher = better) | Davies-Bouldin Index (lower = better) |
|-------|------------------------------------|-------------------------------------------|---------------------------------------|
| **Agglomerative Clustering (Ward)** | **0.3793** | **1301.75** | **1.0683** |
| **K-Means (`random_state=42`)** | 0.3581 | 1279.98 | 1.0926 |

Ward Agglomerative Clustering outperforms K-Means across all three internal validation metrics and is used as the primary segmentation model.

![Elbow and Silhouette Analysis](outputs/figures/elbow_and_silhouette.png)

![3D PCA Cluster Comparison](outputs/figures/pca_3d_clusters.png)

---

## Discovered Customer Personas

| Cluster | Persona | Customers | Share (%) | Avg Income ($) | Avg Total Spend ($) | Avg Age | Avg Children | Campaign Response |
|---------|---------|-----------|-----------|----------------|---------------------|---------|--------------|-------------------|
| **0** | **Budget-Conscious Families** | 905 | 40.47% | 39,681 | 222 | 55.7 | 1.24 | 7.6% |
| **1** | **Affluent Partnered Big Spenders** | 534 | 23.88% | 72,808 | 1,237 | 59.5 | 0.51 | 16.7% |
| **2** | **Value-Conscious Solo Shoppers** | 444 | 19.86% | 36,960 | 166 | 55.7 | 1.27 | 14.2% |
| **3** | **High-Income Solo VIPs** | 353 | 15.79% | 70,723 | 1,190 | 58.9 | 0.46 | 32.0% |

### Key Business Insights & Marketing Recommendations

- **Cluster 3 — High-Income Solo VIPs (15.79%):** Highest campaign response rate (**32.0%**) despite modest segment size, with strong omnichannel engagement (`5.79` web, `5.01` catalog, `8.43` store purchases). **Action:** Prioritize for early-access loyalty drops, premium wine/meat bundles, and personalized VIP retention offers.
- **Cluster 1 — Affluent Partnered Big Spenders (23.88%):** Highest average spending (`1,237`) and highest household income (`72,808`), leaning heavily on in-store (`8.66`) and catalog (`5.50`) purchases with low deal dependence (`1.96`). **Action:** Target with curated premium catalog mailers, family/couple gourmet packages, and high-margin cross-sells rather than blanket discounts.
- **Cluster 0 — Budget-Conscious Families (40.47%):** Largest customer base (`905` shoppers), lower spend (`222`), higher household children count (`1.24`), high website browsing (`6.31` visits/month) and discount sensitivity (`2.59` deal purchases), but lowest campaign conversion (`7.6%`). **Action:** Convert high web traffic using family-sized value bundles, multi-buy coupons, and free-shipping thresholds.
- **Cluster 2 — Value-Conscious Solo Shoppers (19.86%):** Lowest average income (`36,960`) and spending (`166`), frequent website visits (`6.66`/month), yet **nearly 2× higher campaign response (`14.2%`)** than Budget-Conscious Families. **Action:** Engage with targeted flash deals and entry-tier basket builders via email/web retargeting.

![Cluster Distribution and Spend](outputs/figures/cluster_distribution_and_spend.png)

![Standardized Cluster Feature Heatmap](outputs/figures/cluster_feature_heatmap.png)

---

## Project Structure

```
smartcart-customer-segmentation/
├── data/
│   └── smartcart_customers.csv           # 2,240 customer records × 22 attributes
├── docs/
│   └── SmartCart Clustering System.pdf   # Business problem statement & feature dictionary
├── notebooks/
│   └── smartcart.ipynb                   # Exploratory analysis, PCA & clustering notebook
├── src/
│   └── smartcart_segmentation/
│       ├── __init__.py
│       ├── config.py                     # Feature schemas, mappings & default hyperparameters
│       ├── preprocessing.py              # Cleaning, feature engineering, outlier filtering, scaling
│       ├── clustering.py                 # PCA, elbow/silhouette search, K-Means & Agglomerative
│       ├── profiling.py                  # Persona assignment & cluster summary aggregation
│       └── pipeline.py                   # End-to-end orchestration & visualization export
├── scripts/
│   └── run_pipeline.py                   # Reproducible CLI runner
├── tests/
│   └── test_pipeline.py                  # Automated unit & integration tests
├── outputs/
│   ├── figures/                          # Generated evaluation & persona charts
│   ├── cluster_summary.csv               # Mean profile table per cluster
│   └── metrics.json                      # PCA variance, K sweep & clustering metrics
├── .gitignore
└── requirements.txt
```

---

## Quickstart

### 1. Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the End-to-End Segmentation Pipeline

```bash
python scripts/run_pipeline.py
```

Optional CLI flags:

```bash
python scripts/run_pipeline.py --algorithm kmeans --clusters 4 --output-dir outputs
```

### 3. Run Automated Tests

```bash
python -m unittest discover -s tests -v
```

### 4. Explore the Notebook

```bash
jupyter notebook notebooks/smartcart.ipynb
```

---

## Tech Stack

- **Data Processing & Engineering:** `Python 3.10+`, `Pandas`, `NumPy`
- **Machine Learning:** `scikit-learn` (`OneHotEncoder`, `StandardScaler`, `PCA`, `KMeans`, `AgglomerativeClustering`, internal cluster validation metrics), `kneed`
- **Visualization:** `Matplotlib`, `Seaborn`
- **Testing & Reproducibility:** `unittest` / `pytest`, modular package architecture, CLI automation
