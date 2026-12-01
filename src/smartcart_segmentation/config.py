"""Configuration constants and feature mappings for SmartCart clustering."""

from __future__ import annotations

REFERENCE_BIRTH_YEAR = 2026
MAX_CUSTOMER_AGE = 90
MAX_CUSTOMER_INCOME = 600_000

N_PCA_COMPONENTS = 3
DEFAULT_N_CLUSTERS = 4
K_SEARCH_MIN = 1
K_SEARCH_MAX = 10
RANDOM_STATE = 42

SPENDING_COLUMNS = (
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
)

RAW_DROP_COLUMNS = (
    "ID",
    "Year_Birth",
    "Marital_Status",
    "Kidhome",
    "Teenhome",
    "Dt_Customer",
)

CATEGORICAL_COLUMNS = ("Education", "Living_With")

EDUCATION_MAPPING = {
    "Basic": "Undergraduate",
    "2n Cycle": "Undergraduate",
    "Graduation": "Graduate",
    "Master": "Postgraduate",
    "PhD": "Postgraduate",
}

MARITAL_LIVING_MAPPING = {
    "Married": "Partner",
    "Together": "Partner",
    "Single": "Alone",
    "Divorced": "Alone",
    "Widow": "Alone",
    "Alone": "Alone",
    "Absurd": "Alone",
    "YOLO": "Alone",
}

REQUIRED_RAW_COLUMNS = (
    "ID",
    "Year_Birth",
    "Education",
    "Marital_Status",
    "Income",
    "Kidhome",
    "Teenhome",
    "Dt_Customer",
    "Recency",
    *SPENDING_COLUMNS,
    "NumDealsPurchases",
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "NumWebVisitsMonth",
    "Complain",
    "Response",
)
