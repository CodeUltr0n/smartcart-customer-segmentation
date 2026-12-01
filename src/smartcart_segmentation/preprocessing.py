"""Data loading, cleaning, feature engineering, encoding, and scaling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    CATEGORICAL_COLUMNS,
    EDUCATION_MAPPING,
    MARITAL_LIVING_MAPPING,
    MAX_CUSTOMER_AGE,
    MAX_CUSTOMER_INCOME,
    RAW_DROP_COLUMNS,
    REFERENCE_BIRTH_YEAR,
    REQUIRED_RAW_COLUMNS,
    SPENDING_COLUMNS,
)


@dataclass(frozen=True)
class PreprocessingArtifacts:
    """Container for cleaned, encoded, and scaled customer features."""

    raw_filtered_index: pd.Index
    features_encoded: pd.DataFrame
    scaled_matrix: np.ndarray
    encoder: OneHotEncoder
    scaler: StandardScaler


def load_customer_data(csv_path: str | Path) -> pd.DataFrame:
    """Load SmartCart customer records and verify required schema columns."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Customer dataset not found: {path}")

    df = pd.read_csv(path)
    missing = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df.empty:
        raise ValueError("Customer dataset is empty.")
    return df


def engineer_features(
    df: pd.DataFrame, reference_year: int = REFERENCE_BIRTH_YEAR
) -> pd.DataFrame:
    """Impute missing income, derive domain features, and drop raw columns."""
    work = df.copy()
    work["Income"] = work["Income"].fillna(work["Income"].median())
    work["Age"] = reference_year - work["Year_Birth"]

    enrolled_at = pd.to_datetime(work["Dt_Customer"], dayfirst=True)
    work["Customer_Tenure_Days"] = (enrolled_at.max() - enrolled_at).dt.days

    work["Total_Spending"] = work[list(SPENDING_COLUMNS)].sum(axis=1)
    work["Total_Children"] = work["Kidhome"] + work["Teenhome"]

    work["Education"] = work["Education"].replace(EDUCATION_MAPPING)
    work["Living_With"] = work["Marital_Status"].replace(MARITAL_LIVING_MAPPING)

    cols_to_drop = list(RAW_DROP_COLUMNS) + list(SPENDING_COLUMNS)
    return work.drop(columns=cols_to_drop)


def remove_outliers(
    df: pd.DataFrame,
    max_age: int = MAX_CUSTOMER_AGE,
    max_income: float = MAX_CUSTOMER_INCOME,
) -> pd.DataFrame:
    """Filter extreme age and income outliers identified during EDA."""
    mask = (df["Age"] < max_age) & (df["Income"] < max_income)
    filtered = df.loc[mask].copy()
    if filtered.empty:
        raise ValueError("All records were removed by outlier filtering.")
    return filtered


def encode_and_scale(df_cleaned: pd.DataFrame) -> PreprocessingArtifacts:
    """One-hot encode categorical columns and standardize all features."""
    cat_cols = list(CATEGORICAL_COLUMNS)
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoded_array = encoder.fit_transform(df_cleaned[cat_cols])
    encoded_df = pd.DataFrame(
        encoded_array,
        columns=encoder.get_feature_names_out(cat_cols),
        index=df_cleaned.index,
    )

    features_encoded = pd.concat([df_cleaned.drop(columns=cat_cols), encoded_df], axis=1)
    scaler = StandardScaler()
    scaled_matrix = scaler.fit_transform(features_encoded)

    return PreprocessingArtifacts(
        raw_filtered_index=df_cleaned.index,
        features_encoded=features_encoded,
        scaled_matrix=scaled_matrix,
        encoder=encoder,
        scaler=scaler,
    )


def preprocess_customers(
    csv_path: str | Path,
    reference_year: int = REFERENCE_BIRTH_YEAR,
    max_age: int = MAX_CUSTOMER_AGE,
    max_income: float = MAX_CUSTOMER_INCOME,
) -> tuple[pd.DataFrame, PreprocessingArtifacts]:
    """Run full loading, feature engineering, outlier filtering, and scaling."""
    raw_df = load_customer_data(csv_path)
    engineered = engineer_features(raw_df, reference_year=reference_year)
    cleaned = remove_outliers(engineered, max_age=max_age, max_income=max_income)
    artifacts = encode_and_scale(cleaned)
    return raw_df.loc[cleaned.index].copy(), artifacts
