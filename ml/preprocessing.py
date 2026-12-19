"""Preprocessing and train/test splitting utilities for all modules."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ml.data_loader import REGRESSION_FEATURES, REGRESSION_TARGET

CATEGORICAL_REGRESSION_COLS = ["crop", "crop_group"]
NUMERIC_REGRESSION_COLS = ["year", "area_harvested_ha"]


def split_classification_data(X, y, test_size=0.2, random_state=42):
    """Perform an 80/20 stratified train/test split for classification."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def split_regression_chronological(df, train_ratio=0.8):
    """Split pak_crops chronologically by unique year (~80% earliest train, ~20% latest test)."""
    unique_years = sorted(df["year"].unique().tolist())
    split_idx = int(len(unique_years) * train_ratio)
    train_years = unique_years[:split_idx]
    test_years = unique_years[split_idx:]

    train_df = df[df["year"].isin(train_years)].copy()
    test_df = df[df["year"].isin(test_years)].copy()

    X_train = train_df[REGRESSION_FEATURES].copy()
    y_train = train_df[REGRESSION_TARGET].copy()
    X_test = test_df[REGRESSION_FEATURES].copy()
    y_test = test_df[REGRESSION_TARGET].copy()

    return X_train, X_test, y_train, y_test, train_years, test_years


def build_regression_preprocessor(scale_numeric=True):
    """Build a ColumnTransformer with OneHotEncoder for categoricals and optional StandardScaler."""
    numeric_transformer = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_REGRESSION_COLS,
            ),
            ("num", numeric_transformer, NUMERIC_REGRESSION_COLS),
        ]
    )


def prepare_clustering_features(summary_df):
    """Log-transform all three skewed crop summary features and standardise them."""
    work_df = summary_df.copy()
    # mean_area_ha, mean_yield_kg_per_ha, and yield_std_kg_per_ha are all right-skewed
    # across Pakistan's 79 crops, so log1p is applied to all three before StandardScaler.
    work_df["log_mean_area_ha"] = np.log1p(work_df["mean_area_ha"])
    work_df["log_mean_yield_kg_per_ha"] = np.log1p(work_df["mean_yield_kg_per_ha"])
    work_df["log_yield_std_kg_per_ha"] = np.log1p(work_df["yield_std_kg_per_ha"])
    feature_cols = [
        "log_mean_area_ha",
        "log_mean_yield_kg_per_ha",
        "log_yield_std_kg_per_ha",
    ]
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(work_df[feature_cols])
    return scaled_features, scaler, feature_cols
