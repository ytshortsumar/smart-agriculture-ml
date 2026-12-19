"""Dataset loading helpers for all three Smart Agriculture ML modules."""

import pandas as pd
import config

CROP_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
CROP_TARGET = "label"

# Strictly allowed regression inputs (no production_tonnes, no flags, no fao_item_code)
REGRESSION_FEATURES = ["crop", "crop_group", "year", "area_harvested_ha"]
REGRESSION_TARGET = "yield_kg_per_ha"
LEAKAGE_EXCLUDED_COLUMNS = [
    "production_tonnes",
    "yield_flag",
    "production_flag",
    "area_harvested_flag",
    "fao_item_code",
]


def load_crop_data():
    """Load the crop recommendation dataset from CSV."""
    return pd.read_csv(config.CROP_DATA_PATH)


def load_pak_crops_data():
    """Load the Pakistan national crops dataset from CSV."""
    return pd.read_csv(config.PAK_CROPS_PATH)


def get_classification_xy(df=None):
    """Return feature DataFrame X and target Series y for crop classification."""
    data = df if df is not None else load_crop_data()
    X = data[CROP_FEATURES].copy()
    y = data[CROP_TARGET].copy()
    return X, y


def get_regression_xy(df=None):
    """Return allowed feature DataFrame X and target Series y for yield regression."""
    data = df if df is not None else load_pak_crops_data()
    for col in LEAKAGE_EXCLUDED_COLUMNS:
        assert col not in REGRESSION_FEATURES, f"Leakage column {col} not allowed"
    X = data[REGRESSION_FEATURES].copy()
    y = data[REGRESSION_TARGET].copy()
    return X, y


def get_clustering_crop_summary(df=None):
    """Aggregate pak_crops.csv by crop for hierarchical clustering."""
    data = df if df is not None else load_pak_crops_data()
    grouped = (
        data.groupby("crop", as_index=False)
        .agg(
            crop_group=("crop_group", "first"),
            mean_area_ha=("area_harvested_ha", "mean"),
            mean_yield_kg_per_ha=("yield_kg_per_ha", "mean"),
            yield_std_kg_per_ha=("yield_kg_per_ha", "std"),
            record_count=("year", "count"),
        )
    )
    grouped["yield_std_kg_per_ha"] = grouped["yield_std_kg_per_ha"].fillna(0.0)
    return grouped.sort_values("crop").reset_index(drop=True)
