"""Application configuration settings for Smart Agriculture."""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
CROP_DATA_PATH = os.path.join(DATA_DIR, "crop_recommendation.csv")
PAK_CROPS_PATH = os.path.join(DATA_DIR, "pak_crops.csv")

DATABASE_DIR = os.path.join(BASE_DIR, "database")
DATABASE_PATH = os.path.join(DATABASE_DIR, "smart_agriculture.db")
SCHEMA_PATH = os.path.join(DATABASE_DIR, "schema.sql")

MODELS_DIR = os.path.join(BASE_DIR, "models")
CLASSIFICATION_MODELS_DIR = os.path.join(MODELS_DIR, "classification")
REGRESSION_MODELS_DIR = os.path.join(MODELS_DIR, "regression")
CLUSTERING_MODELS_DIR = os.path.join(MODELS_DIR, "clustering")

REPORTS_DIR = os.path.join(BASE_DIR, "reports")

SECRET_KEY = os.environ.get("SECRET_KEY", "smart-agriculture-dev-key")
DEBUG = os.environ.get("FLASK_DEBUG", "True").lower() == "true"
