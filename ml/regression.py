"""Module 2: Crop Yield Prediction using 6 regression model families."""

import os
import joblib
import numpy as np
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

import config
from ml.data_loader import (
    LEAKAGE_EXCLUDED_COLUMNS,
    REGRESSION_FEATURES,
    REGRESSION_TARGET,
    load_pak_crops_data,
)
from ml.evaluation import evaluate_regressor, save_json_report
from ml.preprocessing import (
    build_regression_preprocessor,
    split_regression_chronological,
)


def tune_adaboost_regressor(X_train, y_train, cv, groups):
    """Select best AdaBoostRegressor base depth, n_estimators, and learning_rate via year-grouped CV."""
    best_rmse = float("inf")
    best_params = None
    best_pipeline = None

    for depth in (3, 4, 5):
        for n_est in (50, 100):
            for lr in (0.5, 1.0):
                pipe = Pipeline(
                    [
                        ("preprocessor", build_regression_preprocessor(scale_numeric=False)),
                        (
                            "model",
                            AdaBoostRegressor(
                                estimator=DecisionTreeRegressor(
                                    max_depth=depth, random_state=42
                                ),
                                n_estimators=n_est,
                                learning_rate=lr,
                                random_state=42,
                            ),
                        ),
                    ]
                )
                neg_scores = cross_val_score(
                    pipe,
                    X_train,
                    y_train,
                    cv=cv,
                    groups=groups,
                    scoring="neg_root_mean_squared_error",
                )
                mean_rmse = float(-np.mean(neg_scores))
                if mean_rmse < best_rmse:
                    best_rmse = mean_rmse
                    best_params = {
                        "base_max_depth": depth,
                        "n_estimators": n_est,
                        "learning_rate": lr,
                        "random_state": 42,
                    }
                    best_pipeline = pipe

    return best_pipeline, best_rmse, best_params


def build_regression_models():
    """Return the 5 fixed regression pipelines (AdaBoost is tuned on train CV)."""
    return {
        "multiple_linear_regression": (
            "Multiple Linear Regression",
            Pipeline(
                [
                    ("preprocessor", build_regression_preprocessor(scale_numeric=True)),
                    ("model", LinearRegression()),
                ]
            ),
        ),
        "knn_regressor": (
            "KNN Regressor",
            Pipeline(
                [
                    ("preprocessor", build_regression_preprocessor(scale_numeric=True)),
                    ("model", KNeighborsRegressor(n_neighbors=5)),
                ]
            ),
        ),
        "decision_tree_regressor": (
            "Decision Tree Regressor",
            Pipeline(
                [
                    ("preprocessor", build_regression_preprocessor(scale_numeric=False)),
                    ("model", DecisionTreeRegressor(random_state=42)),
                ]
            ),
        ),
        "random_forest_regressor": (
            "Random Forest Regressor",
            Pipeline(
                [
                    ("preprocessor", build_regression_preprocessor(scale_numeric=False)),
                    ("model", RandomForestRegressor(n_estimators=100, random_state=42)),
                ]
            ),
        ),
        "bagging_regressor": (
            "Bagging Regressor",
            Pipeline(
                [
                    ("preprocessor", build_regression_preprocessor(scale_numeric=False)),
                    ("model", BaggingRegressor(random_state=42)),
                ]
            ),
        ),
    }


def train_regression_models():
    """Train all 6 regressors chronologically, select best via exact year-grouped CV RMSE, and save artifacts."""
    df = load_pak_crops_data()
    X_train, X_test, y_train, y_test, train_years, test_years = (
        split_regression_chronological(df, train_ratio=0.8)
    )

    # Confirm zero leakage columns in training features
    for col in LEAKAGE_EXCLUDED_COLUMNS:
        assert col not in X_train.columns

    # Year-grouped CV ensures no year appears in both train and validation folds
    cv = GroupKFold(n_splits=5)
    groups = X_train["year"]

    models = build_regression_models()
    os.makedirs(config.REGRESSION_MODELS_DIR, exist_ok=True)

    results = {}
    best_key = None
    best_cv_rmse_raw = float("inf")

    for key, (display_name, pipeline) in models.items():
        neg_rmse_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            groups=groups,
            scoring="neg_root_mean_squared_error",
        )
        # Keep full-precision CV RMSE for exact model comparison
        cv_rmse_raw = float(-np.mean(neg_rmse_scores))

        pipeline.fit(X_train, y_train)
        test_metrics = evaluate_regressor(pipeline, X_test, y_test)

        model_path = os.path.join(config.REGRESSION_MODELS_DIR, f"{key}.pkl")
        joblib.dump(pipeline, model_path)

        results[key] = {
            "key": key,
            "name": display_name,
            "cv_rmse": round(cv_rmse_raw, 6),
            **test_metrics,
        }

        if cv_rmse_raw < best_cv_rmse_raw:
            best_cv_rmse_raw = cv_rmse_raw
            best_key = key

    # Tune AdaBoostRegressor on training data via year-grouped 5-fold CV (depths 3, 4, 5)
    ada_pipe, ada_cv_raw, ada_params = tune_adaboost_regressor(
        X_train, y_train, cv, groups
    )
    ada_pipe.fit(X_train, y_train)
    ada_metrics = evaluate_regressor(ada_pipe, X_test, y_test)
    joblib.dump(
        ada_pipe, os.path.join(config.REGRESSION_MODELS_DIR, "adaboost_regressor.pkl")
    )
    results["adaboost_regressor"] = {
        "key": "adaboost_regressor",
        "name": "AdaBoost Regressor",
        "cv_rmse": round(ada_cv_raw, 6),
        "tuned_params": ada_params,
        **ada_metrics,
    }
    if ada_cv_raw < best_cv_rmse_raw:
        best_cv_rmse_raw = ada_cv_raw
        best_key = "adaboost_regressor"

    report = {
        "module": "regression",
        "dataset": "pak_crops.csv",
        "features": REGRESSION_FEATURES,
        "excluded_leakage_columns": LEAKAGE_EXCLUDED_COLUMNS,
        "target": REGRESSION_TARGET,
        "split": {
            "method": "chronological_by_year",
            "train_years": [int(y) for y in train_years],
            "test_years": [int(y) for y in test_years],
            "train_year_range": f"{min(train_years)}-{max(train_years)}",
            "test_year_range": f"{min(test_years)}-{max(test_years)}",
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "selection_criterion": "5-fold GroupKFold (by year) CV RMSE on training data",
        "best_model_key": best_key,
        "best_model_name": results[best_key]["name"],
        "models": results,
    }
    report_path = os.path.join(config.REPORTS_DIR, "regression_metrics.json")
    save_json_report(report, report_path)
    return report
