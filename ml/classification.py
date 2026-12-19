"""Module 1: Crop Recommendation using 7 classification model families."""

import os
import joblib
import numpy as np
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config
from ml.data_loader import CROP_FEATURES, CROP_TARGET, get_classification_xy
from ml.evaluation import evaluate_classifier, save_json_report
from ml.preprocessing import split_classification_data


def tune_adaboost_classifier(X_train, y_train, cv):
    """Select best AdaBoostClassifier base depth, n_estimators, and learning_rate via CV on train data."""
    best_score = -1.0
    best_params = None
    best_pipeline = None

    for depth in (1, 2, 3):
        for n_est in (50, 100):
            for lr in (0.5, 1.0):
                pipe = Pipeline(
                    [
                        (
                            "model",
                            AdaBoostClassifier(
                                estimator=DecisionTreeClassifier(
                                    max_depth=depth, random_state=42
                                ),
                                n_estimators=n_est,
                                learning_rate=lr,
                                random_state=42,
                            ),
                        )
                    ]
                )
                scores = cross_val_score(
                    pipe, X_train, y_train, cv=cv, scoring="f1_macro"
                )
                mean_score = float(np.mean(scores))
                if mean_score > best_score:
                    best_score = mean_score
                    best_params = {
                        "base_max_depth": depth,
                        "n_estimators": n_est,
                        "learning_rate": lr,
                        "random_state": 42,
                    }
                    best_pipeline = pipe

    return best_pipeline, best_score, best_params


def build_classification_models():
    """Return the 6 fixed classification pipelines (AdaBoost is tuned on train CV)."""
    return {
        "knn": (
            "KNN Classifier",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", KNeighborsClassifier(n_neighbors=5)),
                ]
            ),
        ),
        "decision_tree": (
            "Decision Tree Classifier",
            Pipeline([("model", DecisionTreeClassifier(random_state=42))]),
        ),
        "naive_bayes": (
            "Gaussian Naive Bayes",
            Pipeline([("scaler", StandardScaler()), ("model", GaussianNB())]),
        ),
        "logistic_regression": (
            "Logistic Regression",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", LogisticRegression(max_iter=1000, random_state=42)),
                ]
            ),
        ),
        "random_forest": (
            "Random Forest Classifier",
            Pipeline(
                [("model", RandomForestClassifier(n_estimators=100, random_state=42))]
            ),
        ),
        "bagging": (
            "Bagging Classifier",
            Pipeline([("model", BaggingClassifier(random_state=42))]),
        ),
    }


def get_top_k_predictions(model, input_df, k=3):
    """Return top-k unique crop predictions with deterministic tie-breaking."""
    probs = model.predict_proba(input_df)[0]
    classes = model.classes_
    ranked = sorted(
        zip(classes, probs),
        key=lambda item: (-float(item[1]), str(item[0])),
    )[:k]
    return [
        {"crop": str(crop), "probability": round(float(prob), 4)}
        for crop, prob in ranked
    ]


def train_classification_models():
    """Train all 7 classifiers, select best via exact 5-fold CV macro F1, and save artifacts."""
    X, y = get_classification_xy()
    X_train, X_test, y_train, y_test = split_classification_data(
        X, y, test_size=0.2, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = build_classification_models()
    os.makedirs(config.CLASSIFICATION_MODELS_DIR, exist_ok=True)

    results = {}
    best_key = None
    best_cv_f1_raw = -1.0

    for key, (display_name, pipeline) in models.items():
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="f1_macro"
        )
        # Keep full-precision CV score for exact model comparison
        cv_f1_raw = float(np.mean(cv_scores))

        pipeline.fit(X_train, y_train)
        test_metrics = evaluate_classifier(pipeline, X_test, y_test)

        model_path = os.path.join(config.CLASSIFICATION_MODELS_DIR, f"{key}.pkl")
        joblib.dump(pipeline, model_path)

        results[key] = {
            "key": key,
            "name": display_name,
            "cv_f1_macro": round(cv_f1_raw, 6),
            **test_metrics,
        }

        if cv_f1_raw > best_cv_f1_raw:
            best_cv_f1_raw = cv_f1_raw
            best_key = key

    # Tune AdaBoostClassifier on training data via 5-fold CV (depths 1, 2, 3)
    ada_pipe, ada_cv_raw, ada_params = tune_adaboost_classifier(X_train, y_train, cv)
    ada_pipe.fit(X_train, y_train)
    ada_metrics = evaluate_classifier(ada_pipe, X_test, y_test)
    joblib.dump(
        ada_pipe, os.path.join(config.CLASSIFICATION_MODELS_DIR, "adaboost.pkl")
    )
    results["adaboost"] = {
        "key": "adaboost",
        "name": "AdaBoost Classifier",
        "cv_f1_macro": round(ada_cv_raw, 6),
        "tuned_params": ada_params,
        **ada_metrics,
    }
    if ada_cv_raw > best_cv_f1_raw:
        best_cv_f1_raw = ada_cv_raw
        best_key = "adaboost"

    report = {
        "module": "classification",
        "dataset": "crop_recommendation.csv",
        "features": CROP_FEATURES,
        "target": CROP_TARGET,
        "split": {
            "method": "stratified_80_20",
            "random_state": 42,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "selection_criterion": "5-fold StratifiedKFold CV macro F1 on training data",
        "best_model_key": best_key,
        "best_model_name": results[best_key]["name"],
        "models": results,
    }
    report_path = os.path.join(config.REPORTS_DIR, "classification_metrics.json")
    save_json_report(report, report_path)
    return report
