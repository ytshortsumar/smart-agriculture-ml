"""Train all ML models across the 3 modules and save models, reports, and training logs."""

from database.db import get_db_connection, init_db
from ml.classification import train_classification_models
from ml.clustering import train_clustering_model
from ml.regression import train_regression_models


def record_training_runs(cls_report, reg_report, clu_report):
    """Store summary evaluation metrics for each trained model in SQLite."""
    init_db()
    rows = []
    for m in cls_report["models"].values():
        rows.append(
            ("classification", m["name"], "f1_macro", m["f1_macro"], "crop_recommendation.csv")
        )
    for m in reg_report["models"].values():
        rows.append(
            ("regression", m["name"], "rmse", m["rmse"], "pak_crops.csv")
        )
    rows.append(
        (
            "clustering",
            "AgglomerativeClustering (Ward)",
            "silhouette_score",
            clu_report["metrics"]["silhouette_score"],
            "pak_crops.csv",
        )
    )

    conn = get_db_connection()
    try:
        conn.executemany(
            """
            INSERT INTO training_runs (module, model_name, metric_name, metric_value, dataset_name)
            VALUES (?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    finally:
        conn.close()


def main():
    """Run training for classification, regression, and clustering modules."""
    print("=== Training Module 1: Crop Recommendation (Classification) ===")
    cls_report = train_classification_models()
    print(f"Best Classifier (CV Macro F1): {cls_report['best_model_name']}")
    for m in cls_report["models"].values():
        print(
            f"  - {m['name']}: CV_F1={m['cv_f1_macro']:.6f}, "
            f"Acc={m['accuracy']:.4f}, MacroF1={m['f1_macro']:.4f}"
        )

    print("\n=== Training Module 2: Crop Yield Prediction (Regression) ===")
    reg_report = train_regression_models()
    print(
        f"Split: Train years {reg_report['split']['train_year_range']} "
        f"({reg_report['split']['train_rows']} rows), "
        f"Test years {reg_report['split']['test_year_range']} "
        f"({reg_report['split']['test_rows']} rows)"
    )
    print(f"Best Regressor (CV RMSE): {reg_report['best_model_name']}")
    for m in reg_report["models"].values():
        print(
            f"  - {m['name']}: CV_RMSE={m['cv_rmse']:.6f}, "
            f"RMSE={m['rmse']:.4f}, MAE={m['mae']:.4f}, R2={m['r2']:.4f}"
        )

    print("\n=== Training Module 3: Crop Clustering (Hierarchical Ward) ===")
    clu_report = train_clustering_model(n_clusters=3)
    print(
        f"Crops={clu_report['total_crops']}, Clusters={clu_report['n_clusters']}, "
        f"Silhouette={clu_report['metrics']['silhouette_score']:.4f}, "
        f"Davies-Bouldin={clu_report['metrics']['davies_bouldin_index']:.4f}"
    )
    for cs in clu_report["cluster_summaries"]:
        print(
            f"  - Cluster {cs['cluster_id']}: {cs['crop_count']} crops, "
            f"mean_area={cs['mean_area_ha']:.2f} ha, "
            f"mean_yield={cs['mean_yield_kg_per_ha']:.2f} kg/ha"
        )

    record_training_runs(cls_report, reg_report, clu_report)
    print("\nAll models, reports, and training logs saved successfully.")


if __name__ == "__main__":
    main()
