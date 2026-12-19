"""Module 3: Crop Clustering using Agglomerative Hierarchical Clustering (Ward linkage)."""

import os
import joblib
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

import config
from ml.data_loader import get_clustering_crop_summary
from ml.evaluation import evaluate_clustering, save_json_report
from ml.preprocessing import prepare_clustering_features


def train_clustering_model(n_clusters=3):
    """Cluster crops by area and yield patterns, compute dendrogram, and save artifacts."""
    summary_df = get_clustering_crop_summary()
    scaled_features, scaler, feature_cols = prepare_clustering_features(summary_df)

    model = AgglomerativeClustering(
        n_clusters=n_clusters, metric="euclidean", linkage="ward"
    )
    cluster_labels = model.fit_predict(scaled_features)
    summary_df["cluster"] = cluster_labels.astype(int)

    metrics = evaluate_clustering(scaled_features, cluster_labels)

    # Compute Ward linkage and dendrogram coordinates via scipy for frontend rendering
    linkage_matrix = linkage(scaled_features, method="ward", metric="euclidean")
    dendro_data = dendrogram(
        linkage_matrix,
        labels=summary_df["crop"].tolist(),
        no_plot=True,
    )

    cluster_summaries = []
    for cid in sorted(summary_df["cluster"].unique().tolist()):
        subset = summary_df[summary_df["cluster"] == cid]
        cluster_summaries.append(
            {
                "cluster_id": int(cid),
                "crop_count": int(len(subset)),
                "mean_area_ha": round(float(subset["mean_area_ha"].mean()), 2),
                "mean_yield_kg_per_ha": round(
                    float(subset["mean_yield_kg_per_ha"].mean()), 2
                ),
                "mean_yield_std": round(
                    float(subset["yield_std_kg_per_ha"].mean()), 2
                ),
                "crops": subset["crop"].tolist(),
            }
        )

    os.makedirs(config.CLUSTERING_MODELS_DIR, exist_ok=True)
    bundle = {
        "model": model,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "assignments": summary_df.to_dict(orient="records"),
    }
    model_path = os.path.join(
        config.CLUSTERING_MODELS_DIR, "hierarchical_clustering.pkl"
    )
    joblib.dump(bundle, model_path)

    report = {
        "module": "clustering",
        "dataset": "pak_crops.csv",
        "algorithm": "AgglomerativeClustering (Ward linkage, Euclidean distance)",
        "n_clusters": int(n_clusters),
        "total_crops": int(len(summary_df)),
        "features": feature_cols,
        "log_transform_note": "log1p applied to mean_area_ha, mean_yield_kg_per_ha, and yield_std_kg_per_ha before StandardScaler",
        "metrics": metrics,
        "cluster_summaries": cluster_summaries,
        "crop_assignments": [
            {
                "crop": row["crop"],
                "crop_group": row["crop_group"],
                "cluster_id": int(row["cluster"]),
                "mean_area_ha": round(float(row["mean_area_ha"]), 2),
                "mean_yield_kg_per_ha": round(float(row["mean_yield_kg_per_ha"]), 2),
                "yield_std_kg_per_ha": round(float(row["yield_std_kg_per_ha"]), 2),
            }
            for _, row in summary_df.iterrows()
        ],
        "dendrogram": {
            "icoord": dendro_data["icoord"],
            "dcoord": dendro_data["dcoord"],
            "ivl": dendro_data["ivl"],
            "leaves": [int(x) for x in dendro_data["leaves"]],
        },
    }
    report_path = os.path.join(config.REPORTS_DIR, "clustering_metrics.json")
    save_json_report(report, report_path)
    return report
