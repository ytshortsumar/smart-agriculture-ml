/* Model comparison page: Chart.js bar charts and tables from /api/models/* */

document.addEventListener("DOMContentLoaded", function () {
    const errorAlert = document.getElementById("comparisonErrorAlert");
    const clsBadge = document.getElementById("compBestClsBadge");
    const regBadge = document.getElementById("compBestRegBadge");
    const cluBadge = document.getElementById("compClusterMetricsBadge");
    const clsBody = document.getElementById("classificationTableBody");
    const regBody = document.getElementById("regressionTableBody");
    const cluBody = document.getElementById("clusteringSummaryBody");

    let clsChartInstance = null;
    let regChartInstance = null;
    let cluChartInstance = null;

    function renderClassificationSection(data) {
        const models = Object.values(data.models || {});
        if (clsBadge) clsBadge.textContent = "Best: " + data.best_model_name;

        clsBody.innerHTML = models
            .map(function (m) {
                const isBest = m.key === data.best_model_key;
                const rowClass = isBest ? ' class="row-highlight"' : "";
                const badge = isBest ? ' <span class="badge badge-green">Best</span>' : "";
                return (
                    "<tr" + rowClass + ">" +
                    "<td>" + escapeHtml(m.name) + badge + "</td>" +
                    "<td>" + Number(m.cv_f1_macro).toFixed(6) + "</td>" +
                    "<td>" + (Number(m.accuracy) * 100).toFixed(2) + "%</td>" +
                    "<td>" + (Number(m.precision_macro) * 100).toFixed(2) + "%</td>" +
                    "<td>" + (Number(m.recall_macro) * 100).toFixed(2) + "%</td>" +
                    "<td>" + (Number(m.f1_macro) * 100).toFixed(2) + "%</td>" +
                    "<td>" + (Number(m.f1_weighted) * 100).toFixed(2) + "%</td>" +
                    "</tr>"
                );
            })
            .join("");

        const ctx = document.getElementById("classificationChart");
        if (ctx && window.Chart) {
            if (clsChartInstance) clsChartInstance.destroy();
            clsChartInstance = new window.Chart(ctx, {
                type: "bar",
                data: {
                    labels: models.map((m) => m.name),
                    datasets: [
                        {
                            label: "Test Accuracy (%)",
                            data: models.map((m) => Number((m.accuracy * 100).toFixed(2))),
                            backgroundColor: "#244A32",
                        },
                        {
                            label: "Macro F1 (%)",
                            data: models.map((m) => Number((m.f1_macro * 100).toFixed(2))),
                            backgroundColor: "#557A50",
                        },
                    ],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        x: { title: { display: true, text: "Classifier Model" } },
                        y: { beginAtZero: true, max: 100, title: { display: true, text: "Score (%)" } },
                    },
                },
            });
        }
    }

    function renderRegressionSection(data) {
        const models = Object.values(data.models || {});
        if (regBadge) regBadge.textContent = "Best: " + data.best_model_name;

        regBody.innerHTML = models
            .map(function (m) {
                const isBest = m.key === data.best_model_key;
                const rowClass = isBest ? ' class="row-highlight"' : "";
                const badge = isBest ? ' <span class="badge badge-green">Best</span>' : "";
                return (
                    "<tr" + rowClass + ">" +
                    "<td>" + escapeHtml(m.name) + badge + "</td>" +
                    "<td>" + formatNumber(m.cv_rmse, 2) + "</td>" +
                    "<td>" + formatNumber(m.mae, 2) + "</td>" +
                    "<td>" + formatNumber(m.rmse, 2) + "</td>" +
                    "<td>" + Number(m.r2).toFixed(4) + "</td>" +
                    "</tr>"
                );
            })
            .join("");

        const ctx = document.getElementById("regressionChart");
        if (ctx && window.Chart) {
            if (regChartInstance) regChartInstance.destroy();
            regChartInstance = new window.Chart(ctx, {
                type: "bar",
                data: {
                    labels: models.map((m) => m.name),
                    datasets: [
                        {
                            label: "Test RMSE (kg/ha)",
                            data: models.map((m) => Number(m.rmse.toFixed(2))),
                            backgroundColor: "#244A32",
                        },
                        {
                            label: "Test MAE (kg/ha)",
                            data: models.map((m) => Number(m.mae.toFixed(2))),
                            backgroundColor: "#B58A58",
                        },
                    ],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        x: { title: { display: true, text: "Regression Model" } },
                        y: { beginAtZero: true, title: { display: true, text: "Error (kg/ha)" } },
                    },
                },
            });
        }
    }

    function renderClusteringSection(data) {
        const summaries = data.cluster_summaries || [];
        if (cluBadge && data.metrics) {
            cluBadge.textContent =
                "Silhouette: " +
                Number(data.metrics.silhouette_score).toFixed(4) +
                " | Davies-Bouldin: " +
                Number(data.metrics.davies_bouldin_index).toFixed(4);
        }

        cluBody.innerHTML = summaries
            .map(function (cs) {
                return (
                    "<tr>" +
                    "<td>Cluster " + cs.cluster_id + "</td>" +
                    "<td>" + cs.crop_count + " crops</td>" +
                    "<td>" + formatNumber(cs.mean_area_ha, 2) + "</td>" +
                    "<td>" + formatNumber(cs.mean_yield_kg_per_ha, 2) + "</td>" +
                    "<td>" + formatNumber(cs.mean_yield_std, 2) + "</td>" +
                    "</tr>"
                );
            })
            .join("");

        const ctx = document.getElementById("clusteringChart");
        if (ctx && window.Chart) {
            if (cluChartInstance) cluChartInstance.destroy();
            cluChartInstance = new window.Chart(ctx, {
                type: "bar",
                data: {
                    labels: summaries.map((cs) => "Cluster " + cs.cluster_id),
                    datasets: [
                        {
                            label: "Number of Crops",
                            data: summaries.map((cs) => cs.crop_count),
                            backgroundColor: ["#244A32", "#557A50", "#B58A58"],
                        },
                    ],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        x: { title: { display: true, text: "Cluster" } },
                        y: { beginAtZero: true, title: { display: true, text: "Crop Count (crops)" } },
                    },
                },
            });
        }
    }

    async function loadAllComparisonData() {
        try {
            const [clsResp, regResp, cluResp] = await Promise.all([
                fetch("/api/models/classification"),
                fetch("/api/models/regression"),
                fetch("/api/models/clustering"),
            ]);
            const [clsJson, regJson, cluJson] = await Promise.all([
                clsResp.json(),
                regResp.json(),
                cluResp.json(),
            ]);

            if (!clsResp.ok || !clsJson.success) throw new Error(clsJson.message || "Classification load error.");
            if (!regResp.ok || !regJson.success) throw new Error(regJson.message || "Regression load error.");
            if (!cluResp.ok || !cluJson.success) throw new Error(cluJson.message || "Clustering load error.");

            renderClassificationSection(clsJson.data);
            renderRegressionSection(regJson.data);
            renderClusteringSection(cluJson.data);
        } catch (err) {
            showAlert(errorAlert, "Error loading model comparison metrics: " + err.message);
        }
    }

    loadAllComparisonData();
});
