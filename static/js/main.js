/* Shared UI utilities, Dashboard recent history, and Dataset Info loader */

document.addEventListener("DOMContentLoaded", function () {
    initMobileSidebar();
    if (document.getElementById("recentHistoryContainer")) {
        loadDashboardRecentHistory();
    }
    if (document.getElementById("datasetInfoGrid")) {
        loadDatasetInfo();
    }
});

function initMobileSidebar() {
    const toggleBtn = document.getElementById("menuToggle");
    const sidebar = document.getElementById("sidebar");
    const backdrop = document.getElementById("sidebarBackdrop");

    function closeSidebar() {
        if (!sidebar || !backdrop || !toggleBtn) return;
        sidebar.classList.remove("open");
        backdrop.classList.remove("open");
        toggleBtn.setAttribute("aria-expanded", "false");
    }

    if (toggleBtn && sidebar && backdrop) {
        toggleBtn.addEventListener("click", function () {
            const isOpen = sidebar.classList.toggle("open");
            backdrop.classList.toggle("open", isOpen);
            toggleBtn.setAttribute("aria-expanded", String(isOpen));
        });
        backdrop.addEventListener("click", closeSidebar);
    }
}

function setButtonLoading(button, isLoading, defaultLabel, loadingLabel) {
    if (!button) return;
    button.disabled = isLoading;
    button.textContent = isLoading ? loadingLabel : defaultLabel;
}

function showAlert(element, message) {
    if (!element) return;
    element.textContent = message;
    element.classList.remove("hidden");
}

function hideAlert(element) {
    if (!element) return;
    element.textContent = "";
    element.classList.add("hidden");
}

function formatNumber(val, decimals) {
    const num = Number(val);
    if (!Number.isFinite(num)) return "--";
    return num.toLocaleString("en-US", {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
    });
}

function formatPakistanTime(utcTimestamp) {
    if (!utcTimestamp) return "--";
    const iso = String(utcTimestamp).replace(" ", "T") + "Z";
    const date = new Date(iso);
    if (Number.isNaN(date.getTime())) return String(utcTimestamp);
    return (
        new Intl.DateTimeFormat("en-PK", {
            timeZone: "Asia/Karachi",
            year: "numeric",
            month: "short",
            day: "2-digit",
            hour: "2-digit",
            minute: "2-digit",
            hour12: true,
        }).format(date) + " PKT"
    );
}

function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = String(text ?? "");
    return div.innerHTML;
}

function summarizeHistoryResult(record) {
    const res = record.prediction_result || {};
    if (record.module === "classification" && Array.isArray(res.top_3) && res.top_3.length > 0) {
        const top = res.top_3[0];
        return escapeHtml(top.crop) + " (" + (Number(top.probability) * 100).toFixed(1) + "%)";
    }
    if (record.module === "regression" && res.predicted_yield_kg_per_ha !== undefined) {
        return formatNumber(res.predicted_yield_kg_per_ha, 2) + " kg/ha";
    }
    return "Saved";
}

async function loadDashboardRecentHistory() {
    const container = document.getElementById("recentHistoryContainer");
    if (!container) return;

    try {
        const resp = await fetch("/api/history?limit=5");
        const body = await resp.json();
        if (!resp.ok || !body.success) {
            throw new Error(body.message || "Failed to load recent history.");
        }

        const records = body.data.records || [];
        if (records.length === 0) {
            container.innerHTML =
                '<div class="empty-state-box">No predictions recorded yet. Run a Crop Recommendation or Yield Prediction to see recent records here.</div>';
            return;
        }

        let rowsHtml = "";
        records.forEach(function (r) {
            rowsHtml +=
                "<tr>" +
                "<td>" + escapeHtml(formatPakistanTime(r.created_at)) + "</td>" +
                "<td>" + escapeHtml(r.module) + "</td>" +
                "<td>" + summarizeHistoryResult(r) + "</td>" +
                "</tr>";
        });

        container.innerHTML =
            '<div class="table-responsive"><table class="data-table">' +
            "<thead><tr><th>Date (PKT)</th><th>Module</th><th>Result</th></tr></thead>" +
            "<tbody>" + rowsHtml + "</tbody></table></div>";
    } catch (err) {
        container.innerHTML =
            '<div class="alert alert-error">Could not load recent predictions: ' + escapeHtml(err.message) + "</div>";
    }
}

async function loadDatasetInfo() {
    const grid = document.getElementById("datasetInfoGrid");
    const errAlert = document.getElementById("datasetErrorAlert");
    if (!grid) return;

    try {
        const resp = await fetch("/api/dataset-info");
        const body = await resp.json();
        if (!resp.ok || !body.success) {
            throw new Error(body.message || "Failed to load dataset information.");
        }

        const datasets = body.data.datasets || [];
        grid.innerHTML = datasets
            .map(function (ds) {
                const yearItem = ds.year_range
                    ? "<li><strong>Year Range:</strong> " + ds.year_range.min + "&ndash;" + ds.year_range.max + "</li>"
                    : "";
                const leakageItem = ds.excluded_leakage_columns
                    ? "<li><strong>Excluded Leakage Columns:</strong> <code>" +
                      ds.excluded_leakage_columns.map(escapeHtml).join("</code>, <code>") +
                      "</code></li>"
                    : "";
                return (
                    '<article class="card">' +
                    '<div class="card-header"><h2>' + escapeHtml(ds.filename) + "</h2>" +
                    '<span class="badge badge-neutral">' + ds.unique_crops + " crops</span></div>" +
                    '<div class="card-body"><ul class="detail-list">' +
                    "<li><strong>Rows &amp; Columns:</strong> " + formatNumber(ds.rows, 0) + " rows &times; " + ds.columns + " columns</li>" +
                    "<li><strong>Features (" + ds.features.length + "):</strong> <code>" + ds.features.map(escapeHtml).join("</code>, <code>") + "</code></li>" +
                    "<li><strong>Target Column:</strong> <code>" + escapeHtml(ds.target) + "</code></li>" +
                    yearItem +
                    leakageItem +
                    "<li><strong>Limitations:</strong> " + escapeHtml(ds.limitations) + "</li>" +
                    "</ul></div></article>"
                );
            })
            .join("");
    } catch (err) {
        showAlert(errAlert, "Error loading dataset metadata: " + err.message);
    }
}
