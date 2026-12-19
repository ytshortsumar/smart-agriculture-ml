/* Prediction history page: GET /api/history, View modal, DELETE /api/history/<id>, and Clear All */

document.addEventListener("DOMContentLoaded", function () {
    const refreshBtn = document.getElementById("refreshHistoryBtn");
    const clearBtn = document.getElementById("clearHistoryBtn");
    const errorAlert = document.getElementById("historyErrorAlert");
    const emptyState = document.getElementById("historyEmptyState");
    const tableWrapper = document.getElementById("historyTableWrapper");
    const tableBody = document.getElementById("historyTableBody");
    const modal = document.getElementById("historyModal");
    const modalBody = document.getElementById("historyModalBody");
    const closeModalBtn = document.getElementById("closeHistoryModalBtn");

    let cachedRecords = [];

    function summarizeInputs(record) {
        const inp = record.input_data || {};
        if (record.module === "classification") {
            return (
                "N=" + inp.N + ", P=" + inp.P + ", K=" + inp.K +
                ", pH=" + inp.ph + ", Rain=" + inp.rainfall + "mm"
            );
        }
        if (record.module === "regression") {
            return (
                escapeHtml(inp.crop) + " (" + escapeHtml(inp.year) + ", " +
                formatNumber(inp.area_harvested_ha, 0) + " ha)"
            );
        }
        return JSON.stringify(inp);
    }

    function openDetailModal(record) {
        if (!modal || !modalBody) return;
        modalBody.innerHTML =
            "<p><strong>ID:</strong> " + record.id +
            " &bull; <strong>Module:</strong> " + escapeHtml(record.module) +
            " &bull; <strong>Model:</strong> " + escapeHtml(record.selected_model) + "</p>" +
            "<p class=\"muted-text\" style=\"margin-bottom: 12px;\">Created (PKT): " + escapeHtml(formatPakistanTime(record.created_at)) + "</p>" +
            "<h3 style=\"font-size:0.9rem; margin-bottom:6px;\">Input Data</h3>" +
            '<pre class="pre-json">' + escapeHtml(JSON.stringify(record.input_data, null, 2)) + "</pre>" +
            "<h3 style=\"font-size:0.9rem; margin:12px 0 6px;\">Prediction Result</h3>" +
            '<pre class="pre-json">' + escapeHtml(JSON.stringify(record.prediction_result, null, 2)) + "</pre>";
        modal.classList.remove("hidden");
    }

    async function deleteRecord(recordId) {
        if (!window.confirm("Delete history record #" + recordId + "?")) return;
        hideAlert(errorAlert);
        try {
            const resp = await fetch("/api/history/" + recordId, { method: "DELETE" });
            const body = await resp.json();
            if (!resp.ok || !body.success) {
                throw new Error(body.message || "Delete failed.");
            }
            await loadHistory();
        } catch (err) {
            showAlert(errorAlert, "Could not delete record: " + err.message);
        }
    }

    function renderHistoryTable(records) {
        cachedRecords = records || [];
        if (cachedRecords.length === 0) {
            tableWrapper.classList.add("hidden");
            emptyState.classList.remove("hidden");
            tableBody.innerHTML = "";
            return;
        }

        emptyState.classList.add("hidden");
        tableWrapper.classList.remove("hidden");

        tableBody.innerHTML = cachedRecords
            .map(function (r) {
                return (
                    "<tr>" +
                    "<td>" + r.id + "</td>" +
                    "<td>" + escapeHtml(formatPakistanTime(r.created_at)) + "</td>" +
                    "<td>" + escapeHtml(r.module) + "</td>" +
                    "<td>" + summarizeInputs(r) + "</td>" +
                    "<td>" + summarizeHistoryResult(r) + "</td>" +
                    "<td>" + escapeHtml(r.selected_model) + "</td>" +
                    '<td style="display:flex; gap:6px;">' +
                    '<button type="button" class="btn btn-sm view-btn" data-id="' + r.id + '">View</button>' +
                    '<button type="button" class="btn btn-danger btn-sm del-btn" data-id="' + r.id + '">Delete</button>' +
                    "</td>" +
                    "</tr>"
                );
            })
            .join("");

        tableBody.querySelectorAll(".view-btn").forEach(function (btn) {
            btn.addEventListener("click", function () {
                const id = Number(btn.getAttribute("data-id"));
                const rec = cachedRecords.find((item) => item.id === id);
                if (rec) openDetailModal(rec);
            });
        });

        tableBody.querySelectorAll(".del-btn").forEach(function (btn) {
            btn.addEventListener("click", function () {
                const id = Number(btn.getAttribute("data-id"));
                deleteRecord(id);
            });
        });
    }

    async function loadHistory() {
        hideAlert(errorAlert);
        setButtonLoading(refreshBtn, true, "Refresh", "Loading...");
        try {
            const resp = await fetch("/api/history?limit=50");
            const body = await resp.json();
            if (!resp.ok || !body.success) {
                throw new Error(body.message || "Failed to load prediction history.");
            }
            renderHistoryTable(body.data.records);
        } catch (err) {
            showAlert(errorAlert, "Error loading history: " + err.message);
        } finally {
            setButtonLoading(refreshBtn, false, "Refresh", "Loading...");
        }
    }

    if (clearBtn) {
        clearBtn.addEventListener("click", async function () {
            if (!window.confirm("Clear ALL prediction history records?")) return;
            hideAlert(errorAlert);
            setButtonLoading(clearBtn, true, "Clear All History", "Clearing...");
            try {
                const resp = await fetch("/api/history/clear", { method: "DELETE" });
                const body = await resp.json();
                if (!resp.ok || !body.success) {
                    throw new Error(body.message || "Failed to clear history.");
                }
                await loadHistory();
            } catch (err) {
                showAlert(errorAlert, "Error clearing history: " + err.message);
            } finally {
                setButtonLoading(clearBtn, false, "Clear All History", "Clearing...");
            }
        });
    }

    if (refreshBtn) {
        refreshBtn.addEventListener("click", loadHistory);
    }

    if (closeModalBtn && modal) {
        closeModalBtn.addEventListener("click", function () {
            modal.classList.add("hidden");
        });
        modal.addEventListener("click", function (event) {
            if (event.target === modal) modal.classList.add("hidden");
        });
    }

    loadHistory();
});
