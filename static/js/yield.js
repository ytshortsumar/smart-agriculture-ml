/* Yield prediction page: load /api/yield/options and POST /api/yield/predict */

document.addEventListener("DOMContentLoaded", function () {
    const form = document.getElementById("yieldForm");
    const loadSampleBtn = document.getElementById("loadYieldSampleBtn");
    const cropSelect = document.getElementById("crop");
    const groupSelect = document.getElementById("crop_group");
    const submitBtn = document.getElementById("yieldSubmitBtn");
    const resetBtn = document.getElementById("yieldResetBtn");
    const errorAlert = document.getElementById("yieldErrorAlert");
    const warningAlert = document.getElementById("yieldWarningAlert");
    const emptyState = document.getElementById("yieldEmptyState");
    const resultSection = document.getElementById("yieldResultSection");
    const headlineVal = document.getElementById("yieldHeadlineValue");
    const bestModelNote = document.getElementById("yieldBestModelNote");
    const bestModelBadge = document.getElementById("yieldBestModelBadge");
    const modelsTableBody = document.getElementById("yieldModelsTableBody");

    let cropToGroupMap = {};

    function clearYieldErrors() {
        hideAlert(errorAlert);
        hideAlert(warningAlert);
        ["crop", "crop_group", "year", "area_harvested_ha"].forEach(function (field) {
            const el = document.getElementById(field);
            const errEl = document.getElementById("err-" + field);
            if (el) el.classList.remove("input-invalid");
            if (errEl) errEl.textContent = "";
        });
    }

    function syncGroupToSelectedCrop() {
        const selectedCrop = cropSelect ? cropSelect.value : "";
        if (selectedCrop && cropToGroupMap[selectedCrop]) {
            groupSelect.value = cropToGroupMap[selectedCrop];
        } else {
            groupSelect.value = "";
        }
    }

    async function loadYieldOptions() {
        try {
            const resp = await fetch("/api/yield/options");
            const body = await resp.json();
            if (!resp.ok || !body.success) {
                throw new Error(body.message || "Failed to load crop options.");
            }

            const data = body.data;
            cropToGroupMap = data.crop_to_group || {};

            cropSelect.innerHTML = '<option value="">-- Select a crop --</option>';
            (data.crops || []).forEach(function (item) {
                const opt = document.createElement("option");
                opt.value = item.crop;
                opt.textContent = item.crop;
                cropSelect.appendChild(opt);
            });

            groupSelect.innerHTML = '<option value="">-- Auto-selected from crop --</option>';
            (data.crop_groups || []).forEach(function (grp) {
                const opt = document.createElement("option");
                opt.value = grp;
                opt.textContent = grp;
                groupSelect.appendChild(opt);
            });

            // Keep crop_group synced and locked so invalid crop/group pairs cannot be submitted
            groupSelect.disabled = true;
            cropSelect.addEventListener("change", syncGroupToSelectedCrop);
        } catch (err) {
            showAlert(errorAlert, "Could not load crop options: " + err.message);
        }
    }

    function validateYieldForm() {
        clearYieldErrors();
        let isValid = true;

        const yearEl = document.getElementById("year");
        const areaEl = document.getElementById("area_harvested_ha");

        const crop = cropSelect ? cropSelect.value.trim() : "";
        const cropGroup = groupSelect ? groupSelect.value.trim() : "";

        if (!crop) {
            isValid = false;
            cropSelect.classList.add("input-invalid");
            document.getElementById("err-crop").textContent = "Please select a crop.";
        }

        if (!cropGroup) {
            isValid = false;
            groupSelect.classList.add("input-invalid");
            document.getElementById("err-crop_group").textContent = "Crop group is required.";
        }

        const yearRaw = yearEl ? yearEl.value.trim() : "";
        const yearVal = Number(yearRaw);
        if (yearRaw === "" || !Number.isInteger(yearVal) || yearVal < 1961 || yearVal > 2035) {
            isValid = false;
            yearEl.classList.add("input-invalid");
            document.getElementById("err-year").textContent = "Year must be an integer between 1961 and 2035.";
        }

        const areaVal = areaEl ? Number(areaEl.value) : NaN;
        if (!Number.isFinite(areaVal) || areaVal <= 0) {
            isValid = false;
            areaEl.classList.add("input-invalid");
            document.getElementById("err-area_harvested_ha").textContent = "Area must be greater than 0 ha.";
        }

        return {
            isValid: isValid,
            payload: {
                crop: crop,
                crop_group: cropGroup,
                year: yearVal,
                area_harvested_ha: areaVal,
            },
        };
    }

    function renderYieldResults(data) {
        const warningList = Array.isArray(data.warnings) ? data.warnings : [];
        if (warningList.length > 0) {
            showAlert(warningAlert, warningList.join(" "));
        } else if (data.is_future_extrapolation && data.warning) {
            showAlert(warningAlert, data.warning);
        } else {
            hideAlert(warningAlert);
        }

        if (bestModelBadge) {
            bestModelBadge.textContent = "Best model: " + data.best_model;
        }
        headlineVal.textContent = formatNumber(data.predicted_yield_kg_per_ha, 2) + " kg/ha";
        bestModelNote.textContent = "Predicted by " + data.best_model + " (selected by lowest year-grouped CV RMSE)";

        const preds = data.model_predictions || {};
        modelsTableBody.innerHTML = Object.keys(preds)
            .map(function (modelName) {
                const isBest = modelName === data.best_model;
                const val = Number(preds[modelName]);
                const rowClass = isBest ? ' class="row-highlight"' : "";
                const bestBadge = isBest ? ' <span class="badge badge-green">Best</span>' : "";
                const negBadge =
                    val < 0
                        ? ' <span class="badge" style="border:1px solid var(--warn-border); background-color:var(--warn-bg); color:var(--warn-text);">below zero (model extrapolation)</span>'
                        : "";
                return (
                    "<tr" + rowClass + ">" +
                    "<td>" + escapeHtml(modelName) + bestBadge + "</td>" +
                    "<td>" + formatNumber(val, 2) + " kg/ha" + negBadge + "</td>" +
                    "</tr>"
                );
            })
            .join("");

        if (emptyState) emptyState.classList.add("hidden");
        if (resultSection) resultSection.classList.remove("hidden");
    }

    if (loadSampleBtn) {
        loadSampleBtn.addEventListener("click", function () {
            clearYieldErrors();
            if (cropSelect && cropToGroupMap["Wheat"]) {
                cropSelect.value = "Wheat";
                syncGroupToSelectedCrop();
            }
            const yearEl = document.getElementById("year");
            const areaEl = document.getElementById("area_harvested_ha");
            if (yearEl) yearEl.value = 2023;
            if (areaEl) areaEl.value = 9000000;
        });
    }

    if (resetBtn) {
        resetBtn.addEventListener("click", function () {
            setTimeout(function () {
                clearYieldErrors();
                syncGroupToSelectedCrop();
                if (emptyState) emptyState.classList.remove("hidden");
                if (resultSection) resultSection.classList.add("hidden");
            }, 0);
        });
    }

    if (form) {
        form.addEventListener("submit", async function (event) {
            event.preventDefault();
            const check = validateYieldForm();
            if (!check.isValid) {
                showAlert(errorAlert, "Please fix the highlighted fields before predicting yield.");
                return;
            }

            setButtonLoading(submitBtn, true, "Predict Yield", "Predicting...");
            try {
                const resp = await fetch("/api/yield/predict", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(check.payload),
                });
                const body = await resp.json();

                if (!resp.ok || !body.success) {
                    if (body.errors && typeof body.errors === "object") {
                        Object.keys(body.errors).forEach(function (field) {
                            const errEl = document.getElementById("err-" + field);
                            if (errEl) errEl.textContent = body.errors[field];
                        });
                    }
                    showAlert(errorAlert, body.message || "Yield prediction failed.");
                    return;
                }

                renderYieldResults(body.data);
            } catch (err) {
                showAlert(errorAlert, "Network or server error: " + err.message);
            } finally {
                setButtonLoading(submitBtn, false, "Predict Yield", "Predicting...");
            }
        });
    }

    loadYieldOptions();
});
