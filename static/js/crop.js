/* Crop recommendation page: validation, sample fill, and POST /api/crop/recommend */

document.addEventListener("DOMContentLoaded", function () {
    const form = document.getElementById("cropForm");
    const loadSampleBtn = document.getElementById("loadSampleBtn");
    const submitBtn = document.getElementById("cropSubmitBtn");
    const resetBtn = document.getElementById("cropResetBtn");
    const errorAlert = document.getElementById("cropErrorAlert");
    const warningAlert = document.getElementById("cropWarningAlert");
    const emptyState = document.getElementById("cropEmptyState");
    const resultSection = document.getElementById("cropResultSection");
    const top3Container = document.getElementById("top3Container");
    const modelsTableBody = document.getElementById("cropModelsTableBody");
    const bestModelBadge = document.getElementById("cropBestModelBadge");

    const SAMPLE_VALUES = {
        N: 90,
        P: 42,
        K: 43,
        temperature: 20.8,
        humidity: 82,
        ph: 6.5,
        rainfall: 202.9,
    };

    const FIELD_RULES = {
        N: { min: 0, max: null, label: "Nitrogen (N)" },
        P: { min: 0, max: null, label: "Phosphorus (P)" },
        K: { min: 0, max: null, label: "Potassium (K)" },
        temperature: { min: -10, max: 60, label: "Temperature" },
        humidity: { min: 0, max: 100, label: "Humidity" },
        ph: { min: 0, max: 14, label: "Soil pH" },
        rainfall: { min: 0, max: null, label: "Rainfall" },
    };

    function clearFieldErrors() {
        hideAlert(errorAlert);
        hideAlert(warningAlert);
        Object.keys(FIELD_RULES).forEach(function (field) {
            const input = document.getElementById(field);
            const errEl = document.getElementById("err-" + field);
            if (input) input.classList.remove("input-invalid");
            if (errEl) errEl.textContent = "";
        });
    }

    function applyServerErrors(errors) {
        if (!errors || typeof errors !== "object") return;
        Object.keys(errors).forEach(function (field) {
            const input = document.getElementById(field);
            const errEl = document.getElementById("err-" + field);
            if (input) input.classList.add("input-invalid");
            if (errEl) errEl.textContent = errors[field];
        });
    }

    function validateCropForm() {
        clearFieldErrors();
        const payload = {};
        let isValid = true;

        Object.keys(FIELD_RULES).forEach(function (field) {
            const input = document.getElementById(field);
            const errEl = document.getElementById("err-" + field);
            const rule = FIELD_RULES[field];
            const raw = input ? input.value.trim() : "";

            if (raw === "") {
                isValid = false;
                if (input) input.classList.add("input-invalid");
                if (errEl) errEl.textContent = rule.label + " is required.";
                return;
            }

            const num = Number(raw);
            if (!Number.isFinite(num)) {
                isValid = false;
                if (input) input.classList.add("input-invalid");
                if (errEl) errEl.textContent = rule.label + " must be a number.";
                return;
            }

            if (rule.min !== null && num < rule.min) {
                isValid = false;
                if (input) input.classList.add("input-invalid");
                if (errEl) errEl.textContent = rule.label + " must be >= " + rule.min + ".";
                return;
            }

            if (rule.max !== null && num > rule.max) {
                isValid = false;
                if (input) input.classList.add("input-invalid");
                if (errEl) errEl.textContent = rule.label + " must be <= " + rule.max + ".";
                return;
            }

            payload[field] = num;
        });

        return { isValid: isValid, payload: payload };
    }

    function renderCropResults(data) {
        if (Array.isArray(data.warnings) && data.warnings.length > 0) {
            showAlert(warningAlert, data.warnings.join(" "));
        } else {
            hideAlert(warningAlert);
        }

        if (bestModelBadge) {
            bestModelBadge.textContent = "Best model: " + data.best_model;
        }

        top3Container.innerHTML = (data.top_3 || [])
            .map(function (item, idx) {
                const pct = (Number(item.probability) * 100).toFixed(1);
                return (
                    '<div class="top3-card">' +
                    '<div class="top3-rank">Rank #' + (idx + 1) + "</div>" +
                    '<div class="top3-crop">' + escapeHtml(item.crop) + "</div>" +
                    '<div class="prob-bar-track"><div class="prob-bar-fill" style="width:' + pct + '%;"></div></div>' +
                    '<div class="muted-text"><strong>' + pct + "%</strong> probability</div>" +
                    "</div>"
                );
            })
            .join("");

        const preds = data.model_predictions || {};
        modelsTableBody.innerHTML = Object.keys(preds)
            .map(function (modelName) {
                const isBest = modelName === data.best_model;
                const rowClass = isBest ? ' class="row-highlight"' : "";
                const badge = isBest ? ' <span class="badge badge-green">Best</span>' : "";
                return (
                    "<tr" + rowClass + ">" +
                    "<td>" + escapeHtml(modelName) + badge + "</td>" +
                    '<td style="text-transform: capitalize;">' + escapeHtml(preds[modelName]) + "</td>" +
                    "</tr>"
                );
            })
            .join("");

        if (emptyState) emptyState.classList.add("hidden");
        if (resultSection) resultSection.classList.remove("hidden");
    }

    if (loadSampleBtn) {
        loadSampleBtn.addEventListener("click", function () {
            clearFieldErrors();
            Object.keys(SAMPLE_VALUES).forEach(function (field) {
                const input = document.getElementById(field);
                if (input) input.value = SAMPLE_VALUES[field];
            });
        });
    }

    if (resetBtn) {
        resetBtn.addEventListener("click", function () {
            clearFieldErrors();
            if (emptyState) emptyState.classList.remove("hidden");
            if (resultSection) resultSection.classList.add("hidden");
        });
    }

    if (form) {
        form.addEventListener("submit", async function (event) {
            event.preventDefault();
            const check = validateCropForm();
            if (!check.isValid) {
                showAlert(errorAlert, "Please fix the highlighted input fields before submitting.");
                return;
            }

            setButtonLoading(submitBtn, true, "Recommend Crops", "Predicting...");
            try {
                const resp = await fetch("/api/crop/recommend", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(check.payload),
                });
                const body = await resp.json();

                if (!resp.ok || !body.success) {
                    applyServerErrors(body.errors);
                    showAlert(errorAlert, body.message || "Prediction request failed.");
                    return;
                }

                renderCropResults(body.data);
            } catch (err) {
                showAlert(errorAlert, "Network or server error: " + err.message);
            } finally {
                setButtonLoading(submitBtn, false, "Recommend Crops", "Predicting...");
            }
        });
    }
});
